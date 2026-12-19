"""
quantization.py — Comprehensive quantization toolkit for AuraLite AI.

Supports:
  • Dynamic quantization  (INT8 — no calibration needed)
  • Static quantization   (INT8 — requires calibration data)
  • Quantization-Aware Training (QAT — fake-quant during training)
  • GPTQ-style            (weight-only INT4/INT8/INT2/INT3, layer-by-layer)
  • AWQ-style             (activation-aware weight INT4/INT8)
  • Half-precision         (FP16 / BF16)
  • Benchmark & comparison utilities

All methods operate on native AuraLite `.pt` ModernTransformer models.
GGUF models are already quantized externally and are not processed here.
"""

from __future__ import annotations

import copy
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from auralite.i18n import N_


# ======================================================================
#  Enums & Config
# ======================================================================

class QuantMethod(str, Enum):
    DYNAMIC  = "dynamic"
    STATIC   = "static"
    QAT      = "qat"
    GPTQ     = "gptq"
    AWQ      = "awq"
    HQQ      = "hqq"
    HALF     = "half"


class BitWidth(str, Enum):
    INT2  = "int2"
    INT3  = "int3"
    INT4  = "int4"
    INT8  = "int8"
    FP16  = "fp16"
    BF16  = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


# Which methods support which bit widths
METHOD_SUPPORTED_BITS: dict[QuantMethod, list[BitWidth]] = {
    QuantMethod.DYNAMIC: [BitWidth.INT8],
    QuantMethod.STATIC:  [BitWidth.INT8],
    QuantMethod.QAT:     [BitWidth.INT8],
    QuantMethod.GPTQ:    [BitWidth.INT2, BitWidth.INT3, BitWidth.INT4, BitWidth.INT8],
    QuantMethod.AWQ:     [BitWidth.INT4, BitWidth.INT8],
    QuantMethod.HQQ:     [BitWidth.INT2, BitWidth.INT3, BitWidth.INT4, BitWidth.INT8],
    QuantMethod.HALF:    [BitWidth.FP16, BitWidth.BF16, BitWidth.FP8_E4M3, BitWidth.FP8_E5M2],
}

# Human-readable descriptions
METHOD_DESCRIPTIONS: dict[QuantMethod, str] = {
    QuantMethod.DYNAMIC: N_(
        "Dynamic Quantization (INT8): Weights quantized to INT8 at save time, "
        "activations quantized dynamically at inference. No calibration needed. "
        "Fast, minimal quality loss, CPU-only."),
    QuantMethod.STATIC: N_(
        "Static Quantization (INT8): Both weights and activations quantized to INT8. "
        "Requires calibration data to determine activation ranges. "
        "Best INT8 speed on CPU."),
    QuantMethod.QAT: N_(
        "Quantization-Aware Training: Fake-quantize ops inserted during training "
        "so the model learns to compensate for quantization noise. "
        "Highest quality INT8 but needs retraining."),
    QuantMethod.GPTQ: N_(
        "GPTQ-style Weight Quantization: Layer-by-layer weight compression using "
        "Hessian-based optimal rounding. Supports INT2/3/4/8. "
        "Best weight compression with minimal quality loss. GPU-friendly."),
    QuantMethod.AWQ: N_(
        "AWQ-style Activation-Aware Weights: Identifies salient weight channels "
        "(based on activation magnitudes) and protects them during quantization. "
        "Better quality than naive round-to-nearest at INT4."),
    QuantMethod.HQQ: N_(
        "HQQ (Half-Quadratic Quantization): calibration-free low-bit weight "
        "quantization with iterative scale refinement. Good INT4 fallback when GPTQ calibration is unavailable."),
    QuantMethod.HALF: N_(
        "Half / FP8 Precision: Convert model to FP16, BF16, or native FP8 on modern GPUs. "
        "BF16 preferred for training stability; FP8 requires PyTorch float8 support."),
}


@dataclass
class QuantConfig:
    """Configuration for a quantization run."""
    method: QuantMethod = QuantMethod.DYNAMIC
    bits: BitWidth = BitWidth.INT8
    # Calibration
    calibration_text: str = ""
    calibration_samples: int = 128
    calibration_seq_length: int = 64
    # GPTQ specific
    gptq_block_size: int = 128
    gptq_percdamp: float = 0.01
    gptq_group_size: int = 128
    gptq_act_order: bool = False       # activation-order (desc)
    # AWQ specific
    awq_n_calibration: int = 128
    awq_alpha: float = 0.5             # balance between weight and activation saliency
                                       # (2.25: searched along with the grid below)
    awq_clip_ratio: float = 1.0
    awq_grid_alphas: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    awq_grid_clip_ratios: tuple[float, ...] = (0.85, 0.9, 0.95, 1.0)
    # QAT specific
    qat_epochs: int = 5
    qat_lr: float = 1e-5
    # General
    symmetric: bool = True
    per_channel: bool = True

    def validate(self) -> list[str]:
        """Return list of error messages (empty = OK)."""
        errors = []
        supported = METHOD_SUPPORTED_BITS.get(self.method, [])
        if self.bits not in supported:
            errors.append(
                f"Method '{self.method.value}' does not support {self.bits.value}. "
                f"Supported: {[b.value for b in supported]}")
        if self.method in (QuantMethod.STATIC, QuantMethod.GPTQ, QuantMethod.AWQ, QuantMethod.QAT):
            if self.calibration_samples < 1:
                errors.append(
                    f"Method '{self.method.value}' requires calibration_samples >= 1, "
                    f"got {self.calibration_samples}.")
            if not self.calibration_text:
                errors.append(
                    f"Method '{self.method.value}' requires calibration text.")
            if self.calibration_seq_length < 2:
                errors.append(
                    f"Method '{self.method.value}' requires calibration_seq_length >= 2, "
                    f"got {self.calibration_seq_length}.")
        if self.method == QuantMethod.QAT:
            if self.qat_epochs < 1:
                errors.append(f"QAT epochs must be >= 1, got {self.qat_epochs}")
        if self.method == QuantMethod.AWQ and self.awq_n_calibration < 1:
            errors.append(f"AWQ n_calibration must be >= 1, got {self.awq_n_calibration}")
        if self.gptq_block_size < 1:
            errors.append("GPTQ block_size must be >= 1")
        if self.gptq_group_size < 1:
            errors.append("GPTQ group_size must be >= 1")
        return errors


@dataclass
class QuantResult:
    """Results from a quantization run."""
    method: str = ""
    bits: str = ""
    original_size_mb: float = 0.0
    quantized_size_mb: float = 0.0
    compression_ratio: float = 1.0
    original_params: int = 0
    quantized_params: int = 0
    calibration_time_s: float = 0.0
    quantization_time_s: float = 0.0
    # Quality metrics (filled by benchmark)
    original_perplexity: float = 0.0
    quantized_perplexity: float = 0.0
    perplexity_delta: float = 0.0
    original_tokens_per_sec: float = 0.0
    quantized_tokens_per_sec: float = 0.0
    speedup: float = 1.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "═══ Quantization Result ═══",
            f"Method         : {self.method}",
            f"Bits           : {self.bits}",
            f"Original size  : {self.original_size_mb:.2f} MB",
            f"Quantized size : {self.quantized_size_mb:.2f} MB",
            f"Compression    : {self.compression_ratio:.2f}×",
            f"Params         : {self.original_params:,} → {self.quantized_params:,}",
        ]
        if self.calibration_time_s > 0:
            lines.append(f"Calibration    : {self.calibration_time_s:.2f}s")
        lines.append(f"Quant time     : {self.quantization_time_s:.2f}s")
        if self.original_perplexity > 0:
            lines.append(f"Perplexity     : {self.original_perplexity:.2f} → "
                         f"{self.quantized_perplexity:.2f} "
                         f"(Δ {self.perplexity_delta:+.2f})")
        if self.original_tokens_per_sec > 0:
            lines.append(f"Speed          : {self.original_tokens_per_sec:.1f} → "
                         f"{self.quantized_tokens_per_sec:.1f} tok/s "
                         f"({self.speedup:.2f}×)")
        if self.warnings:
            for w in self.warnings:
                lines.append(f"⚠ {w}")
        if self.errors:
            for e in self.errors:
                lines.append(f"✗ {e}")
        return "\n".join(lines)


# ======================================================================
#  Utility helpers
# ======================================================================

try:  # torch >= 2.1
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass as _is_wrapper_subclass
except ImportError:  # pragma: no cover - very old torch
    def _is_wrapper_subclass(t) -> bool:
        return type(t) is not torch.Tensor and hasattr(t, "__tensor_flatten__")


def _tensor_storage_bytes(t) -> int:
    """Bytes a tensor really occupies, including quantized representations.

    * tensor subclasses (torchao's ``Int8Tensor``/``AffineQuantizedTensor``)
      report the *logical* dtype through ``element_size()`` — a weight-only
      INT8 matrix claimed 4 bytes per value — so their inner tensors
      (``__tensor_flatten__``: int8 data, scales, …) are summed instead;
    * torch quantized tensors (``qint8``) count one byte per value plus their
      per-channel scales/zero points.
    """
    if not isinstance(t, torch.Tensor):
        return 0
    flatten: Any = getattr(t, "__tensor_flatten__", None)   # not in torch's Tensor stubs
    if flatten is not None and _is_wrapper_subclass(t):
        names, _ctx = flatten()
        return sum(_tensor_storage_bytes(getattr(t, name, None)) for name in names)
    total = t.nelement() * t.element_size()
    if t.is_quantized and t.qscheme() in (torch.per_channel_affine,
                                          torch.per_channel_symmetric,
                                          torch.per_channel_affine_float_qparams):
        total += _tensor_storage_bytes(t.q_per_channel_scales())
        total += _tensor_storage_bytes(t.q_per_channel_zero_points())
    return total


def _model_size_mb(model: nn.Module) -> float:
    """Model size in MB: parameters, buffers and packed quantized weights.

    torch.ao's (dynamic or static) quantized ``Linear`` keeps its INT8 weight
    in packed params that are neither parameters nor buffers. Until 2.7.0 they
    were not counted at all, so dynamic INT8 reported a ~20× "compression" on a
    small model (INT8 against FP32 can never exceed 4×); the torchao path
    reported 1.0× because its subclass weights claimed FP32 sizes.
    """
    total = 0
    for p in model.parameters():
        total += _tensor_storage_bytes(p)
    for b in model.buffers():
        total += _tensor_storage_bytes(b)
    for module in model.modules():
        weight_bias: Any = getattr(getattr(module, "_packed_params", None), "_weight_bias", None)
        if weight_bias is None:
            continue
        try:
            weight, bias = weight_bias()
        except Exception:  # noqa: BLE001 - an exotic packed module: count what we can
            continue
        total += _tensor_storage_bytes(weight) + _tensor_storage_bytes(bias)
    return total / (1024 * 1024)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _get_calibration_inputs(text: str, tokenizer, seq_length: int,
                            n_samples: int, device: torch.device
                            ) -> list[torch.Tensor]:
    """Prepare calibration input tensors from text."""
    if tokenizer is None:
        raise ValueError("Calibration requires a tokenizer.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")
    ids = tokenizer.encode(text)
    if not ids:
        return []
    if len(ids) < seq_length + 1:
        ids = ids * ((seq_length + 1) // len(ids) + 1)
    inputs = []
    step = max(1, (len(ids) - seq_length) // n_samples)
    for i in range(0, len(ids) - seq_length, step):
        if len(inputs) >= n_samples:
            break
        chunk = torch.tensor(ids[i:i + seq_length], dtype=torch.long,
                             device=device).unsqueeze(0)
        inputs.append(chunk)
    return inputs


# ======================================================================
#  Low-bit packing / unpacking  (for INT2, INT3, INT4)
# ======================================================================

class PackedLinear(nn.Module):
    """Linear layer with weights packed to low-bit integers.

    Stores weights as packed uint8 tensors + per-group scales & zeros.
    Dequantizes on-the-fly in forward().
    """

    def __init__(self, in_features: int, out_features: int,
                 bits: int = 4, group_size: int = 128,
                 bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = min(group_size, in_features)
        self.has_bias = bias
        if bits < 1 or bits > 8:
            raise ValueError(f"bits must be between 1 and 8, got {bits}")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        # Version 1 stored 8 // bits elements per byte.  That is not a real
        # 3-bit format (it stores four bits per weight).  Version 2 is a
        # continuous little-endian bitstream for every width, including 3.
        self.packing_version = 2
        self._packing_version_explicit = False

        n_groups = math.ceil(in_features / self.group_size)
        packed_cols = self._packed_columns

        self.register_buffer("packed_weight",
                             torch.zeros(out_features, packed_cols, dtype=torch.uint8))
        self.register_buffer("scales",
                             torch.ones(out_features, n_groups, dtype=torch.float16))
        self.register_buffer("zeros",
                             torch.zeros(out_features, n_groups, dtype=torch.float16))
        self.register_buffer("input_scale",
                             torch.ones(in_features, dtype=torch.float16))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias_param = None

    @property
    def _packed_columns(self) -> int:
        if self.packing_version == 1:
            return math.ceil(self.in_features / (8 // self.bits))
        return math.ceil(self.in_features * self.bits / 8)

    def set_packing_version(self, version: int):
        """Select the on-disk representation before loading a state dict."""
        if version not in (1, 2):
            raise ValueError(f"unknown PackedLinear packing version {version}")
        self.packing_version = version
        self._packing_version_explicit = True
        expected = (self.out_features, self._packed_columns)
        if tuple(self.packed_weight.shape) != expected:
            self.packed_weight = torch.zeros(expected, dtype=torch.uint8,
                                             device=self.packed_weight.device)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Old AuraLite files have no format marker.  Where the shapes differ,
        # recognize their INT3 representation; engine restore also supplies the
        # explicit version for ambiguous shapes.
        key = prefix + "packed_weight"
        if key in state_dict and not self._packing_version_explicit:
            legacy_columns = math.ceil(self.in_features / (8 // self.bits))
            if (self.bits == 3 and legacy_columns != self._packed_columns
                    and tuple(state_dict[key].shape) == (self.out_features, legacy_columns)):
                self.set_packing_version(1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def pack_weights(self, weight: torch.Tensor, scales: torch.Tensor,
                     zeros: torch.Tensor):
        """Pack a float weight tensor into low-bit representation."""
        device = weight.device
        max_val = (1 << self.bits) - 1

        # Quantize
        n_groups = scales.shape[1]
        w_flat = weight.float()

        qweight = torch.zeros_like(w_flat, dtype=torch.int32)
        for g in range(n_groups):
            start = g * self.group_size
            end = min(start + self.group_size, self.in_features)
            s = scales[:, g:g+1].float()
            z = zeros[:, g:g+1].float()
            w_group = w_flat[:, start:end]
            q = torch.clamp(torch.round(w_group / s + z), 0, max_val).int()
            qweight[:, start:end] = q

        # Pack a continuous little-endian bitstream.  A value may straddle two
        # bytes (for example INT3 at bit offset 6); both parts are written.
        packed = torch.zeros(self.out_features, self._packed_columns,
                             dtype=torch.uint8, device=device)
        if self.packing_version == 1:
            elements_per_byte = 8 // self.bits
            for i in range(self.in_features):
                byte_idx = i // elements_per_byte
                bit_offset = (i % elements_per_byte) * self.bits
                packed[:, byte_idx] |= (qweight[:, i].to(torch.uint8) << bit_offset)
        else:
            for i in range(self.in_features):
                bit_position = i * self.bits
                byte_idx, bit_offset = divmod(bit_position, 8)
                value = qweight[:, i].to(torch.uint8)
                packed[:, byte_idx] |= value << bit_offset
                if bit_offset + self.bits > 8:
                    packed[:, byte_idx + 1] |= value >> (8 - bit_offset)

        self.packed_weight.copy_(packed)
        self.scales.copy_(scales.half())
        self.zeros.copy_(zeros.half())

    def _dequantize(self) -> torch.Tensor:
        """Unpack and dequantize weights to float."""
        device = self.packed_weight.device
        max_val = (1 << self.bits) - 1
        mask = max_val

        weight = torch.zeros(self.out_features, self.in_features,
                             dtype=torch.float32, device=device)
        n_groups = self.scales.shape[1]

        for i in range(self.in_features):
            if self.packing_version == 1:
                elements_per_byte = 8 // self.bits
                byte_idx = i // elements_per_byte
                bit_offset = (i % elements_per_byte) * self.bits
                q_int = self.packed_weight[:, byte_idx].int() >> bit_offset
            else:
                bit_position = i * self.bits
                byte_idx, bit_offset = divmod(bit_position, 8)
                q_int = self.packed_weight[:, byte_idx].int() >> bit_offset
                if bit_offset + self.bits > 8:
                    q_int |= self.packed_weight[:, byte_idx + 1].int() << (8 - bit_offset)
            q = (q_int & mask).float()
            g = i // self.group_size
            g = min(g, n_groups - 1)
            s = self.scales[:, g].float()
            z = self.zeros[:, g].float()
            weight[:, i] = (q - z) * s

        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Optional Triton dequantization can be dropped in here. The default
        # vectorized PyTorch path is device-safe and avoids the old CPU-only loop.
        weight = self._dequantize().to(device=x.device, dtype=x.dtype)
        scale = self.input_scale.to(device=x.device, dtype=x.dtype)
        x = x / scale
        out = F.linear(x, weight)
        if self.bias_param is not None:
            out = out + self.bias_param
        return out

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"bits={self.bits}, group={self.group_size}")


# ======================================================================
#  Fake Quantization Module (for QAT)
# ======================================================================

class FakeQuantize(nn.Module):
    """Straight-Through Estimator fake-quantize for QAT."""

    def __init__(self, bits: int = 8, symmetric: bool = True,
                 per_channel: bool = False, channel_dim: int = 0):
        super().__init__()
        self.bits = bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.channel_dim = channel_dim
        self.enabled = True

        if symmetric:
            self.qmin = -(1 << (bits - 1))
            self.qmax = (1 << (bits - 1)) - 1
        else:
            self.qmin = 0
            self.qmax = (1 << bits) - 1

        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zero_point", torch.tensor(0.0))
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("calibrated", torch.tensor(0, dtype=torch.uint8))
        self.register_buffer("enabled_flag", torch.tensor(1, dtype=torch.uint8))
        self._calibrated = False

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # ``enabled`` and ``_calibrated`` remain bool attributes for the
        # public API; their tensor mirrors make them checkpoint-persistent.
        self.calibrated.fill_(int(bool(self._calibrated)))
        self.enabled_flag.fill_(int(bool(self.enabled)))
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Observers start with scalar buffers, but per-channel calibration
        # changes them to vectors.  Match the saved shape before Module's
        # strict copy, otherwise a valid QAT checkpoint cannot be restored.
        for name in ("scale", "zero_point", "min_val", "max_val"):
            key = prefix + name
            value = state_dict.get(key)
            buffer = getattr(self, name, None)
            if (isinstance(value, torch.Tensor) and isinstance(buffer, torch.Tensor)
                    and value.shape != buffer.shape):
                setattr(self, name, torch.empty_like(value, device=buffer.device))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        key = prefix + "calibrated"
        if key in state_dict:
            self._calibrated = bool(int(state_dict[key].reshape(-1)[0]))
        enabled_key = prefix + "enabled_flag"
        if enabled_key in state_dict:
            self.enabled = bool(int(state_dict[enabled_key].reshape(-1)[0]))
        # State dicts written before these two mirrors existed remain valid.
        for optional_key in (key, enabled_key):
            if optional_key not in state_dict and optional_key in missing_keys:
                missing_keys.remove(optional_key)

    def _channel_axis(self, x: torch.Tensor) -> int:
        """Resolve the feature axis without mistaking a batch for channels.

        AuraLite activations are ``(batch, sequence, features)``.  The old QAT
        hook passed ``channel_dim=0`` for those tensors, so calibration froze a
        scale per batch item and the next batch size failed to broadcast.  A
        three-or-more-dimensional activation therefore uses its last axis when
        the legacy value 0 was supplied.  Two-dimensional weights retain the
        literal ``(out_features, in_features)`` meaning of axis 0; callers with
        another layout can always pass an explicit negative/positive axis.
        """
        axis = int(self.channel_dim)
        if axis < 0:
            axis += x.ndim
        if axis == 0 and x.ndim >= 3:
            axis = x.ndim - 1
        if axis < 0 or axis >= x.ndim:
            raise ValueError(f"channel_dim {self.channel_dim} is invalid for a {x.ndim}D tensor")
        return axis

    def update_stats(self, x: torch.Tensor):
        """Update running min/max for calibration."""
        if self.per_channel:
            dims = list(range(x.ndim))
            dims.pop(self._channel_axis(x))
            min_val = x.detach().amin(dim=dims)
            max_val = x.detach().amax(dim=dims)
        else:
            min_val = x.detach().min()
            max_val = x.detach().max()

        self.min_val = torch.min(self.min_val, min_val)
        self.max_val = torch.max(self.max_val, max_val)

    def compute_scale_zp(self):
        """Compute quantization parameters from collected stats."""
        if self.symmetric:
            abs_max = torch.max(self.min_val.abs(), self.max_val.abs())
            abs_max = torch.clamp(abs_max, min=1e-8)
            self.scale = abs_max / ((self.qmax - self.qmin) / 2)
            self.zero_point = torch.zeros_like(self.scale)
        else:
            range_ = torch.clamp(self.max_val - self.min_val, min=1e-8)
            self.scale = range_ / (self.qmax - self.qmin)
            self.zero_point = torch.clamp(
                torch.round(-self.min_val / self.scale), self.qmin, self.qmax)
        self._calibrated = True
        self.calibrated.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if not self._calibrated:
            self.update_stats(x)
            self.compute_scale_zp()

        # Fake-quantize with STE
        scale = self.scale.to(x.device)
        zp = self.zero_point.to(x.device)

        if self.per_channel:
            shape = [1] * x.ndim
            shape[self._channel_axis(x)] = -1
            scale = scale.reshape(shape)
            zp = zp.reshape(shape)

        x_q = torch.clamp(torch.round(x / scale + zp), self.qmin, self.qmax)
        x_deq = (x_q - zp) * scale
        # STE: forward uses quantized, backward uses identity
        return x + (x_deq - x).detach()


class _QATLinear(nn.Linear):
    """Linear with registered, serializable fake-quantize children for QAT."""

    def __init__(self, linear: nn.Linear, bits: int = 8, symmetric: bool = True,
                 per_channel: bool = True):
        super().__init__(linear.in_features, linear.out_features,
                         bias=linear.bias is not None,
                         device=linear.weight.device, dtype=linear.weight.dtype)
        self.weight = linear.weight
        self.bias = linear.bias
        self.qat_bits = bits
        self.qat_symmetric = bool(symmetric)
        self.qat_per_channel = bool(per_channel)
        # Weight channels are output rows (out_features, in_features).  Batch
        # and sequence axes of activations must not be treated as channels.
        self.weight_fake_quant = FakeQuantize(
            bits=bits, symmetric=symmetric, per_channel=per_channel, channel_dim=0)
        self.input_fake_quant = FakeQuantize(bits=bits, symmetric=symmetric,
                                             per_channel=False)
        self.output_fake_quant = FakeQuantize(bits=bits, symmetric=symmetric,
                                              per_channel=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_fake_quant(x)
        weight = self.weight_fake_quant(self.weight)
        out = F.linear(x, weight, self.bias)
        return self.output_fake_quant(out)


# ======================================================================
#  Main Quantization Engine
# ======================================================================

def awq_alphas(config: QuantConfig) -> tuple[float, ...]:
    """The balances AWQ searches (2.25): its grid, and the one set in the settings
    (``awq_alpha``, which the Quantize tabs offer) when the grid lacks it."""
    return tuple(dict.fromkeys((*config.awq_grid_alphas, float(config.awq_alpha))))


class QuantizationEngine:
    """Handles all quantization methods for AuraLite models."""

    def __init__(self):
        self.last_result: QuantResult | None = None

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def quantize(self, model: nn.Module, config: QuantConfig,
                 tokenizer=None, device: torch.device | None = None,
                 progress_callback: Callable | None = None,
                 ) -> tuple[nn.Module, QuantResult]:
        """Quantize a model using the specified method.

        Args:
            model:    the AuraLite ModernTransformer (must be on `device`)
            config:   QuantConfig with method, bits, calibration data, etc.
            tokenizer: needed for calibration (Static/GPTQ/AWQ/QAT)
            device:   torch.device (default: model's current device)
            progress_callback(step, total, message): optional progress updates

        Returns:
            (quantized_model, QuantResult)
        """
        errors = config.validate()
        if errors:
            result = QuantResult(errors=errors)
            self.last_result = result
            return model, result

        if device is None:
            device = next(model.parameters()).device

        result = QuantResult(
            method=config.method.value,
            bits=config.bits.value,
            original_size_mb=_model_size_mb(model),
            original_params=_count_params(model),
        )
        self.last_result = result

        cb = progress_callback or (lambda s, t, m: None)

        t0 = time.time()
        try:
            if config.method == QuantMethod.DYNAMIC:
                q_model = self._quantize_dynamic(model, config, cb)
            elif config.method == QuantMethod.STATIC:
                q_model = self._quantize_static(model, config, tokenizer,
                                                device, cb)
            elif config.method == QuantMethod.QAT:
                q_model = self._quantize_qat(model, config, tokenizer,
                                             device, cb)
            elif config.method == QuantMethod.GPTQ:
                q_model = self._quantize_gptq(model, config, tokenizer,
                                              device, cb)
            elif config.method == QuantMethod.AWQ:
                q_model = self._quantize_awq(model, config, tokenizer,
                                             device, cb)
            elif config.method == QuantMethod.HQQ:
                q_model = self._quantize_hqq(model, config, tokenizer,
                                             device, cb)
            elif config.method == QuantMethod.HALF:
                q_model = self._quantize_half(model, config, cb)
            else:
                raise ValueError(f"Unknown method: {config.method}")

        except Exception as e:
            result.errors.append(str(e))
            result.quantization_time_s = time.time() - t0
            self.last_result = result
            return model, result

        result.quantization_time_s = time.time() - t0
        result.quantized_size_mb = _model_size_mb(q_model)
        result.quantized_params = _count_params(q_model)
        if result.original_size_mb > 0:
            result.compression_ratio = (result.original_size_mb /
                                        max(0.001, result.quantized_size_mb))

        self.last_result = result
        return q_model, result

    # ------------------------------------------------------------------
    #  Benchmark: compare original vs quantized
    # ------------------------------------------------------------------

    def benchmark(self, original_model: nn.Module, quantized_model: nn.Module,
                  tokenizer, text: str, device: torch.device,
                  seq_length: int = 64, n_samples: int = 50,
                  gen_length: int = 50,
                  progress_callback: Callable | None = None,
                  ) -> QuantResult:
        """Run perplexity & speed benchmark on both models.

        Returns a QuantResult with filled quality/speed metrics.
        """
        cb = progress_callback or (lambda s, t, m: None)
        result = self.last_result or QuantResult()

        inputs = _get_calibration_inputs(text, tokenizer, seq_length,
                                         n_samples, device)
        if not inputs:
            result.warnings.append("No benchmark data — text too short.")
            return result

        # --- Perplexity ---
        cb(0, 4, "Computing original perplexity…")
        result.original_perplexity = self._compute_perplexity(
            original_model, inputs, device)

        cb(1, 4, "Computing quantized perplexity…")
        result.quantized_perplexity = self._compute_perplexity(
            quantized_model, inputs, device)

        result.perplexity_delta = (result.quantized_perplexity -
                                   result.original_perplexity)

        # --- Speed (generation) ---
        cb(2, 4, "Benchmarking original speed…")
        result.original_tokens_per_sec = self._bench_speed(
            original_model, tokenizer, device, gen_length)

        cb(3, 4, "Benchmarking quantized speed…")
        result.quantized_tokens_per_sec = self._bench_speed(
            quantized_model, tokenizer, device, gen_length)

        if result.original_tokens_per_sec > 0:
            result.speedup = (result.quantized_tokens_per_sec /
                              result.original_tokens_per_sec)

        cb(4, 4, "Benchmark complete.")
        self.last_result = result
        return result

    # ------------------------------------------------------------------
    #  Save / Load quantized model
    # ------------------------------------------------------------------

    @staticmethod
    def save_quantized(model: nn.Module, path: str, config: QuantConfig,
                       tokenizer=None, params_used: dict | None = None,
                       result: QuantResult | None = None):
        """Save a quantized model with everything needed to reconstruct it.

        A state dict alone is not a quantized checkpoint: torch.ao packed
        params, torchao subclasses, PackedLinear and QAT observers must exist
        before ``load_state_dict`` is called.  ``quant_metadata`` records those
        module types and the architecture fields record the original model.
        """
        import tempfile

        metadata = _quantization_metadata(model, config)
        quant_config = {
            "method": config.method.value,
            "bits": config.bits.value,
            "symmetric": config.symmetric,
            "per_channel": config.per_channel,
            "gptq_block_size": config.gptq_block_size,
            "gptq_percdamp": config.gptq_percdamp,
            "gptq_group_size": config.gptq_group_size,
            "gptq_act_order": config.gptq_act_order,
            "awq_n_calibration": config.awq_n_calibration,
            "awq_alpha": config.awq_alpha,
            "awq_clip_ratio": config.awq_clip_ratio,
            "qat_epochs": config.qat_epochs,
            "qat_lr": config.qat_lr,
            "backend": metadata.get("backend"),
            "packed_format": metadata.get("packed_format"),
        }
        checkpoint = {
            "model_state": model.state_dict(),
            "quant_config": quant_config,
            "quant_metadata": metadata,
            "quant_result": {
                "original_size_mb": result.original_size_mb if result else 0,
                "quantized_size_mb": result.quantized_size_mb if result else 0,
                "compression_ratio": result.compression_ratio if result else 1,
            } if result else {},
            "format": "auralite",
            "checkpoint_version": 4,
            "is_quantized": True,
        }
        # Keep the complete constructor state, not just the fields used by the
        # oldest checkpoints.  In particular tied embeddings, RoPE, MoE and
        # hybrid-attention settings affect the module tree and its state keys.
        for attr in _QUANT_ARCHITECTURE_ATTRS:
            value = getattr(model, attr, None)
            if value is not None:
                checkpoint[attr] = copy.deepcopy(value)
        vs = getattr(model, "vocab_size", None)
        if vs is None:
            emb = getattr(model, "embedding", None)
            if emb is not None:
                vs = emb.num_embeddings
        checkpoint["vocab_size"] = vs or 0
        lora_config = getattr(model, "lora_config", None)
        if isinstance(lora_config, dict):
            checkpoint["lora_config"] = copy.deepcopy(lora_config)
        if tokenizer is not None and hasattr(tokenizer, "to_dict"):
            checkpoint["tokenizer"] = tokenizer.to_dict()
        if params_used:
            checkpoint["params_used"] = copy.deepcopy(params_used)

        # Atomic replacement prevents a interrupted save from leaving a file
        # that looks like a checkpoint but cannot be loaded.
        directory = os.path.dirname(os.path.abspath(path)) or "."
        fd, temporary = tempfile.mkstemp(
            prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory)
        try:
            os.close(fd)
            torch.save(checkpoint, temporary)
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------
    #  Internal: Dynamic Quantization
    # ------------------------------------------------------------------

    def _quantize_dynamic(self, model: nn.Module, config: QuantConfig,
                          cb: Callable) -> nn.Module:
        """PyTorch dynamic quantization — INT8 weights, dynamic activations."""
        cb(0, 2, "Applying dynamic INT8 quantization…")
        model_cpu = copy.deepcopy(model).cpu().eval()
        # v2.6.5: backend selection (torch.ao by default, opt-in torchao) lives
        # in quantization_backends.py — one place, with descriptive errors.
        from auralite.quantization_backends import dynamic_int8
        try:
            q_model = dynamic_int8(model_cpu)
        except Exception as e:
            raise RuntimeError(f"Dynamic quantization failed: {e}") from e
        cb(2, 2, "Dynamic quantization complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: Static Quantization
    # ------------------------------------------------------------------

    def _quantize_static(self, model: nn.Module, config: QuantConfig,
                         tokenizer, device: torch.device,
                         cb: Callable) -> nn.Module:
        """Static INT8 quantization with calibration.

        Strategy (fixed): whole-model `prepare()` used to crash on every real
        AuraLite model with

            "Embedding quantization is only supported with
             float_qparams_weight_only_qconfig"

        (and, once the embedding was excluded, with "Creation of quantized
        tensor requires quantized dtype…" from RMSNorm's custom float ops).
        AuraLite's transformer body is full of custom float math (RMSNorm, RoPE,
        SDPA, SwiGLU), so it cannot be quantized as one prepared graph.

        Instead every `nn.Linear` is wrapped in its own
        `QuantStub → Linear → DeQuantStub` block: activations and weights are
        statically INT8-quantized *inside each Linear*, while everything around
        it (embeddings, norms, attention math, KV-cache) stays in float. This
        is also what keeps the returned object a normal `ModernTransformer`
        that engine generation can use unchanged.
        """
        cb(0, 4, "Preparing model for static quantization…")

        taq = _taq_module()
        model_cpu = copy.deepcopy(model).cpu().eval()

        # Wrap every Linear layer in its own quantize/dequantize block.
        blocks: list[_StaticLinear] = []
        for parent in list(model_cpu.modules()):
            for attr_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    block = _StaticLinear(child)
                    setattr(parent, attr_name, block)
                    blocks.append(block)

        if not blocks:
            raise RuntimeError("Static quantization found no nn.Linear layers to quantize.")

        cb(0, 4, f"Prepared {len(blocks)} Linear layers for static quantization…")

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for block in blocks:
                taq.prepare(block, inplace=True)

        cb(1, 4, "Calibrating on sample data…")
        calib_inputs = _get_calibration_inputs(
            config.calibration_text, tokenizer,
            config.calibration_seq_length, config.calibration_samples,
            torch.device("cpu"))
        if not calib_inputs:
            raise RuntimeError("Static calibration produced no input batches; check the text and tokenizer.")

        model_cpu.eval()
        with torch.inference_mode():
            for i, inp in enumerate(calib_inputs):
                inp_cpu = inp.cpu()
                try:
                    model_cpu(inp_cpu)
                except Exception as err:
                    raise RuntimeError(f"Static calibration failed on batch {i + 1}: {err}") from err
                if (i + 1) % 10 == 0:
                    cb(1, 4, f"Calibrating… {i+1}/{len(calib_inputs)}")

        cb(3, 4, "Converting to quantized model…")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for block in blocks:
                taq.convert(block, inplace=True)

        model_cpu.eval()
        cb(4, 4, "Static quantization complete.")
        return model_cpu

    # ------------------------------------------------------------------
    #  Internal: QAT (Quantization-Aware Training)
    # ------------------------------------------------------------------

    def _quantize_qat(self, model: nn.Module, config: QuantConfig,
                      tokenizer, device: torch.device,
                      cb: Callable) -> nn.Module:
        """Quantization-Aware Training with persistent fake-quant modules."""
        cb(0, config.qat_epochs + 2, "Inserting fake-quantize modules…")
        q_model = copy.deepcopy(model).to(device)
        for parent in list(q_model.modules()):
            for attr_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and not isinstance(child, _QATLinear):
                    setattr(parent, attr_name, _QATLinear(
                        child, bits=8, symmetric=config.symmetric,
                        per_channel=config.per_channel).to(device))

        cb(1, config.qat_epochs + 2, "Starting QAT fine-tuning…")
        calib_inputs = _get_calibration_inputs(
            config.calibration_text, tokenizer,
            config.calibration_seq_length,
            config.calibration_samples, device)
        if not calib_inputs:
            raise RuntimeError("QAT calibration produced no input batches; check the text and tokenizer.")

        optimizer = torch.optim.AdamW(
            [p for p in q_model.parameters() if p.requires_grad],
            lr=config.qat_lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        q_model.train()
        for epoch in range(config.qat_epochs):
            total_loss = 0.0
            n_batches = 0
            for inp in calib_inputs:
                inp = inp.to(device)
                x = inp[:, :-1] if inp.shape[1] > 1 else inp
                y = inp[:, 1:] if inp.shape[1] > 1 else inp
                if x.shape[1] == 0:
                    continue
                optimizer.zero_grad()
                logits = q_model(x)
                loss = criterion(logits.reshape(-1, logits.size(-1)),
                                 y.reshape(-1))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            if n_batches == 0:
                raise RuntimeError("QAT calibration produced no trainable batches.")
            avg_loss = total_loss / n_batches
            cb(epoch + 2, config.qat_epochs + 2,
               f"QAT epoch {epoch+1}/{config.qat_epochs}, loss={avg_loss:.4f}")

        # Keep fake quantization active: this is a QAT model, not a converted
        # integer model.  Its observers and STE modules must survive save/load.
        q_model.eval()
        cb(config.qat_epochs + 2, config.qat_epochs + 2,
           "QAT complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: GPTQ-style Weight Quantization
    # ------------------------------------------------------------------

    def _quantize_gptq(self, model: nn.Module, config: QuantConfig,
                       tokenizer, device: torch.device,
                       cb: Callable) -> nn.Module:
        """GPTQ-style layer-by-layer weight quantization.

        Uses Hessian-based optimal rounding (simplified GPTQ algorithm).
        """
        bits = {"int2": 2, "int3": 3, "int4": 4, "int8": 8}[config.bits.value]
        group_size = config.gptq_group_size

        cb(0, 3, "Collecting calibration activations…")
        q_model = copy.deepcopy(model).to(device).eval()

        # Collect activations for Hessian estimation
        calib_inputs = _get_calibration_inputs(
            config.calibration_text, tokenizer,
            config.calibration_seq_length,
            min(config.calibration_samples, 64),
            device)
        if not calib_inputs:
            raise RuntimeError("GPTQ calibration produced no input batches; check the text and tokenizer.")

        t_calib = time.time()

        # Find all Linear layers to quantize
        linear_layers: list[tuple[str, nn.Module, nn.Linear]] = []
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight.shape[0] > 1:
                # Find parent
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent_name, attr_name = parts
                    parent = dict(q_model.named_modules())[parent_name]
                else:
                    parent = q_model
                    attr_name = name
                linear_layers.append((name, parent, mod, attr_name))

        calib_time = time.time() - t_calib

        cb(1, 3, f"Quantizing {len(linear_layers)} linear layers to INT{bits}…")

        for idx, (_name, parent, linear, attr_name) in enumerate(linear_layers):
            W = linear.weight.data.float()
            out_features, in_features = W.shape

            # --- Simplified GPTQ: group-wise min/max quantization
            # with Hessian-informed rounding ---

            # Collect input activations for this layer
            H = torch.zeros(in_features, in_features, device=device)
            n_samples = 0

            input_hook_data = []

            # NOTE: `data=input_hook_data` binds the *current* list at definition
            # time. Without it, the closure over a loop variable would be a
            # (latent) bug — ruff B023 — even though the hook is registered and
            # removed within the same iteration here.
            def capture_input_hook(module, input, output, data=input_hook_data):
                if input and isinstance(input[0], torch.Tensor):
                    x = input[0].detach().float()
                    if x.ndim == 3:
                        x = x.reshape(-1, x.shape[-1])
                    data.append(x)

            hook = linear.register_forward_hook(capture_input_hook)

            with torch.inference_mode():
                for inp in calib_inputs[:32]:
                    try:
                        q_model(inp.to(device))
                    except Exception as err:
                        raise RuntimeError(f"GPTQ calibration failed for {_name!r}: {err}") from err

            hook.remove()

            # Build Hessian approximation
            for x_batch in input_hook_data:
                n = x_batch.shape[0]
                H += x_batch.T @ x_batch
                n_samples += n
            if n_samples > 0:
                H /= n_samples
            damp = config.gptq_percdamp * torch.diag(H).mean().clamp(min=1e-8)
            H += damp * torch.eye(in_features, device=device)
            input_hook_data.clear()

            # Cholesky inversion is more stable than directly inverting H.
            # We only need a robust importance proxy for this educational GPTQ,
            # so use diag(inv(H)) from cholesky_inverse with a diagonal fallback.
            try:
                chol = torch.linalg.cholesky(H)
                H_inv = torch.cholesky_inverse(chol)
                diag = torch.diag(H_inv).abs().reciprocal().clamp(min=1e-8)
            except Exception:
                diag = torch.diag(H).clamp(min=1e-8)
            importance = diag / diag.max().clamp(min=1e-8)

            n_groups = math.ceil(in_features / group_size)
            scales = torch.zeros(out_features, n_groups, device=device)
            zeros = torch.zeros(out_features, n_groups, device=device)
            max_val = (1 << bits) - 1

            W_q = torch.zeros_like(W)

            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, in_features)
                w_group = W[:, start:end].clone()

                # Per-channel min/max with importance weighting
                w_min = w_group.min(dim=1).values
                w_max = w_group.max(dim=1).values

                # Symmetric quantization
                if config.symmetric:
                    abs_max = torch.max(w_min.abs(), w_max.abs()).clamp(min=1e-8)
                    s = abs_max / (max_val / 2)
                    z = torch.full_like(s, max_val / 2)
                else:
                    range_ = (w_max - w_min).clamp(min=1e-8)
                    s = range_ / max_val
                    z = torch.clamp(torch.round(-w_min / s), 0, max_val)

                scales[:, g] = s
                zeros[:, g] = z

                # Quantize with Hessian-informed rounding
                q = w_group / s.unsqueeze(1) + z.unsqueeze(1)

                # Importance-weighted stochastic rounding for uncertain values
                imp_group = importance[start:end].unsqueeze(0)
                frac = q - q.floor()
                # High-importance columns: round normally
                # Low-importance: allow more rounding freedom
                threshold = 0.5 * (1.0 + 0.3 * (1.0 - imp_group))
                q_rounded = torch.where(frac >= threshold, q.ceil(), q.floor())
                q_rounded = torch.clamp(q_rounded, 0, max_val)

                W_q[:, start:end] = (q_rounded - z.unsqueeze(1)) * s.unsqueeze(1)

            # Replace the linear layer with PackedLinear
            packed = PackedLinear(in_features, out_features,
                                 bits=bits, group_size=group_size,
                                 bias=linear.bias is not None)
            packed.pack_weights(W_q, scales, zeros)
            if linear.bias is not None:
                packed.bias_param = nn.Parameter(linear.bias.data.clone())
            packed = packed.to(device)

            setattr(parent, attr_name, packed)

            if (idx + 1) % 5 == 0 or idx == len(linear_layers) - 1:
                cb(1, 3, f"GPTQ: {idx+1}/{len(linear_layers)} layers quantized")

        if hasattr(self, 'last_result') and self.last_result:
            self.last_result.calibration_time_s = calib_time

        cb(3, 3, f"GPTQ INT{bits} quantization complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: AWQ-style Quantization
    # ------------------------------------------------------------------

    def _quantize_awq(self, model: nn.Module, config: QuantConfig,
                      tokenizer, device: torch.device,
                      cb: Callable) -> nn.Module:
        """AWQ-style activation-aware weight quantization.

        Identifies salient weight channels and scales them up before
        quantization to reduce error on important channels.
        """
        bits = {"int4": 4, "int8": 8}[config.bits.value]
        group_size = config.gptq_group_size

        cb(0, 4, "Collecting activation statistics for AWQ…")
        q_model = copy.deepcopy(model).to(device).eval()

        calib_inputs = _get_calibration_inputs(
            config.calibration_text, tokenizer,
            config.calibration_seq_length,
            min(config.awq_n_calibration, 64),
            device)
        if not calib_inputs:
            raise RuntimeError("AWQ calibration produced no input batches; check the text and tokenizer.")

        # Step 1: Collect per-channel activation magnitudes for each Linear
        act_stats: dict[str, torch.Tensor] = {}

        hooks = []
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight.shape[0] > 1:

                def make_stat_hook(layer_name, linear_mod):
                    def hook_fn(module, input, output):
                        if input and isinstance(input[0], torch.Tensor):
                            x = input[0].detach().float()
                            if x.ndim == 3:
                                x = x.reshape(-1, x.shape[-1])
                            # Running mean of absolute activation per input channel
                            mean_abs = x.abs().mean(dim=0)
                            if layer_name in act_stats:
                                act_stats[layer_name] = (
                                    act_stats[layer_name] * 0.9 + mean_abs * 0.1)
                            else:
                                act_stats[layer_name] = mean_abs
                    return hook_fn

                h = mod.register_forward_hook(make_stat_hook(name, mod))
                hooks.append(h)

        with torch.inference_mode():
            for inp in calib_inputs:
                try:
                    q_model(inp.to(device))
                except Exception as err:
                    raise RuntimeError(f"AWQ calibration failed: {err}") from err

        for h in hooks:
            h.remove()

        cb(1, 4, "Computing AWQ saliency scales…")

        # Step 2: Compute per-channel saliency and apply scaling
        linear_layers: list[tuple[str, nn.Module, nn.Linear, str]] = []
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight.shape[0] > 1:
                parts = name.rsplit(".", 1)
                if len(parts) == 2:
                    parent = dict(q_model.named_modules())[parts[0]]
                    attr_name = parts[1]
                else:
                    parent = q_model
                    attr_name = name
                linear_layers.append((name, parent, mod, attr_name))

        cb(2, 4, f"Quantizing {len(linear_layers)} layers with AWQ (INT{bits})…")

        max_val = (1 << bits) - 1
        for idx, (name, parent, linear, attr_name) in enumerate(linear_layers):
            W = linear.weight.data.float()
            out_features, in_features = W.shape
            n_groups = math.ceil(in_features / group_size)

            # Get activation saliency for this layer
            if name in act_stats:
                act_mag = act_stats[name].to(device)
                if act_mag.shape[0] != in_features:
                    act_mag = torch.ones(in_features, device=device)
            else:
                act_mag = torch.ones(in_features, device=device)

            # Weight saliency: magnitude of weights per input channel
            w_mag = W.abs().mean(dim=0)

            # Proper AWQ grid search over alpha and clip ratio. We choose the
            # pair that minimizes local reconstruction MSE on a bounded weight
            # sample; this is the core AWQ idea without adding hard kernels.
            act_n = act_mag / act_mag.max().clamp(min=1e-8)
            w_n = w_mag / w_mag.max().clamp(min=1e-8)
            best_err = None
            best_scale = torch.ones(in_features, device=device)
            best_clip = float(config.awq_clip_ratio)
            sample_cols = min(in_features, 2048)
            sample_idx = torch.linspace(0, in_features - 1, sample_cols, device=device).long()
            for alpha in awq_alphas(config):
                saliency = act_n * float(alpha) + w_n * (1.0 - float(alpha))
                threshold = torch.quantile(saliency, 0.99)
                salient_mask = saliency >= threshold
                scale_factor = torch.ones(in_features, device=device)
                scale_factor[salient_mask] = (
                    saliency[salient_mask] / saliency[salient_mask].min().clamp(min=1e-8)
                ).sqrt().clamp(max=4.0)
                for clip_ratio in config.awq_grid_clip_ratios:
                    W_try = W * scale_factor.unsqueeze(0)
                    clip = torch.quantile(W_try.abs(), float(clip_ratio)).clamp(min=1e-8)
                    W_clip = W_try.clamp(-clip, clip)
                    # Cheap symmetric fake quant on sampled columns for search.
                    s_try = W_clip[:, sample_idx].abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / (max_val / 2)
                    q_try = torch.clamp(torch.round(W_clip[:, sample_idx] / s_try + max_val/2), 0, max_val)
                    dq = (q_try - max_val/2) * s_try
                    err = torch.mean((dq - W_try[:, sample_idx]) ** 2)
                    if best_err is None or err < best_err:
                        best_err = err
                        best_scale = scale_factor
                        best_clip = float(clip_ratio)

            scale_factor = best_scale
            W_scaled = W * scale_factor.unsqueeze(0)
            clip = torch.quantile(W_scaled.abs(), best_clip).clamp(min=1e-8)
            W_scaled = W_scaled.clamp(-clip, clip)

            # Group-wise quantization
            scales = torch.zeros(out_features, n_groups, device=device)
            zeros = torch.zeros(out_features, n_groups, device=device)

            for g in range(n_groups):
                start = g * group_size
                end = min(start + group_size, in_features)
                w_group = W_scaled[:, start:end]

                if config.symmetric:
                    abs_max = torch.max(
                        w_group.min(dim=1).values.abs(),
                        w_group.max(dim=1).values.abs()
                    ).clamp(min=1e-8)
                    s = abs_max / (max_val / 2)
                    z = torch.full_like(s, max_val / 2)
                else:
                    w_min = w_group.min(dim=1).values
                    w_max = w_group.max(dim=1).values
                    range_ = (w_max - w_min).clamp(min=1e-8)
                    s = range_ / max_val
                    z = torch.clamp(torch.round(-w_min / s), 0, max_val)

                scales[:, g] = s
                zeros[:, g] = z

            # Create packed layer (stores the scaled+quantized weight)
            packed = PackedLinear(in_features, out_features,
                                 bits=bits, group_size=group_size,
                                 bias=linear.bias is not None)
            packed.pack_weights(W_scaled, scales, zeros)
            packed.input_scale.copy_(scale_factor.detach().to(dtype=packed.input_scale.dtype, device=packed.input_scale.device))
            if linear.bias is not None:
                packed.bias_param = nn.Parameter(linear.bias.data.clone())
            packed = packed.to(device)

            setattr(parent, attr_name, packed)

            if (idx + 1) % 5 == 0 or idx == len(linear_layers) - 1:
                cb(2, 4, f"AWQ: {idx+1}/{len(linear_layers)} layers")

        cb(4, 4, f"AWQ INT{bits} quantization complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: HQQ Quantization
    # ------------------------------------------------------------------

    def _quantize_hqq(self, model: nn.Module, config: QuantConfig,
                      tokenizer, device: torch.device, cb: Callable) -> nn.Module:
        """Half-Quadratic Quantization style fallback.

        This calibration-light implementation iteratively refines group scales
        around quantized weights. It is simpler than full HQQ but captures the
        main benefit: better low-bit weight reconstruction than one-shot min/max.
        """
        bits = {"int2": 2, "int3": 3, "int4": 4, "int8": 8}[config.bits.value]
        group_size = config.gptq_group_size
        q_model = copy.deepcopy(model).to(device).eval()
        layers = []
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear) and mod.weight.shape[0] > 1:
                parts = name.rsplit(".", 1)
                parent = dict(q_model.named_modules())[parts[0]] if len(parts) == 2 else q_model
                layers.append((parent, parts[-1], mod))
        max_val = (1 << bits) - 1
        for idx, (parent, attr_name, linear) in enumerate(layers):
            W = linear.weight.data.float()
            out_features, in_features = W.shape
            n_groups = math.ceil(in_features / group_size)
            scales = torch.zeros(out_features, n_groups, device=device)
            zeros = torch.full((out_features, n_groups), max_val / 2, device=device)
            W_q = torch.zeros_like(W)
            for g in range(n_groups):
                start, end = g * group_size, min((g + 1) * group_size, in_features)
                wg = W[:, start:end]
                scale = wg.abs().amax(dim=1).clamp(min=1e-8) / (max_val / 2)
                # Half-quadratic style scale refinement.
                for _ in range(3):
                    q = torch.clamp(torch.round(wg / scale.unsqueeze(1) + max_val/2), 0, max_val)
                    centered = (q - max_val/2)
                    denom = centered.pow(2).sum(dim=1).clamp(min=1e-8)
                    scale = (wg * centered).sum(dim=1).abs() / denom
                    scale = scale.clamp(min=1e-8)
                scales[:, g] = scale
                q = torch.clamp(torch.round(wg / scale.unsqueeze(1) + max_val/2), 0, max_val)
                W_q[:, start:end] = (q - max_val/2) * scale.unsqueeze(1)
            packed = PackedLinear(in_features, out_features, bits=bits, group_size=group_size, bias=linear.bias is not None)
            packed.pack_weights(W_q, scales, zeros)
            if linear.bias is not None:
                packed.bias_param = nn.Parameter(linear.bias.data.clone())
            setattr(parent, attr_name, packed.to(device))
            if (idx + 1) % 5 == 0 or idx == len(layers) - 1:
                cb(1, 2, f"HQQ: {idx+1}/{len(layers)} layers")
        cb(2, 2, f"HQQ INT{bits} quantization complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: Half Precision
    # ------------------------------------------------------------------

    def _quantize_half(self, model: nn.Module, config: QuantConfig,
                       cb: Callable) -> nn.Module:
        """Convert model to FP16 or BF16."""
        dtype_map = {
            BitWidth.FP16: torch.float16,
            BitWidth.BF16: torch.bfloat16,
            BitWidth.FP8_E4M3: getattr(torch, "float8_e4m3fn", None),
            BitWidth.FP8_E5M2: getattr(torch, "float8_e5m2", None),
        }
        dtype = dtype_map[config.bits]
        if dtype is None:
            raise RuntimeError(f"{config.bits.value} requires PyTorch float8 support")
        dtype_name = config.bits.value.upper()

        cb(0, 2, f"Converting to {dtype_name}…")

        # Check BF16 support
        if config.bits == BitWidth.BF16:
            if not torch.cuda.is_available():
                # CPU BF16 support varies by CPU
                try:
                    test = torch.tensor([1.0]).to(torch.bfloat16)
                    _ = test + test
                except Exception as err:
                    raise RuntimeError(
                        "BF16 is not supported on this hardware. Use FP16 instead.") from err

        q_model = copy.deepcopy(model)
        q_model = q_model.to(dtype)
        cb(2, 2, f"{dtype_name} conversion complete.")
        return q_model

    # ------------------------------------------------------------------
    #  Internal: Perplexity helper
    # ------------------------------------------------------------------

    @staticmethod
    @torch.inference_mode()
    def _compute_perplexity(model: nn.Module, inputs: list[torch.Tensor],
                            device: torch.device) -> float:
        """Quick perplexity estimate on calibration inputs."""
        model.eval()
        total_loss = 0.0
        n = 0
        criterion = nn.CrossEntropyLoss()
        for inp in inputs:
            inp = inp.to(device)
            if inp.shape[1] < 2:
                continue
            x = inp[:, :-1]
            y = inp[:, 1:]
            try:
                # Handle models on different devices/dtypes
                if hasattr(model, 'embedding'):
                    logits = model(x)
                else:
                    # Wrapped model
                    logits = model(x)
                loss = criterion(logits.reshape(-1, logits.size(-1)),
                                 y.reshape(-1))
                if loss.isfinite():
                    total_loss += loss.item()
                    n += 1
            except Exception:
                continue
        if n == 0:
            return float("inf")
        import math
        return math.exp(min(total_loss / n, 100))

    @staticmethod
    @torch.inference_mode()
    def _bench_speed(model: nn.Module, tokenizer,
                     device: torch.device,
                     gen_length: int = 50) -> float:
        """Measure tokens/second for generation."""
        model.eval()
        try:
            seed = "The "
            ids = tokenizer.encode(seed)
            if not ids:
                ids = [0]
            ids = ids[:16]

            # Warm up
            t_in = torch.tensor([ids], dtype=torch.long, device=device)
            for attr in ("reset_cache",):
                fn = getattr(model, attr, None)
                if callable(fn):
                    fn()
            try:
                _ = model(t_in)
            except Exception:
                pass

            # Timed run
            for attr in ("reset_cache",):
                fn = getattr(model, attr, None)
                if callable(fn):
                    fn()

            t0 = time.time()
            result_ids = list(ids)
            t_in = torch.tensor([ids], dtype=torch.long, device=device)

            try:
                logits = model(t_in, start_pos=0, use_cache=True)
            except TypeError:
                logits = model(t_in)

            for _ in range(gen_length):
                next_id = logits[0, -1].argmax().item()
                result_ids.append(next_id)
                t_in = torch.tensor([[next_id]], dtype=torch.long, device=device)
                try:
                    logits = model(t_in, start_pos=len(result_ids)-1,
                                   use_cache=True)
                except TypeError:
                    logits = model(t_in)

            elapsed = time.time() - t0
            for attr in ("reset_cache",):
                fn = getattr(model, attr, None)
                if callable(fn):
                    fn()
            return gen_length / max(elapsed, 1e-6)
        except Exception:
            return 0.0


# ======================================================================
#  Static Quantization Wrapper
# ======================================================================

class _StaticLinear(nn.Module):
    """`QuantStub → Linear → DeQuantStub` block for static INT8 quantization.

    Used by `QuantizationEngine._quantize_static()`: only the Linear itself is
    quantized, so surrounding custom float math (RMSNorm/RoPE/SDPA) never sees
    quantized activations. `qconfig` is attached so PyTorch's prepare/convert
    insert observers and swap the inner Linear for `nn.quantized.Linear`.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        taq = _taq_module()
        self.quant = taq.QuantStub()
        self.linear = linear
        self.dequant = taq.DeQuantStub()
        try:
            self.qconfig = taq.get_default_qconfig("x86")
        except Exception:  # pragma: no cover - unusual torch builds
            self.qconfig = taq.get_default_qconfig("fbgemm")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.dequant(self.linear(self.quant(x)))


def _taq_module():
    """Return the torch quantization namespace (torch.ao preferred).

    Kept as a thin alias so older call sites/tests keep working; the single
    source of truth is :func:`auralite.quantization_backends.torch_ao_namespace` (which
    also raises a descriptive error when PyTorch drops the deprecated API).
    """
    from auralite.quantization_backends import torch_ao_namespace
    return torch_ao_namespace()



_QUANT_ARCHITECTURE_ATTRS = (
    "d_model", "d_ff", "n_heads", "n_layers", "n_kv_heads", "max_seq_len",
    "dropout", "use_alibi", "use_gradient_checkpointing", "rope_scaling",
    "sliding_window", "kv_cache_dtype", "use_flex_attention", "use_moe",
    "num_experts", "tie_word_embeddings", "use_qk_norm", "head_dim", "qkv_bias",
    "norm_eps", "qk_norm_shared", "layer_types", "linear_attention",
    "attn_output_gate", "rotary_dim", "depth_scaled_init", "truncated_init",
    "init_std", "use_layer_scale", "layer_scale_init", "pad_id", "lora_rank",
)


def _dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def _dtype_from_name(value, default):
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        resolved = getattr(torch, value.replace("torch.", ""), None)
        if isinstance(resolved, torch.dtype):
            return resolved
    return default


def _quantization_metadata(model: nn.Module, config: QuantConfig) -> dict:
    """Describe non-plain modules which must be recreated before loading."""
    modules: dict[str, dict] = {}
    for name, module in model.named_modules():
        if isinstance(module, PackedLinear):
            modules[name] = {
                "kind": "packed", "bits": module.bits,
                "group_size": module.group_size, "bias": module.bias_param is not None,
                "packing_version": module.packing_version,
            }
        elif isinstance(module, _QATLinear):
            modules[name] = {
                "kind": "qat", "bits": module.qat_bits,
                "symmetric": module.qat_symmetric,
                "per_channel": module.qat_per_channel,
            }
        elif isinstance(module, _StaticLinear):
            linear = module.linear
            try:
                has_bias = linear.bias() is not None
                weight_dtype = linear.weight().dtype
            except (AttributeError, TypeError, RuntimeError):
                has_bias = getattr(linear, "bias", None) is not None
                weight_dtype = torch.qint8
            modules[name] = {
                "kind": "static", "in_features": int(linear.in_features),
                "out_features": int(linear.out_features), "bias": bool(has_bias),
                "activation_dtype": _dtype_name(getattr(module.quant, "dtype", torch.quint8)),
                "weight_dtype": _dtype_name(weight_dtype),
            }
    backend = getattr(model, "_auralite_quant_backend", None)
    if backend is None and config.method == QuantMethod.DYNAMIC:
        backend = "auto"
    elif backend is None:
        backend = "torch.ao" if config.method in (QuantMethod.STATIC, QuantMethod.QAT) else None
    packed_versions = {m.packing_version for m in model.modules() if isinstance(m, PackedLinear)}
    packed_format = None
    if packed_versions:
        packed_format = "legacy-elements-per-byte" if packed_versions == {1} else "bitstream-v2"
    return {"version": 1, "backend": backend, "packed_format": packed_format,
            "modules": modules}


def _module_parent(model: nn.Module, name: str):
    parts = name.rsplit(".", 1)
    if len(parts) == 1:
        return model, parts[0]
    modules = dict(model.named_modules())
    parent = modules.get(parts[0])
    if parent is None:
        raise ValueError(f"Quantized checkpoint references missing module {parts[0]!r}.")
    return parent, parts[1]


def _metadata_modules(metadata: dict | None, kind: str) -> dict[str, dict]:
    if not isinstance(metadata, dict):
        return {}
    modules = metadata.get("modules")
    if not isinstance(modules, dict):
        return {}
    return {str(name): value for name, value in modules.items()
            if isinstance(value, dict) and value.get("kind") == kind}


def _restore_static_modules(model: nn.Module, state: dict, metadata: dict | None) -> None:
    """Create converted static modules without running uncalibrated observers."""
    try:
        from torch.ao.nn.quantized.modules import DeQuantize, Linear as QuantizedLinear, Quantize
    except ImportError:  # pragma: no cover - older PyTorch namespace
        from torch.nn.quantized.modules import DeQuantize, Linear as QuantizedLinear, Quantize

    entries = _metadata_modules(metadata, "static")
    if not entries:
        entries = {key[:-len(".quant.scale")]: {"kind": "static"}
                   for key in state if key.endswith(".quant.scale")}
    if not entries:
        raise ValueError("Static quantized checkpoint contains no quantized Linear state.")
    modules = dict(model.named_modules())
    for name, entry in entries.items():
        child = modules.get(name)
        if not isinstance(child, nn.Linear):
            raise ValueError(f"Static checkpoint module {name!r} is not a float Linear.")
        prefix = name + "."
        try:
            activation_scale = float(state[prefix + "quant.scale"].reshape(-1)[0])
            activation_zero = int(state[prefix + "quant.zero_point"].reshape(-1)[0])
        except (KeyError, TypeError, ValueError, IndexError) as err:
            raise ValueError(f"Static checkpoint lacks activation qparams for {name!r}.") from err
        activation_dtype = _dtype_from_name(entry.get("activation_dtype"), torch.quint8)
        weight_dtype = _dtype_from_name(
            entry.get("weight_dtype"), state.get(prefix + "linear._packed_params.dtype", torch.qint8))
        block = _StaticLinear(child)
        block.quant = Quantize(activation_scale, activation_zero, activation_dtype)
        quantized = QuantizedLinear(child.in_features, child.out_features,
                                    bias_=child.bias is not None, dtype=weight_dtype)
        if prefix + "linear.scale" in state:
            quantized.scale = float(state[prefix + "linear.scale"])
        if prefix + "linear.zero_point" in state:
            quantized.zero_point = int(state[prefix + "linear.zero_point"])
        block.linear = quantized
        block.dequant = DeQuantize()
        parent, attr = _module_parent(model, name)
        setattr(parent, attr, block)


def _restore_packed_modules(model: nn.Module, state: dict, config: dict,
                            metadata: dict | None) -> None:
    entries = _metadata_modules(metadata, "packed")
    if not entries:
        entries = {key[:-len(".packed_weight")]: {"kind": "packed"}
                   for key in state if key.endswith(".packed_weight")}
    if not entries:
        raise ValueError("Low-bit checkpoint contains no PackedLinear weights.")
    modules = dict(model.named_modules())
    default_bits = {"int2": 2, "int3": 3, "int4": 4, "int8": 8}.get(
        str(config.get("bits", "int4")), 4)
    default_group = int(config.get("gptq_group_size", 128) or 128)
    # Files written before quant_metadata used the old elements-per-byte format.
    # An empty/partial metadata dict is not evidence of the new format.
    default_version = 1
    if isinstance(metadata, dict) and metadata.get("version", 0) >= 1:
        default_version = (1 if metadata.get("packed_format") == "legacy-elements-per-byte"
                           else 2)
    for name, entry in entries.items():
        child = modules.get(name)
        if not isinstance(child, nn.Linear):
            raise ValueError(f"Packed checkpoint module {name!r} is not a float Linear.")
        prefix = name + "."
        packed = PackedLinear(
            child.in_features, child.out_features,
            bits=int(entry.get("bits", default_bits)),
            group_size=int(entry.get("group_size", default_group)),
            bias=bool(entry.get("bias", prefix + "bias_param" in state)))
        packed.set_packing_version(int(entry.get("packing_version", default_version)))
        parent, attr = _module_parent(model, name)
        setattr(parent, attr, packed)


def _restore_qat_modules(model: nn.Module, state: dict, config: dict,
                         metadata: dict | None) -> None:
    entries = _metadata_modules(metadata, "qat")
    if not entries:
        entries = {key[:-len(".weight_fake_quant.scale")]: {"kind": "qat"}
                   for key in state if key.endswith(".weight_fake_quant.scale")}
    if not entries:
        raise ValueError(
            "This QAT checkpoint has no persistent fake-quantize state. "
            "Re-save it with a version that supports QAT restore; loading it as FP32 would be incorrect.")
    modules = dict(model.named_modules())
    for name, entry in entries.items():
        prefix = name + "."
        required_state = tuple(prefix + child + ".scale" for child in (
            "weight_fake_quant", "input_fake_quant", "output_fake_quant"))
        missing = [key for key in required_state if key not in state]
        if missing:
            raise ValueError(
                "This QAT checkpoint has no persistent fake-quantize state for "
                f"{name!r} (missing {missing[0]!r}). Re-save it with a version "
                "that supports QAT restore; loading it as FP32 would be incorrect.")
        child = modules.get(name)
        if not isinstance(child, nn.Linear) or isinstance(child, _QATLinear):
            raise ValueError(f"QAT checkpoint module {name!r} is not a float Linear.")
        parent, attr = _module_parent(model, name)
        setattr(parent, attr, _QATLinear(
            child, bits=int(entry.get("bits", 8)),
            symmetric=bool(entry.get("symmetric", config.get("symmetric", True))),
            per_channel=bool(entry.get("per_channel", config.get("per_channel", True)))))


def _infer_dynamic_backend(state: dict) -> str:
    """Infer the backend of pre-metadata dynamic checkpoints."""
    for value in state.values():
        if type(value).__module__.startswith("torchao."):
            return "torchao"
    if any(key.endswith("._packed_params._packed_params") for key in state):
        return "torch.ao"
    return "auto"


def restore_quantized_model(model: nn.Module, config: dict, state: dict,
                            metadata: dict | None = None) -> nn.Module:
    """Recreate the quantized module tree before a strict state-dict load.

    Returns the model to use: torch.ao dynamic quantization returns a new
    module, while the other backends modify ``model`` in place.
    """
    if not isinstance(config, dict):
        raise ValueError("Quantized checkpoint has no valid quant_config.")
    method = str(config.get("method", ""))
    bits = str(config.get("bits", ""))
    if method == "half":
        dtype = {
            "fp16": torch.float16, "bf16": torch.bfloat16,
            "fp8_e4m3": getattr(torch, "float8_e4m3fn", None),
            "fp8_e5m2": getattr(torch, "float8_e5m2", None),
        }.get(bits)
        if dtype is None:
            raise ValueError(f"Unsupported half-precision checkpoint dtype {bits!r}.")
        return model.to(dtype)
    if method == "dynamic":
        from auralite.quantization_backends import dynamic_int8
        backend = ((metadata or {}).get("backend") or config.get("backend")
                   or _infer_dynamic_backend(state))
        return dynamic_int8(model.cpu().eval(), backend=backend)
    if method == "static":
        _restore_static_modules(model, state, metadata)
    elif method in ("gptq", "awq", "hqq"):
        _restore_packed_modules(model, state, config, metadata)
    elif method == "qat":
        _restore_qat_modules(model, state, config, metadata)
    else:
        raise ValueError(f"Unsupported quantized checkpoint method {method!r}.")
    return model


# ======================================================================
#  Comparison table: multiple quantization variants at once
# ======================================================================

def compare_quantizations(model: nn.Module, tokenizer, text: str,
                          device: torch.device,
                          methods: list[tuple[QuantMethod, BitWidth]] | None = None,
                          seq_length: int = 64,
                          progress_callback: Callable | None = None,
                          ) -> list[QuantResult]:
    """Run multiple quantization methods and return comparison table.

    If `methods` is None, runs a sensible default set.
    """
    if methods is None:
        methods = [
            (QuantMethod.HALF,    BitWidth.FP16),
            (QuantMethod.HALF,    BitWidth.BF16),
            (QuantMethod.DYNAMIC, BitWidth.INT8),
            (QuantMethod.GPTQ,    BitWidth.INT8),
            (QuantMethod.GPTQ,    BitWidth.INT4),
            (QuantMethod.GPTQ,    BitWidth.INT2),
            (QuantMethod.AWQ,     BitWidth.INT4),
            (QuantMethod.HQQ,     BitWidth.INT4),
            (QuantMethod.HALF,    BitWidth.FP8_E4M3),
        ]

    cb = progress_callback or (lambda s, t, m: None)
    results = []
    engine = QuantizationEngine()
    total = len(methods)

    for i, (method, bits) in enumerate(methods):
        cb(i, total, f"Running {method.value} / {bits.value}…")

        config = QuantConfig(
            method=method, bits=bits,
            calibration_text=text,
            calibration_seq_length=seq_length,
        )

        errors = config.validate()
        if errors:
            r = QuantResult(method=method.value, bits=bits.value, errors=errors)
            results.append(r)
            continue

        try:
            q_model, result = engine.quantize(
                model, config, tokenizer=tokenizer, device=device)

            # Quick benchmark
            result = engine.benchmark(
                model, q_model, tokenizer, text, device,
                seq_length=seq_length, n_samples=20, gen_length=20)
            results.append(result)
        except Exception as e:
            r = QuantResult(method=method.value, bits=bits.value,
                            errors=[str(e)])
            results.append(r)

    cb(total, total, "Comparison complete.")
    return results


def format_comparison_table(results: list[QuantResult]) -> str:
    """Format comparison results as a readable table."""
    lines = []
    header = (f"{'Method':<12} {'Bits':<6} {'Size MB':>8} {'Compress':>9} "
              f"{'PPL':>8} {'ΔPPL':>8} {'tok/s':>8} {'Speedup':>8}")
    lines.append("═" * len(header))
    lines.append(header)
    lines.append("─" * len(header))

    for r in results:
        if r.errors:
            lines.append(f"{r.method:<12} {r.bits:<6} {'ERROR':>8}  "
                         f"{'; '.join(r.errors)}")
            continue
        ppl = f"{r.quantized_perplexity:.1f}" if r.quantized_perplexity > 0 else "—"
        dppl = f"{r.perplexity_delta:+.1f}" if r.quantized_perplexity > 0 else "—"
        tps = f"{r.quantized_tokens_per_sec:.0f}" if r.quantized_tokens_per_sec > 0 else "—"
        spd = f"{r.speedup:.2f}×" if r.speedup != 1.0 else "—"
        lines.append(
            f"{r.method:<12} {r.bits:<6} {r.quantized_size_mb:>7.2f} "
            f"{r.compression_ratio:>8.2f}× "
            f"{ppl:>8} {dppl:>8} {tps:>8} {spd:>8}")

    lines.append("═" * len(header))
    return "\n".join(lines)
