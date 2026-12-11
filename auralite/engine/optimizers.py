"""optimizers.py — Optimizers: Muon (Newton–Schulz orthogonalised momentum) and helpers.

Extracted verbatim from `auralite/engine/_legacy.py` (v2.6.5); `_legacy` re-exports
every name below, so `auralite.engine.<name>` keeps working.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.optim as optim
import logging

from auralite.kernels.stochastic_round import (
    stochastic_round_to_dtype,
    triton_stochastic_round,
)

logger = logging.getLogger("auralite")


def _newton_schulz_ortho(grad: torch.Tensor, ns_steps: int, eps: float) -> torch.Tensor:
    """Quintic Newton–Schulz iteration approximating the nearest
    semi-orthogonal matrix (the UV^T factor) of ``grad``.

    Runs in bf16 on CUDA (as in the reference implementation) and in fp32 on
    CPU, where bf16 matmul throughput is poor and precision is cheap.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    compute_dtype = torch.bfloat16 if (grad.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = grad.to(compute_dtype)

    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT

    # clamp the spectral norm below 1 so the iteration converges
    X = X / (X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    for _ in range(ns_steps):
        gram = X @ X.mT
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        X = torch.addmm(X, gram_update, X, beta=a, alpha=1.0)

    if transpose:
        X = X.mT
    return X

def _muon_adjust_lr(lr: float, adjust_lr_fn: str, shape: torch.Size) -> float:
    """Shape-aware LR scaling for Muon updates.

    - ``"original"``        : lr * sqrt(max(1, fan_out / fan_in)) — Keller Jordan
    - ``"match_rms_adamw"`` : lr * 0.2 * sqrt(max(fan_out, fan_in)) — matches the
      update RMS of AdamW, so AdamW-tuned LRs transfer (Moonlight default)
    - ``"spectral_unclamped"`` : lr * sqrt(fan_out / fan_in)
    """
    out_dim, in_dim = shape[:2]
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(out_dim, in_dim))
    if adjust_lr_fn == "spectral_unclamped":
        return lr * math.sqrt(out_dim / in_dim)
    return lr * math.sqrt(max(1.0, out_dim / in_dim))

class Muon(optim.Optimizer):
    """Muon: MomentUm Orthogonalized by Newton–Schulz.

    Accepts ONLY 2-D parameters (hidden weight matrices). Pair with an AdamW
    group for embeddings / LM head / norms / LoRA — conveniently produced by
    :func:`split_parameters_for_muon`.
    """

    def __init__(self, params, lr: float = 0.02, weight_decay: float = 0.0,
                 momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, eps: float = 1e-7,
                 adjust_lr_fn: str = "match_rms_adamw",
                 stochastic_round: bool = True):
        if adjust_lr_fn not in ("original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Unknown adjust_lr_fn: {adjust_lr_fn!r}")
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                        nesterov=nesterov, ns_steps=ns_steps, eps=eps,
                        adjust_lr_fn=adjust_lr_fn,
                        stochastic_round=stochastic_round)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2-D parameters, got shape {tuple(p.shape)}. "
                        "Use split_parameters_for_muon(model) to separate embeddings/"
                        "norms/scalars into an AdamW group."
                    )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr         = group["lr"]
            wd         = group["weight_decay"]
            momentum   = group["momentum"]
            nesterov   = group["nesterov"]
            ns_steps   = group["ns_steps"]
            eps        = group["eps"]
            adjust_fn  = group["adjust_lr_fn"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]

                use_sr     = group.get("stochastic_round", True)

                # Update the momentum buffer in FP32, with stochastic rounding back
                new_buf_fp32 = torch.lerp(buf.float(), grad.float(), 1.0 - momentum)
                if use_sr:
                    triton_stochastic_round(new_buf_fp32, buf.dtype, out=buf)
                else:
                    buf.copy_(new_buf_fp32.to(buf.dtype))

                update = grad.float().lerp(buf.float(), momentum) if nesterov else buf.float()

                p_fp32 = p.float()
                if wd:
                    p_fp32.mul_(1.0 - lr * wd)

                splits = getattr(p, "_muon_splits", None)
                if splits is not None:
                    update_chunks = torch.split(update, splits, dim=0)
                    p_chunks = torch.split(p_fp32, splits, dim=0)
                    for u_chunk, p_chunk in zip(update_chunks, p_chunks, strict=True):
                        ortho_chunk = _newton_schulz_ortho(u_chunk, ns_steps, eps)
                        chunk_lr = _muon_adjust_lr(lr, adjust_fn, u_chunk.shape)
                        p_chunk.add_(ortho_chunk.float(), alpha=-chunk_lr)
                else:
                    ortho = _newton_schulz_ortho(update, ns_steps, eps)
                    adjusted_lr = _muon_adjust_lr(lr, adjust_fn, p.shape)
                    p_fp32.add_(ortho.float(), alpha=-adjusted_lr)

                if use_sr:
                    triton_stochastic_round(p_fp32, p.dtype, out=p)
                else:
                    p.copy_(p_fp32.to(p.dtype))

        return loss

def split_parameters_for_muon(model: nn.Module):
    """Split trainable parameters into (muon_params, adam_decay, adam_no_decay).

    - Embeddings, norms, scalars (ndim < 2)  -> AdamW without weight decay
    - 2-D matrices inside transformer blocks -> Muon
    - everything else (e.g. an untied LM head) -> AdamW with weight decay

    With tied embeddings the shared matrix is registered under
    ``embedding.weight`` and therefore correctly lands in the AdamW group.
    """
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _no_weight_decay(name, param):
            adam_no_decay.append(param)
        elif param.ndim == 2 and "layers." in name:
            muon_params.append(param)
        else:
            adam_decay.append(param)
    return muon_params, adam_decay, adam_no_decay


def setup_native_bf16_precision(model: nn.Module) -> tuple[int, int]:
    """Prepare the parameters for native BF16 training:
    - the transformer's 2-D matrices stay in bfloat16;
    - embeddings, norms, the LM head, biases and LayerScale stay in float32.
    Returns ``(kept bf16, kept fp32)``.
    """
    muon_params, adam_decay, adam_no_decay = split_parameters_for_muon(model)
    n_bf16 = 0
    for p in muon_params:
        p.data = p.data.to(torch.bfloat16)
        n_bf16 += 1

    n_fp32 = 0
    for p in adam_decay + adam_no_decay:
        p.data = p.data.to(torch.float32)
        n_fp32 += 1

    return n_bf16, n_fp32

def _no_weight_decay(name: str, param: torch.Tensor) -> bool:
    """Norm gains, embeddings, biases and other <2-D tensors are not decayed."""
    return "norm" in name or "embedding" in name or param.ndim < 2


def adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """AdamW parameter groups: decay the weight matrices only (2.8).

    2.7 passed ``model.parameters()`` with one weight decay, which also pulled
    every RMSNorm/QK-norm gain and the token embedding towards zero. The Muon
    path already excluded them (:func:`split_parameters_for_muon`); AdamW now
    follows the same rule, which is the usual practice (GPT-2/nanoGPT, LLaMA).
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if _no_weight_decay(name, param) else decay).append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class _ChainedOptimizers:
    """Thin wrapper that steps several optimizers as one (Muon + AdamW).

    Exposes just what the training loop touches: zero_grad, step, state_dict
    and load_state_dict (with scalar optimizer states moved to device by
    ``_move_optimizer_state_to_device``).
    """

    def __init__(self, *optimizers):
        self.optimizers = [o for o in optimizers if o is not None]

    @property
    def param_groups(self) -> list[dict]:
        """The sub-optimizers' parameter groups, as they are now.

        2.18: a list made once went stale when ``load_state_dict`` replaced
        the sub-optimizers' group dicts: the learning-rate schedule then set
        the rate of groups no optimizer read, and a continued Muon run (2.6 to
        2.17) trained at the rate saved in its checkpoint, whatever the
        schedule said.
        """
        return [pg for o in self.optimizers for pg in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        loss = None
        for opt in self.optimizers:
            out = opt.step(closure) if closure is not None else opt.step()
            if out is not None:
                loss = out
        return loss

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, state):
        if not isinstance(state, (list, tuple)) or len(state) != len(self.optimizers):
            raise ValueError("Chained optimizer state does not match the optimizer layout")
        for opt, sub in zip(self.optimizers, state, strict=True):
            opt.load_state_dict(sub)


__all__ = ["Muon", "split_parameters_for_muon", "setup_native_bf16_precision", "stochastic_round_to_dtype", "triton_stochastic_round"]
