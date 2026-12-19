"""OpenAI-compatible FastAPI server for AuraLite.

Usage:
    AURALITE_MODEL=/path/to/model.pt uvicorn server.openai_server:app --host 0.0.0.0 --port 8000

Environment:
    AURALITE_MODEL          checkpoint to load at startup
    AURALITE_API_KEY        if set, endpoints (except /health) require
                            `Authorization: Bearer <key>`
    AURALITE_MAX_CONCURRENT max in-flight generation requests (default 4);
                            excess requests get HTTP 503 `server is busy`
    AURALITE_RATE_LIMIT     requests per minute per client (default 60)
    AURALITE_QUEUE_TIMEOUT  seconds a request may wait for a free generation
                            slot before HTTP 503 (default 10; 0 = fail fast)
    AURALITE_CORS_ORIGINS   comma-separated origins to allow (default: none)
    AURALITE_MAX_BODY_MB    maximum request body size in MB (default 16)
    AURALITE_MAX_CLIENTS    max distinct rate-limit buckets kept in memory
                            (default 10000; expired buckets are pruned)
    AURALITE_CPU_INT8       =1 to dynamically INT8-quantize the model at load
                            (inference-only; faster on VNNI-class CPUs, can be
                            slower on tiny containers — benchmark first)
    AURALITE_MAX_TOKENS     most tokens one request may generate (default
                            8192): OpenAI `max_tokens` above it is rejected
                            with 422, Ollama `num_predict` is clamped to it and
                            -1 / -2 ("no limit" / "fill the context") mean it
    AURALITE_CONTEXT_WINDOW tokens a generated token attends to: auto (default,
                            the trained length), full (the 2.10 behaviour) or
                            a number — see AuraLiteEngine.set_context_window
    AURALITE_MAX_BATCH      generations that decode together in one forward
                            pass (default 4; 1 = one at a time, as in 2.13)

2.14: `n` (up to 16 choices) and `logprobs` / `top_logprobs` (up to 20, native
models) on /v1/completions and /v1/chat/completions, streaming included. The
choices of one request decode together (batched decoding) unless a `seed` asks
for reproducible output; then they run one after another.

2.17: `response_format` (`json_object`, `json_schema`) and `tools` /
`tool_choice` on /v1/chat/completions, `format` and `tools` on the Ollama
endpoints: native models decode under a JSON grammar (constrained decoding,
`auralite/engine/structured.py`), GGUF models under a llama.cpp grammar.

NOTE: run with a single uvicorn worker (the default). Generation state and the
rate limiter are per-process; multiple workers would load N model copies and
fragment the rate limiting.
"""
from __future__ import annotations

import hmac
import json
import os
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Iterator

try:
    from fastapi import Depends, FastAPI, HTTPException, Request, Response
    from fastapi.responses import JSONResponse, StreamingResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel, Field, field_validator
    from starlette.exceptions import HTTPException as StarletteHTTPException
except Exception as e:  # pragma: no cover - optional dependency
    raise ImportError("Install serving dependencies: pip install fastapi uvicorn pydantic") from e

from auralite.engine import AuraLiteEngine
from auralite.engine import structured as _structured
from auralite.engine.sampling import token_logprobs
from auralite.engine.utils import sanitize_prompt

try:  # backend adapter (Torch / GGUF / HF) used for routing and /health
    from auralite.engine.backends import BaseBackend, get_backend
except Exception:  # pragma: no cover - defensive: engine always ships backends
    BaseBackend = None  # type: ignore[assignment]
    get_backend = None  # type: ignore[assignment]

try:  # Ollama-compatible payload builders (/api/*)
    from auralite.server.ollama_compat import (
        ollama_chat_response, ollama_error, ollama_generate_response, ollama_tags,
    )
except Exception:  # pragma: no cover - running as a loose script
    from ollama_compat import (  # type: ignore[no-redef]
        ollama_chat_response, ollama_error, ollama_generate_response, ollama_tags,
    )

try:  # chat-interface support for exact chat-usage accounting
    from auralite.chat_interface import ChatHistory, apply_chat_template
    HAS_CHAT = True
except Exception:  # pragma: no cover - optional
    HAS_CHAT = False

try:  # hashed bag-of-words embeddings shared with the RAG stack
    from auralite.web_tools import hash_embedding
except Exception:  # pragma: no cover - optional
    hash_embedding = None

def _package_version() -> str:
    """The one version source: `auralite.__version__`.

    v2.6.5: the old fallback hardcoded "2.6.4", which is precisely the drift the
    release checklist exists to prevent — if the package metadata is unavailable
    we ask the installed distribution instead, and never invent a number.
    """
    try:
        from auralite import __version__ as version
        return version
    except Exception:  # pragma: no cover - packaging/metadata problems only
        try:
            from importlib.metadata import version as _dist_version
            return _dist_version("auralite-ai")
        except Exception:
            return "0.0.0+unknown"


_AURALITE_VERSION = _package_version()

# ---------------------------------------------------------------------------
# Shutdown coordination + minimal Prometheus-style metrics (no extra deps)
# ---------------------------------------------------------------------------
_shutdown = threading.Event()
_START_TIME = time.time()
_metrics_lock = threading.Lock()
_metrics: dict[str, Any] = {
    "requests_total": {},          # path -> count
    "tokens_generated_total": 0,
    "errors_total": 0,
    "inflight": 0,
}


def _metric(name: str, amount: float = 1, key: str | None = None) -> None:
    with _metrics_lock:
        if key is None:
            _metrics[name] = _metrics.get(name, 0) + amount
        else:
            bucket = _metrics.setdefault(name, {})
            bucket[key] = bucket.get(key, 0) + amount


def render_metrics() -> str:
    """Prometheus text exposition format (text/plain; version=0.0.4)."""
    with _metrics_lock:
        requests_by_path = dict(_metrics.get("requests_total", {}))
        tokens = _metrics.get("tokens_generated_total", 0)
        errors = _metrics.get("errors_total", 0)
        inflight = _metrics.get("inflight", 0)
        audio_seconds = _metrics.get("audio_seconds_generated_total", 0)
    lines = [
        "# HELP auralite_uptime_seconds Seconds since the server started.",
        "# TYPE auralite_uptime_seconds gauge",
        f"auralite_uptime_seconds {time.time() - _START_TIME:.3f}",
        "# HELP auralite_requests_total HTTP requests handled, by path.",
        "# TYPE auralite_requests_total counter",
    ]
    for path, count in sorted(requests_by_path.items()):
        lines.append(f'auralite_requests_total{{path="{path}"}} {count}')
    lines += [
        "# HELP auralite_tokens_generated_total Completion tokens produced.",
        "# TYPE auralite_tokens_generated_total counter",
        f"auralite_tokens_generated_total {tokens}",
        "# HELP auralite_errors_total Unhandled server errors.",
        "# TYPE auralite_errors_total counter",
        f"auralite_errors_total {errors}",
        "# HELP auralite_generations_inflight Generations currently running.",
        "# TYPE auralite_generations_inflight gauge",
        f"auralite_generations_inflight {inflight}",
        "# HELP auralite_model_loaded 1 when a model engine is loaded.",
        "# TYPE auralite_model_loaded gauge",
        f"auralite_model_loaded {1 if _engine is not None else 0}",
        "# HELP auralite_audio_seconds_generated_total Seconds of speech synthesized (2.30).",
        "# TYPE auralite_audio_seconds_generated_total counter",
        f"auralite_audio_seconds_generated_total {audio_seconds}",
    ]
    return "\n".join(lines) + "\n"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Mark shutdown so in-flight SSE streams stop generating cleanly.

    `_shutdown` is cleared on startup: a restarted server (uvicorn reload,
    `TestClient` reuse, embedding in tests) must be able to stream again —
    otherwise every SSE response ends immediately after the first shutdown.
    """
    _shutdown.clear()
    try:
        yield
    finally:
        _shutdown.set()


_engine: AuraLiteEngine | None = None
_rate_bucket: dict[str, list[float]] = {}
_rate_bucket_pruned_at = 0.0
_gen_semaphore = threading.BoundedSemaphore(
    max(1, int(os.environ.get("AURALITE_MAX_CONCURRENT", "4"))))


def _cors_origins() -> list[str]:
    """Origins from ``AURALITE_CORS_ORIGINS`` (comma-separated, empty = disabled)."""
    return [o.strip() for o in os.environ.get("AURALITE_CORS_ORIGINS", "").split(",") if o.strip()]


def create_app() -> FastAPI:
    """Build the FastAPI app (a factory so tests can vary env-driven middleware)."""
    application = FastAPI(title="AuraLite OpenAI-Compatible Server",
                          version=_AURALITE_VERSION, lifespan=lifespan)

    origins = _cors_origins()
    if origins:
        # Off by default: browsers are only allowed in when the operator opts in.
        from fastapi.middleware.cors import CORSMiddleware
        application.add_middleware(CORSMiddleware, allow_origins=origins,
                                   allow_methods=["*"], allow_headers=["*"])

    @application.middleware("http")
    async def _count_requests(request: Request, call_next):
        _metric("requests_total", key=request.url.path)
        try:
            response = await call_next(request)
        except Exception:
            _metric("errors_total")
            raise
        if response.status_code >= 500:
            _metric("errors_total")
        return response

    @application.middleware("http")
    async def _limit_body_size(request: Request, call_next):
        max_bytes = int(float(os.environ.get("AURALITE_MAX_BODY_MB", "16")) * 1024 * 1024)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={"error": {"message": f"request body larger than "
                                            f"{max_bytes // (1024 * 1024)} MB",
                                   "type": "invalid_request_error"}},
            )
        return await call_next(request)

    return application


app = create_app()

MODEL_ID = os.environ.get("AURALITE_MODEL_ID", "auralite")


DEFAULT_MAX_TOKENS_CAP = 8192


def max_tokens_cap() -> int:
    """Most tokens one request may generate (`AURALITE_MAX_TOKENS`, 2.11)."""
    raw = os.environ.get("AURALITE_MAX_TOKENS", "")
    try:
        return max(1, int(raw)) if raw.strip() else DEFAULT_MAX_TOKENS_CAP
    except ValueError:
        return DEFAULT_MAX_TOKENS_CAP


def _check_max_tokens(value: int) -> int:
    cap = max_tokens_cap()
    if value > cap:
        raise ValueError(f"max_tokens must be <= {cap} (the server's AURALITE_MAX_TOKENS)")
    return value


class _SamplingOptions(BaseModel):
    """Sampling knobs shared by both OpenAI-shaped endpoints.

    v2.6.5: `stop`, `seed`, `top_k`, `repetition_penalty` and
    `stream_options.include_usage` were accepted-nowhere before; clients that
    relied on them silently got default behaviour.
    """

    temperature: float = Field(default=0.8, ge=0.0, le=5.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0, le=1000)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=4.0)
    # 2.8: OpenAI's presence/frequency penalties (same ranges). Before 2.8
    # pydantic dropped them, so non-zero values were silently ignored.
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    stop: str | list[str] | None = None
    stream_options: dict[str, Any] | None = None

    def stops(self) -> list[str]:
        if self.stop is None:
            return []
        stops = [self.stop] if isinstance(self.stop, str) else list(self.stop)
        return [s for s in stops if s]

    def include_usage(self) -> bool:
        return bool((self.stream_options or {}).get("include_usage"))


class CompletionRequest(_SamplingOptions):
    model: str = MODEL_ID
    prompt: str | list[str]
    max_tokens: int = Field(default=128, ge=0)
    stream: bool = False
    # Declared so that requests asking for them get an honest 400 instead of
    # being silently ignored (see `_unsupported`); the defaults are accepted.
    # 2.14: n (1..MAX_CHOICES) and logprobs (0..MAX_LOGPROBS) are served.
    n: int = 1
    best_of: int | None = None
    logprobs: int | None = None
    echo: bool = False
    suffix: str | None = None

    _cap_max_tokens = field_validator("max_tokens")(_check_max_tokens)


class ChatMessage(BaseModel):
    role: str
    # 2.17: content parts, and the messages of tool calls (content may be null)
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    function_call: dict[str, Any] | None = None


class ChatCompletionRequest(_SamplingOptions):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    max_tokens: int = Field(default=128, ge=0)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    stream: bool = False
    n: int = 1
    logprobs: bool | None = None
    top_logprobs: int | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    functions: list[dict[str, Any]] | None = None
    function_call: str | dict[str, Any] | None = None

    _cap_max_tokens = field_validator("max_tokens")(_check_max_tokens)


class OllamaGenerateRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = ""
    stream: bool = True
    options: dict[str, Any] | None = None      # ollama-style sampling options
    format: str | dict[str, Any] | None = None


class OllamaChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    stream: bool = True
    options: dict[str, Any] | None = None
    format: str | dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None


#: Most choices (`n`) and alternatives per token (`logprobs`) one request may ask for.
MAX_CHOICES = 16
MAX_LOGPROBS = 20


def _unsupported(req: BaseModel) -> list[tuple[str, str]]:
    """(param, reason) for every requested feature this server cannot honour.

    Before v2.6.6 these parameters were dropped by pydantic and the client got
    HTTP 200 with something it had not asked for — one choice instead of `n`,
    no `logprobs`, plain text instead of JSON, no `tool_calls`. Default values
    (n=1, logprobs=false, tools=[], response_format text, …) stay accepted so
    ordinary OpenAI clients keep working.
    """
    problems: list[tuple[str, str]] = []
    get = lambda name: getattr(req, name, None)  # noqa: E731 - tiny local accessor

    n = get("n")
    if n is not None and not 1 <= int(n) <= MAX_CHOICES:
        problems.append(("n", f"n must be between 1 and {MAX_CHOICES}"))
    if (get("best_of") or 1) != 1:
        problems.append(("best_of", "only best_of=1 is supported"))
    logprobs = get("logprobs")
    if isinstance(logprobs, bool) or logprobs is None:      # chat: true / false
        top = get("top_logprobs")
        if top is not None and not 0 <= int(top) <= MAX_LOGPROBS:
            problems.append(("top_logprobs",
                             f"top_logprobs must be between 0 and {MAX_LOGPROBS}"))
        elif top and not logprobs:
            problems.append(("top_logprobs", "top_logprobs requires logprobs=true"))
    elif not 0 <= int(logprobs) <= MAX_LOGPROBS:            # completions: a count
        problems.append(("logprobs", f"logprobs must be between 0 and {MAX_LOGPROBS}"))
    if get("echo"):
        problems.append(("echo", "echo is not supported"))
    if get("suffix"):
        problems.append(("suffix", "suffix (fill-in-the-middle) is not supported"))
    response_format = get("response_format")
    if response_format and response_format.get("type", "text") not in (
            "text", "json_object", "json_schema"):
        problems.append(("response_format", "type must be text, json_object or json_schema"))
    # 2.17: JSON mode, JSON schemas and tools are served (see `_structured_request`)
    return problems


def reject_unsupported(req: BaseModel) -> None:
    problems = _unsupported(req)
    if problems:
        param, reason = problems[0]
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"Unsupported parameter '{param}': {reason}.",
            "type": "invalid_request_error", "param": param,
            "code": "unsupported_parameter"}})


class EmbeddingRequest(BaseModel):
    model: str = "auralite-embed"
    input: str | list[str]


def get_engine() -> AuraLiteEngine:
    global _engine
    if _engine is None:
        path = os.environ.get("AURALITE_MODEL")
        engine = AuraLiteEngine()
        if path:
            engine.load_model(path)
        # 2.11: generation window ("auto" = the trained length).
        engine.set_context_window(os.environ.get("AURALITE_CONTEXT_WINDOW", "auto"))
        _engine = engine
    return _engine


# ---------------------------------------------------------------------------
# Auth (optional): if AURALITE_API_KEY is set, every endpoint except /health
# requires `Authorization: Bearer <key>`.
# ---------------------------------------------------------------------------
_bearer = HTTPBearer(auto_error=False)


def _expected_api_keys() -> list[str]:
    """Keys from AURALITE_API_KEY — comma-separated values are all accepted."""
    raw = os.environ.get("AURALITE_API_KEY", "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def _constant_time_equal(a: str, b: str) -> bool:
    """Timing-safe string comparison (no early exit on first differing byte)."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def require_api_key(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    expected_keys = _expected_api_keys()
    if not expected_keys:
        return  # auth disabled
    provided = credentials.credentials if credentials is not None else ""
    # Compare against every configured key without short-circuiting, so timing
    # does not reveal which key (if any) matched.
    matched = False
    for expected in expected_keys:
        matched = _constant_time_equal(provided, expected) or matched
    if not matched:
        raise HTTPException(
            status_code=401,
            detail={"error": {"message": "invalid or missing API key",
                              "type": "authentication_error"}},
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# Rate limit + concurrency guard
# ---------------------------------------------------------------------------
def _prune_rate_bucket(now: float) -> None:
    """Drop expired/empty buckets so the limiter cannot leak memory.

    Before v2.6.5 `_rate_bucket` grew forever: every new client IP added a list
    that was never removed, so a long-running server could be pushed out of
    memory by scanning traffic alone.
    """
    global _rate_bucket_pruned_at
    _rate_bucket_pruned_at = now
    for key in [k for k, stamps in _rate_bucket.items()
                if not stamps or now - stamps[-1] >= 60.0]:
        _rate_bucket.pop(key, None)


def check_rate_limit(request: Request, max_per_minute: int | None = None) -> None:
    if max_per_minute is None:
        max_per_minute = int(os.environ.get("AURALITE_RATE_LIMIT", "60"))
    max_clients = max(64, int(os.environ.get("AURALITE_MAX_CLIENTS", "10000")))
    key = request.client.host if request.client else "local"
    now = time.time()

    events = [t for t in _rate_bucket.get(key, []) if now - t < 60]
    if len(events) >= max_per_minute:
        oldest = min(events)
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(max(1, int(60 - (now - oldest)) + 1))},
        )
    events.append(now)
    _rate_bucket[key] = events

    # Amortized cleanup: at most once a minute, or immediately once the table
    # grows past `AURALITE_MAX_CLIENTS` distinct clients.
    if len(_rate_bucket) > max_clients or (now - _rate_bucket_pruned_at) >= 60.0:
        _prune_rate_bucket(now)


class _Busy:
    """Context manager: wait for a free generation slot, then 503.

    ``AURALITE_MAX_CONCURRENT`` (default 4) requests generate at the same
    time; more would only make every one of them slower. Since 2.12 the
    concurrent generations are correct: each owns its KV cache and the engine
    interleaves their decode steps token by token (2.11 and earlier shared one
    cache, and concurrent requests returned corrupted text). A GGUF model runs
    one generation at a time and the others wait for it.

    v2.6.5: instead of rejecting immediately when all slots are taken, a request
    queues for ``AURALITE_QUEUE_TIMEOUT`` seconds (default 10). Bursty clients
    get answers instead of a 503 storm; only genuinely saturated servers answer
    `server is busy`.
    """

    def __enter__(self):
        timeout = float(os.environ.get("AURALITE_QUEUE_TIMEOUT", "10"))
        if timeout <= 0:
            acquired = _gen_semaphore.acquire(blocking=False)
        else:
            acquired = _gen_semaphore.acquire(timeout=timeout)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail={"error": {"message": "server is busy, retry later",
                                  "type": "rate_limit_error"}},
                headers={"Retry-After": "1"},
            )
        _metric("inflight")
        return self

    def __exit__(self, *exc):
        _metric("inflight", -1)
        _gen_semaphore.release()
        return False


def _backend(engine: AuraLiteEngine):
    """Backend adapter for `engine` (falls back to the engine itself)."""
    if get_backend is None:  # pragma: no cover - defensive
        return engine
    return get_backend(engine)


def cut_at_stop(text: str, stops: list[str]) -> str:
    """Truncate `text` at the earliest occurrence of any stop sequence."""
    hits = [text.find(s) for s in stops if s and s in text]
    return text[: min(hits)] if hits else text


class StopCollector:
    """Streaming stop-sequence filter for engines without native `stop`.

    Holds back up to ``max(len(stop)) - 1`` trailing characters so a stop
    sequence split across two tokens is never emitted, and flushes the tail when
    generation ends without a match.
    """

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buffer = ""
        self.hit = False

    def feed(self, piece: str) -> str:
        self.buffer += piece
        cut = cut_at_stop(self.buffer, self.stops)
        if cut is not self.buffer:          # a stop sequence is present
            self.hit = True
            self.buffer = ""
            return cut
        keep = max(0, self.max_len - 1)
        if len(self.buffer) <= keep:
            return ""
        out, self.buffer = self.buffer[:-keep] if keep else self.buffer, self.buffer[-keep:] if keep else ""
        return out

    def flush(self) -> str:
        if self.hit:
            return ""
        out, self.buffer = self.buffer, ""
        return out


@contextmanager
def seeded_rng(seed: int | None) -> Iterator[None]:
    """Make one request reproducible and leave the process RNG untouched.

    The native engine samples with the global torch/numpy generators, so a
    request-level seed is implemented by seeding those around the call and
    restoring the previous state afterwards (`AURALITE_SEED_SUPPORT` note:
    with a single worker this is exact; concurrent workers would interleave).
    """
    if seed is None:
        yield
        return
    try:
        import numpy as np
        import torch
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        yield
        return
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    try:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        yield
    finally:
        torch.set_rng_state(torch_state)
        np.random.set_state(numpy_state)


def _sampling_kwargs(req: _SamplingOptions) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"top_k": req.top_k, "top_p": req.top_p,
                              "repetition_penalty": req.repetition_penalty,
                              "min_p": req.min_p}
    # Only when requested: backends from before 2.8 do not take these kwargs.
    if req.presence_penalty:
        kwargs["presence_penalty"] = req.presence_penalty
    if req.frequency_penalty:
        kwargs["frequency_penalty"] = req.frequency_penalty
    return kwargs


def _usage_chunk(object_name: str, model: str, usage: dict[str, int],
                 chunk_id: str | None = None) -> str:
    """Final SSE chunk carrying usage (OpenAI `stream_options.include_usage`)."""
    chunk = {"id": chunk_id or f"{object_name}-{uuid.uuid4().hex}", "object": object_name,
             "created": int(time.time()), "model": model, "choices": [], "usage": usage}
    return json.dumps(chunk, ensure_ascii=False)


def _chat_prompt_text(engine: AuraLiteEngine, messages: list[dict[str, str]]) -> str:
    """The prompt the engine sees for `messages` — used for `prompt_tokens`.

    Shared by the streaming and non-streaming chat paths (and Ollama /api/chat):
    until v2.6.6 the streaming paths reported `prompt_tokens: 0`.
    """
    if HAS_CHAT:
        try:
            return apply_chat_template(
                ChatHistory.from_list(messages),
                template_name=getattr(engine, "default_chat_template", "chatml"),
                add_generation_prompt=True)
        except Exception:
            pass
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def _usage(engine: AuraLiteEngine, prompt_text: str | None, completion_text: str) -> dict[str, int]:
    """OpenAI-style token accounting (skipped gracefully without a tokenizer)."""
    try:
        prompt_tokens = len(engine.encode(prompt_text)) if prompt_text else 0
        completion_tokens = len(engine.encode(completion_text)) if completion_text else 0
        return {"prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens}
    except Exception:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus-style metrics (plain text; no authentication by design)."""
    return Response(content=render_metrics(), media_type="text/plain; version=0.0.4")


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    backend = _backend(engine)
    name = getattr(backend, "name", None) or getattr(engine, "backend", "torch")
    return {"ok": True, "backend": name, "model_loaded": engine.model is not None}


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
def list_models() -> dict[str, Any]:
    """Model catalog — OpenAI SDK clients (Open WebUI, LangChain, ...) call
    this on connect; a static answer keeps them happy."""
    engine = get_engine()
    model_id = MODEL_ID
    if engine.model is not None:
        arch = getattr(engine, "params_used", {}).get("backend", "torch")
        model_id = MODEL_ID if arch in ("torch", None) else f"{MODEL_ID}-{arch}"
    return {"object": "list", "data": [
        {"id": model_id, "object": "model", "created": 1760000000,
         "owned_by": "auralite", "permission": []},
        {"id": "auralite-embed", "object": "model", "created": 1760000000,
         "owned_by": "auralite", "permission": []},
    ]}


# ---------------------------------------------------------------------------
# Speech (2.30): OpenAI's /v1/audio/speech
# ---------------------------------------------------------------------------
_audio_engine: Any = None
_audio_error: str = ""


def get_audio_engine() -> Any:
    """The text-to-speech engine of ``AURALITE_AUDIO_MODEL`` (2.30), loaded once.

    The path is an AuraLite audio checkpoint (``auralite audio-train``). The engine
    stays ``None`` when the server runs without a voice - the endpoint answers 404
    with the variable it wants - and a checkpoint that fails to load leaves its
    error in :data:`_audio_error` for a 500 that names it.
    """
    global _audio_engine, _audio_error
    if _audio_engine is None and not _audio_error:
        path = os.environ.get("AURALITE_AUDIO_MODEL", "")
        if path:
            try:
                from auralite.audio_engine import AudioTTSEngine
                voice = AudioTTSEngine()
                voice.load_model(path)
                if os.environ.get("AURALITE_CPU_INT8", "") == "1":
                    voice.quantize_int8()    # the text model's switch, for a voice too
                _audio_engine = voice
            except Exception as err:                # a broken checkpoint is a 500, not a crash
                _audio_error = str(err)
    return _audio_engine


class SpeechRequest(BaseModel):
    model: str = "auralite-tts"
    input: str
    voice: str = "auralite"          # one voice per checkpoint; accepted for compatibility
    response_format: str = "wav"     # "wav" (RIFF) or "pcm" (raw little-endian s16)
    speed: float = 1.0


@app.post("/v1/audio/speech", dependencies=[Depends(require_api_key)])
def speech(req: SpeechRequest, request: Request) -> Response:
    """Speak `input` as OpenAI's Audio API does: the audio bytes of the voice.

    2.30: served by the audio checkpoint of ``AURALITE_AUDIO_MODEL``. For a
    one-voice checkpoint `voice` is accepted and ignored for compatibility;
    `speed` (0.25-4.0) is the engine's speech-rate multiplier, and
    `response_format` is "wav" (a RIFF file, the default) or "pcm" (raw
    little-endian 16-bit samples at the model's rate). A `voice` that names one
    of a multi-speaker checkpoint's speakers selects it; an unknown explicit
    name is rejected instead of silently speaking with speaker zero.
    """
    check_rate_limit(request)
    text = str(req.input or "")
    if not text.strip() or len(text) > 4096:
        raise HTTPException(status_code=400, detail={"error": {
            "message": "'input' must be a non-empty text of at most 4096 characters",
            "type": "invalid_request_error", "param": "input",
            "code": "invalid_value"}})
    if req.response_format not in ("wav", "pcm"):
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"Unsupported 'response_format' {req.response_format!r}: "
                       f"AuraLite speaks 'wav' and 'pcm'",
            "type": "invalid_request_error", "param": "response_format",
            "code": "unsupported_parameter"}})
    if not (0.25 <= float(req.speed) <= 4.0):
        raise HTTPException(status_code=400, detail={"error": {
            "message": "'speed' must be between 0.25 and 4.0",
            "type": "invalid_request_error", "param": "speed",
            "code": "invalid_value"}})
    voice = get_audio_engine()
    if voice is None:
        if _audio_error:
            raise HTTPException(status_code=500, detail={"error": {
                "message": f"the speech model failed to load: {_audio_error}",
                "type": "server_error"}})
        raise HTTPException(status_code=404, detail={"error": {
            "message": "no speech model: set AURALITE_AUDIO_MODEL to an audio "
                       "checkpoint (auralite audio-train)",
            "type": "invalid_request_error"}})
    with _Busy():
        speakers = [str(s) for s in (getattr(voice, 'config', {}).get('speakers') or [])]
        voice_was_provided = "voice" in getattr(req, "model_fields_set", set())
        if len(speakers) > 1 and voice_was_provided and req.voice not in speakers:
            raise HTTPException(status_code=400, detail={"error": {
                "message": f"Unknown voice {req.voice!r}; available voices: {', '.join(speakers)}",
                "type": "invalid_request_error", "param": "voice",
                "code": "invalid_value"}})
        who = req.voice if (speakers and req.voice in speakers) else None
        wav = voice.generate(text, speed=float(req.speed), speaker=who)
    rate = int(voice.config["sample_rate"])
    _metric("audio_seconds_generated_total", wav.numel() / max(1, rate))
    if req.response_format == "pcm":
        pcm = (wav.detach().cpu().clamp(-1.0, 1.0).numpy() * 32767.0).astype("<i2")
        return Response(content=pcm.tobytes(), media_type="audio/pcm")
    import io
    from auralite.audio_dsp import write_wav
    buf = io.BytesIO()
    write_wav(buf, wav, rate)
    return Response(content=buf.getvalue(), media_type="audio/wav")


# ---------------------------------------------------------------------------
# Several choices (`n`) and log-probabilities (2.14)
# ---------------------------------------------------------------------------
def _native_engine(engine: Any) -> bool:
    """Is a native AuraLite model loaded (per-token logits, batched decoding)?"""
    native = getattr(engine, "_native_model", None)
    if not callable(native):
        return False
    try:
        return native() is not None
    except Exception:
        return False


def _require_logprobs_support(engine: Any, param: str) -> None:
    if not _native_engine(engine):
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"Unsupported parameter '{param}': log-probabilities are only "
                       "returned for native AuraLite models, not GGUF or Hugging Face.",
            "type": "invalid_request_error", "param": param,
            "code": "unsupported_parameter"}})


class _TokenLog:
    """Log-probabilities of the tokens one choice generates.

    Passed to the engine as ``on_token``. :meth:`take` hands out the entries
    whose text starts within the first `upto` characters, so tokens that a
    stop sequence cut off are not reported. Values are those of the model's
    own distribution (raw logits), as vLLM reports them by default.
    """

    def __init__(self, engine: Any, top_n: int) -> None:
        self.engine = engine
        self.top_n = max(0, int(top_n))
        self._raw: list[tuple[int, float, list[tuple[int, float]]]] = []
        self._next = 0          # first entry not handed out yet
        self._chars = 0         # characters covered by the entries handed out

    def __call__(self, token_id: int, logits: Any) -> None:
        logprob, top = token_logprobs(logits, token_id, self.top_n)
        self._raw.append((int(token_id), logprob, top))

    def _text(self, token_id: int) -> str:
        try:
            return str(self.engine.decode([token_id]))
        except Exception:
            return ""

    def leading_whitespace(self) -> int:
        """Characters of whitespace the generated text starts with (chat strips them)."""
        text = "".join(self._text(t) for t, _lp, _top in self._raw)
        return len(text) - len(text.lstrip())

    def take(self, upto: int) -> list[tuple[str, float, list[tuple[str, float]]]]:
        out = []
        while self._next < len(self._raw) and self._chars < upto:
            token_id, logprob, top = self._raw[self._next]
            text = self._text(token_id)
            out.append((text, logprob, [(self._text(i), v) for i, v in top]))
            self._chars += len(text)
            self._next += 1
        return out


def _completion_logprobs(entries: list, top_n: int, offset: int = 0) -> dict[str, Any]:
    """The `logprobs` object of a /v1/completions choice (legacy OpenAI format)."""
    tokens, values, tops, offsets = [], [], [], []
    for text, logprob, top in entries:
        tokens.append(text)
        values.append(logprob)
        offsets.append(offset)
        offset += len(text)
        tops.append(dict(top))
    return {"tokens": tokens, "token_logprobs": values,
            "top_logprobs": tops if top_n else None, "text_offset": offsets}


def _chat_logprobs(entries: list) -> dict[str, Any]:
    """The `logprobs` object of a /v1/chat/completions choice."""
    def item(text: str, logprob: float) -> dict[str, Any]:
        return {"token": text, "logprob": logprob, "bytes": list(text.encode("utf-8"))}

    return {"content": [{**item(text, logprob),
                         "top_logprobs": [item(t, v) for t, v in top]}
                        for text, logprob, top in entries]}


class _Failure:
    __slots__ = ("error",)

    def __init__(self, error: BaseException) -> None:
        self.error = error


def _run_choices(work: Any, count: int, together: bool) -> list:
    """``work(j)`` for every choice; on threads when `together`.

    Threads let the choices' decode steps share forward passes (2.14 batched
    decoding). A request with a `seed` runs its choices one after another
    instead: the native engine samples from the process RNG.
    """
    if count == 1 or not together:
        return [work(j) for j in range(count)]
    results: list = [None] * count
    errors: list[BaseException] = []

    def run(j: int) -> None:
        try:
            results[j] = work(j)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(j,), name=f"auralite-choice-{j}", daemon=True)
               for j in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def _interleave(make: Any, count: int, together: bool) -> Iterator[Any]:
    """The events of ``make(j)`` (a generator per choice), interleaved.

    With `together` every choice runs on its own thread and events come in
    the order they are produced; otherwise one choice after another. When
    the consumer stops early (a client disconnected), the choices stop at
    their next token.
    """
    if count == 1 or not together:
        for j in range(count):
            yield from make(j)
        return
    events: queue.Queue = queue.Queue()
    cancel = threading.Event()
    done = object()

    def pump(j: int) -> None:
        gen = make(j)
        try:
            for event in gen:
                if cancel.is_set():
                    break
                events.put(event)
        except BaseException as exc:  # noqa: BLE001 - handed to the consumer
            events.put(_Failure(exc))
        finally:
            gen.close()
            events.put(done)

    for j in range(count):
        threading.Thread(target=pump, args=(j,), name=f"auralite-choice-{j}",
                         daemon=True).start()
    remaining = count
    try:
        while remaining:
            event = events.get()
            if event is done:
                remaining -= 1
            elif isinstance(event, _Failure):
                raise event.error
            else:
                yield event
    finally:
        cancel.set()


def _close(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        close()


@app.post("/v1/completions", dependencies=[Depends(require_api_key)])
def completions(req: CompletionRequest, request: Request):
    check_rate_limit(request)
    reject_unsupported(req)
    engine = get_engine()
    backend = _backend(engine)
    prompts = req.prompt if isinstance(req.prompt, list) else [req.prompt]
    stops = req.stops()
    sampling = _sampling_kwargs(req)
    n = req.n or 1
    top_n = req.logprobs                 # None: no log-probabilities
    if top_n is not None:
        _require_logprobs_support(engine, "logprobs")
    together = n > 1 and req.seed is None and _native_engine(engine)

    def engine_kwargs(log: _TokenLog | None) -> dict[str, Any]:
        return {**sampling, "on_token": log} if log is not None else sampling

    if req.stream and len(prompts) == 1:
        stream_id = f"cmpl-{uuid.uuid4().hex}"     # one id for the whole stream
        prompt = sanitize_prompt(prompts[0])

        def frame(index: int, piece: str, finish_reason: str | None = None,
                  logprobs: dict[str, Any] | None = None) -> str:
            """Wrap one piece into an SSE data frame."""
            choice: dict[str, Any] = {"text": piece, "index": index,
                                      "finish_reason": finish_reason}
            if top_n is not None:
                choice["logprobs"] = logprobs
            chunk = {"id": stream_id, "object": "text_completion",
                     "created": int(time.time()), "model": req.model, "choices": [choice]}
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        def produce(j: int) -> Iterator[dict[str, Any]]:
            collector = StopCollector(stops)
            log = _TokenLog(engine, top_n) if top_n is not None else None
            text = ""
            offset = 0

            def logprobs() -> dict[str, Any] | None:
                nonlocal offset
                if log is None:
                    return None
                entries = log.take(len(text))
                out = _completion_logprobs(entries, top_n or 0, offset)
                offset += sum(len(e[0]) for e in entries)
                return out

            stream = backend.generate_streaming(prompt, length=req.max_tokens,
                                                temperature=req.temperature,
                                                **engine_kwargs(log))
            try:
                for tok in stream:
                    if _shutdown.is_set():
                        break  # server shutting down: stop generating cleanly
                    piece = collector.feed(tok)
                    if piece:
                        text += piece
                        yield {"index": j, "text": piece, "logprobs": logprobs()}
                    if collector.hit:
                        break
                tail = collector.flush()   # held-back characters (no stop hit)
                if tail:
                    text += tail
                    yield {"index": j, "text": tail, "logprobs": logprobs()}
            finally:
                _close(stream)
            yield {"index": j, "finish": "stop" if (collector.hit or stops) else "length",
                   "full": text}

        def gen():
            texts = [""] * n
            with _Busy():
                with seeded_rng(req.seed):
                    for event in _interleave(produce, n, together):
                        if "finish" in event:
                            # The last frame of a choice carries finish_reason,
                            # like OpenAI's streams.
                            texts[event["index"]] = event["full"]
                            yield frame(event["index"], "", event["finish"])
                        else:
                            _metric("tokens_generated_total")
                            yield frame(event["index"], event["text"],
                                        logprobs=event["logprobs"])
                if req.include_usage():
                    usage = _usage(engine, prompts[0], "".join(texts))
                    yield f"data: {_usage_chunk('text_completion', req.model, usage, stream_id)}\n\n"
                yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    choices = []
    prompt_tokens = 0
    completion_text_all = ""
    with _Busy():
        with seeded_rng(req.seed):
            for i, prompt in enumerate(prompts):
                clean = sanitize_prompt(prompt)

                def one(j: int, clean: str = clean, prompt: str = prompt):
                    log = _TokenLog(engine, top_n) if top_n is not None else None
                    text = backend.generate(clean, length=req.max_tokens,
                                            temperature=req.temperature, **engine_kwargs(log))
                    out = text[len(prompt):] if text.startswith(prompt) else text
                    return cut_at_stop(out, stops), log

                for j, (out, log) in enumerate(_run_choices(one, n, together)):
                    choice: dict[str, Any] = {"text": out, "index": i * n + j,
                                              "finish_reason": "stop" if stops else "length"}
                    if log is not None:
                        choice["logprobs"] = _completion_logprobs(log.take(len(out)), top_n or 0)
                    choices.append(choice)
                    completion_text_all += out
                try:
                    prompt_tokens += len(engine.encode(prompt))
                except Exception:
                    pass
    usage = _usage(engine, None, completion_text_all)
    usage["prompt_tokens"] = prompt_tokens
    usage["total_tokens"] = prompt_tokens + usage["completion_tokens"]
    _metric("tokens_generated_total", usage["completion_tokens"])
    return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion",
            "created": int(time.time()), "model": req.model,
            "choices": choices, "usage": usage}


# ---------------------------------------------------------------------------
# JSON mode, JSON schemas and tool calls (2.17)
# ---------------------------------------------------------------------------
class _Structured:
    """What a request asks for beyond plain text: JSON, or a tool call."""

    def __init__(self, grammar: Any, tools: list[dict], mode: str, name: str | None,
                 legacy: bool) -> None:
        self.grammar = grammar
        self.tools = tools
        self.mode = mode            # "none" (JSON only), "auto" or "required"
        self.name = name
        self.legacy = legacy        # `functions` / `function_call` (deprecated API)

    @property
    def calls(self) -> bool:
        return bool(self.tools) and self.mode != "none"


def _bad_request(param: str, message: str, code: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"error": {
        "message": message, "type": "invalid_request_error", "param": param, "code": code}})


def _structured_request(req: BaseModel, engine: Any, max_tokens: int) -> _Structured | None:
    """The grammar a request asks for (None: plain text), checked before generating.

    OpenAI: `response_format`, `tools` / `tool_choice` (legacy `functions` /
    `function_call`); Ollama: `format` ("json" or a schema) and `tools`.
    """
    get = lambda name: getattr(req, name, None)  # noqa: E731 - tiny local accessor
    legacy = bool(get("functions")) and not get("tools")
    param = "functions" if legacy else "tools"
    try:
        tools = _structured.normalize_tools(get("tools"), get("functions"))
        mode, name = _structured.resolve_tool_choice(
            get("function_call") if legacy else get("tool_choice"), tools)
    except _structured.SchemaError as err:
        raise _bad_request(param, str(err), "invalid_value") from err
    grammar = None
    if tools and mode != "none":
        try:
            grammar = _structured.tool_grammar(tools, mode, name)
        except _structured.SchemaError as err:
            raise _bad_request(param, str(err), "invalid_json_schema") from err
    else:
        tools, mode = [], "none"
        fmt = get("format")
        param = "format" if fmt not in (None, "") else "response_format"
        spec: Any = ("json" if fmt == "json" else fmt) if param == "format" \
            else get("response_format")
        try:
            grammar = _structured.grammar_for_response_format(spec)
        except _structured.SchemaError as err:
            raise _bad_request(param, str(err), "invalid_json_schema") from err
    if grammar is None:
        return None
    is_gguf = getattr(engine, "is_gguf_model", None)
    check = getattr(engine, "structured_check", None)
    if not callable(check) or not (_native_engine(engine) or (callable(is_gguf) and is_gguf())):
        raise _bad_request(param, f"Unsupported parameter '{param}': JSON mode and tools need "
                                  "a native AuraLite model or a GGUF model.",
                           "unsupported_parameter")
    try:
        check(grammar, max_tokens)
    except ValueError as err:
        raise _bad_request(param, str(err), "unsupported_parameter") from err
    return _Structured(grammar, tools, mode, name, legacy)


def _request_messages(req: Any, structured: _Structured | None) -> list[dict]:
    """Plain {"role", "content"} turns; with tools, the system message lists them."""
    raw = [m.model_dump() for m in req.messages]
    try:
        if structured is not None and structured.calls:
            return _structured.plain_messages(raw, structured.tools, structured.mode,
                                              structured.name)
        return _structured.plain_messages(raw)
    except _structured.SchemaError as err:
        raise _bad_request("messages", str(err), "invalid_value") from err


def _tool_message(call: dict, legacy: bool) -> dict[str, Any]:
    """The assistant message of one call (OpenAI's tool_calls or legacy function_call)."""
    if legacy:
        return {"role": "assistant", "content": None,
                "function_call": {"name": call["name"],
                                  "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}
    return {"role": "assistant", "content": None,
            "tool_calls": _structured.openai_tool_calls(call)}


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
def chat_completions(req: ChatCompletionRequest, request: Request):
    check_rate_limit(request)
    reject_unsupported(req)
    engine = get_engine()
    backend = _backend(engine)
    structured = _structured_request(req, engine, req.max_tokens)
    messages = _request_messages(req, structured)
    stops = req.stops()
    sampling = _sampling_kwargs(req)
    # The native chat path understands stop sequences itself (v2.6.5), so the
    # streamed text is cut inside the engine instead of by a post-filter.
    chat_kwargs = {**sampling, "max_new_tokens": req.max_tokens,
                   "temperature": req.temperature, "stop_tokens": stops or None}
    if structured is not None:
        chat_kwargs["grammar"] = structured.grammar
    n = req.n or 1
    want_logprobs = bool(req.logprobs)
    top_n = int(req.top_logprobs or 0)
    if want_logprobs:
        _require_logprobs_support(engine, "logprobs")
    together = n > 1 and req.seed is None and _native_engine(engine)

    def with_log(kwargs: dict[str, Any], log: _TokenLog | None) -> dict[str, Any]:
        return {**kwargs, "on_token": log} if log is not None else kwargs

    # Usage accounting: rebuild the exact prompt the engine will use, so
    # prompt_tokens matches what the model actually saw (streaming included).
    prompt_for_usage = _chat_prompt_text(engine, messages)
    finish_reason = "stop" if stops else "length"
    call_reason = "function_call" if structured is not None and structured.legacy \
        else "tool_calls"

    def reason_for(text: str, stats: dict) -> str:
        """Why a choice ended. 2.17: the engine says it (`stats`: "stop" when the
        model ended, "length" at max_tokens); JSON mode ends with the JSON, and
        JSON that does not parse was cut at max_tokens (GGUF models, whose
        llama.cpp grammar cannot plan the ending)."""
        if structured is not None and not structured.calls:
            try:
                json.loads(text)
            except ValueError:
                return "length"
            return "stop"
        return stats.get("finish_reason") or finish_reason

    def as_call(text: str) -> dict | None:
        if structured is None or not structured.calls:
            return None
        return _structured.parse_tool_call(text, structured.tools)

    if req.stream:
        stream_id = f"chatcmpl-{uuid.uuid4().hex}"   # one id for the whole stream

        def frame(index: int, delta: dict[str, Any], reason: str | None = None,
                  logprobs: dict[str, Any] | None = None) -> str:
            choice: dict[str, Any] = {"delta": delta, "index": index, "finish_reason": reason}
            if want_logprobs and reason is None:
                choice["logprobs"] = logprobs
            chunk = {"id": stream_id,
                     "object": "chat.completion.chunk",
                     "created": int(time.time()), "model": req.model,
                     "choices": [choice]}
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        def call_deltas(j: int, text: str, stats: dict) -> Iterator[dict[str, Any]]:
            """A call as OpenAI streams it: id and name first, then the arguments."""
            call = as_call(text)
            if call is None:                    # the model answered after all
                yield {"index": j, "logprobs": None,
                       "delta": {"role": "assistant", "content": text}}
                yield {"index": j, "finish": reason_for(text, stats), "full": text}
                return
            message = _tool_message(call, structured is not None and structured.legacy)
            if "function_call" in message:
                fn = message["function_call"]
                yield {"index": j, "logprobs": None, "delta": {
                    "role": "assistant", "content": None,
                    "function_call": {"name": fn["name"], "arguments": ""}}}
                yield {"index": j, "logprobs": None,
                       "delta": {"function_call": {"arguments": fn["arguments"]}}}
            else:
                tc = message["tool_calls"][0]
                yield {"index": j, "logprobs": None, "delta": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"index": 0, "id": tc["id"], "type": "function",
                                    "function": {"name": tc["function"]["name"],
                                                 "arguments": ""}}]}}
                yield {"index": j, "logprobs": None, "delta": {"tool_calls": [{
                    "index": 0, "function": {"arguments": tc["function"]["arguments"]}}]}}
            yield {"index": j, "finish": call_reason, "full": text}

        def produce(j: int) -> Iterator[dict[str, Any]]:
            log = _TokenLog(engine, top_n) if want_logprobs else None
            text = ""
            first = True
            # with tools, a reply that starts with "{" is a call: held back whole
            decided = None if structured is not None and structured.calls else "text"
            if structured is not None and structured.mode == "required":
                decided = "call"
            stats: dict = {}
            stream = backend.generate_chat_streaming(
                messages, **with_log({**chat_kwargs, "stats": stats}, log))
            try:
                for tok in stream:
                    if _shutdown.is_set():
                        break  # server shutting down: stop generating cleanly
                    text += tok
                    if decided is None:
                        head = text.lstrip()
                        if not head:
                            continue
                        decided = "call" if head.startswith("{") else "text"
                        tok = text
                    if decided == "call":
                        continue
                    entries = None
                    if log is not None:
                        entries = _chat_logprobs(log.take(log.leading_whitespace() + len(text)))
                    # The first delta names the role, as OpenAI's streams do.
                    yield {"index": j, "logprobs": entries,
                           "delta": {"role": "assistant", "content": tok} if first
                           else {"content": tok}}
                    first = False
            finally:
                _close(stream)
            if decided == "call":
                yield from call_deltas(j, text, stats)
                return
            if first:   # nothing generated: still announce the role
                yield {"index": j, "delta": {"role": "assistant", "content": ""},
                       "logprobs": {"content": []} if log is not None else None}
            yield {"index": j, "finish": reason_for(text, stats), "full": text}

        def gen():
            texts = [""] * n
            with _Busy():
                with seeded_rng(req.seed):
                    for event in _interleave(produce, n, together):
                        if "finish" in event:
                            texts[event["index"]] = event["full"]
                            yield frame(event["index"], {}, event["finish"])
                        else:
                            _metric("tokens_generated_total")
                            yield frame(event["index"], event["delta"],
                                        logprobs=event["logprobs"])
                if req.include_usage():
                    usage = _usage(engine, prompt_for_usage, "".join(texts))
                    yield (f"data: {_usage_chunk('chat.completion.chunk', req.model, usage, stream_id)}"
                           "\n\n")
                yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    def one(j: int):
        log = _TokenLog(engine, top_n) if want_logprobs else None
        stats: dict = {}
        if structured is not None:      # no plain-text fallback: the grammar must hold
            try:
                content = backend.generate_chat(
                    messages, **with_log({**chat_kwargs, "stats": stats}, log))
                return content, log, stats
            except ValueError as err:   # e.g. llama.cpp: the prompt exceeds the context
                raise _bad_request("tools" if structured.calls else "response_format",
                                   str(err), "invalid_value") from err
        try:
            content = backend.generate_chat(messages,
                                            **with_log({**chat_kwargs, "stats": stats}, log))
        except Exception:
            log = _TokenLog(engine, top_n) if want_logprobs else None
            stats = {}
            full = backend.generate(prompt_for_usage, length=req.max_tokens,
                                    temperature=req.temperature, **with_log(sampling, log))
            content = full[len(prompt_for_usage):] if full.startswith(prompt_for_usage) else full
        return cut_at_stop(content, stops), log, stats

    with _Busy():
        with seeded_rng(req.seed):
            answers = _run_choices(one, n, together)
    choices = []
    for j, (content, log, stats) in enumerate(answers):
        call = as_call(content)
        if call is not None and structured is not None:
            choice: dict[str, Any] = {"index": j, "finish_reason": call_reason,
                                      "message": _tool_message(call, structured.legacy)}
        else:
            choice = {"index": j, "message": {"role": "assistant", "content": content},
                      "finish_reason": reason_for(content, stats)}
        if log is not None:
            choice["logprobs"] = _chat_logprobs(log.take(log.leading_whitespace() + len(content)))
        choices.append(choice)
    chat_usage = _usage(engine, prompt_for_usage, "".join(c for c, _, _ in answers))
    _metric("tokens_generated_total", chat_usage["completion_tokens"])
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": req.model,
            "choices": choices, "usage": chat_usage}


# ---------------------------------------------------------------------------
# Ollama-compatible surface (/api/*) — lets Ollama clients (Open WebUI,
# LangChain ChatOllama, the `ollama` CLI) talk to AuraLite unchanged.
# ---------------------------------------------------------------------------
@app.get("/api/version", dependencies=[Depends(require_api_key)])
def ollama_version() -> dict[str, str]:
    return {"version": _AURALITE_VERSION}


@app.get("/api/tags", dependencies=[Depends(require_api_key)])
def ollama_list_models() -> dict[str, Any]:
    engine = get_engine()
    size = 0
    try:
        size = sum(p.numel() * p.element_size() for p in engine.model.parameters())
    except Exception:
        pass
    return ollama_tags(MODEL_ID, size=size)


def _ollama_num_predict(value: Any) -> int:
    """Ollama `num_predict` as a token budget (2.11).

    -1 ("no limit", Ollama's default) and -2 ("fill the context") mean the
    server cap; larger values are clamped to it, as in the OpenAI paths.
    2.10 turned -1/-2 into an empty answer, passed huge values through and
    answered non-numbers with HTTP 500.
    """
    cap = max_tokens_cap()
    integral = isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if isinstance(value, bool) or not integral:
        # Ollama's own error shape: {"error": "<message>"}
        raise HTTPException(status_code=400, detail=ollama_error(
            f"options.num_predict must be an integer (-1 = up to the server cap of "
            f"{cap} tokens), got {value!r}"))
    n = int(value)
    if n in (-1, -2):
        return cap
    if n < 0:
        raise HTTPException(status_code=400, detail=ollama_error(
            f"options.num_predict must be -1, -2 or >= 0, got {n}"))
    return min(n, cap)


def _ollama_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Map Ollama sampling options onto engine kwargs (unknown keys ignored)."""
    options = options or {}
    out: dict[str, Any] = {}
    if options.get("num_predict") is not None:     # null = unset, as in Ollama
        out["max_tokens"] = _ollama_num_predict(options["num_predict"])
    for src, dst in (("temperature", "temperature"), ("top_k", "top_k"),
                     ("top_p", "top_p"), ("repeat_penalty", "repetition_penalty"),
                     ("min_p", "min_p"), ("presence_penalty", "presence_penalty"),
                     ("frequency_penalty", "frequency_penalty")):
        if src in options:
            try:
                out[dst] = float(options[src]) if dst != "top_k" else int(options[src])
            except (TypeError, ValueError):
                continue
    if "stop" in options and options["stop"]:
        stop = options["stop"]
        out["stop"] = [stop] if isinstance(stop, str) else list(stop)
    if "seed" in options:
        try:
            out["seed"] = int(options["seed"])
        except (TypeError, ValueError):
            pass
    return out


@app.post("/api/generate", dependencies=[Depends(require_api_key)])
def ollama_generate(req: OllamaGenerateRequest, request: Request):
    check_rate_limit(request)
    reject_unsupported(req)
    engine = get_engine()
    backend = _backend(engine)
    opts = _ollama_options(req.options)
    max_tokens = int(opts.pop("max_tokens", 128))
    temperature = float(opts.pop("temperature", 0.8))
    sampling = {k: v for k, v in opts.items() if k in ("top_k", "top_p",
                                                       "repetition_penalty", "min_p",
                                                       "presence_penalty", "frequency_penalty")
                and (v or k not in ("presence_penalty", "frequency_penalty"))}
    structured = _structured_request(req, engine, max_tokens)     # 2.17: `format`
    if structured is not None:
        sampling["grammar"] = structured.grammar
    stops = opts.get("stop") or []
    seed = opts.get("seed")
    prompt = sanitize_prompt(req.prompt)

    def ndjson(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False) + "\n"

    if req.stream:
        def gen():
            collector = StopCollector(stops)
            completion_text = ""

            def frame(piece: str) -> str:
                return ndjson(ollama_generate_response(req.model, req.prompt, piece,
                                                       done=False))

            with _Busy():
                with seeded_rng(seed):
                    for tok in backend.generate_streaming(
                            prompt, length=max_tokens, temperature=temperature, **sampling):
                        if _shutdown.is_set():
                            break
                        piece = collector.feed(tok)
                        if piece:
                            completion_text += piece
                            yield frame(piece)
                        if collector.hit:
                            break
                    tail = collector.flush()
                    if tail:
                        completion_text += tail
                        yield frame(tail)
                _metric("tokens_generated_total")
                yield ndjson(ollama_generate_response(req.model, req.prompt, "",
                                                      prompt_eval_count=_safe_len(engine, prompt),
                                                      eval_count=_safe_len(engine, completion_text)))
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    with _Busy():
        with seeded_rng(seed):
            text = backend.generate(prompt, length=max_tokens, temperature=temperature, **sampling)
    out = text[len(prompt):] if text.startswith(prompt) else text
    out = cut_at_stop(out, stops)
    _metric("tokens_generated_total", _safe_len(engine, out))
    return ollama_generate_response(req.model, req.prompt, out,
                                    prompt_eval_count=_safe_len(engine, prompt),
                                    eval_count=_safe_len(engine, out))


@app.post("/api/chat", dependencies=[Depends(require_api_key)])
def ollama_chat(req: OllamaChatRequest, request: Request):
    check_rate_limit(request)
    reject_unsupported(req)
    engine = get_engine()
    backend = _backend(engine)
    opts = _ollama_options(req.options)
    max_tokens = int(opts.pop("max_tokens", 128))
    temperature = float(opts.pop("temperature", 0.7))
    structured = _structured_request(req, engine, max_tokens)     # 2.17: format, tools
    messages = _request_messages(req, structured)
    prompt_text = _chat_prompt_text(engine, messages)
    sampling = {k: v for k, v in opts.items() if k in ("top_k", "top_p",
                                                       "repetition_penalty", "min_p",
                                                       "presence_penalty", "frequency_penalty")
                and (v or k not in ("presence_penalty", "frequency_penalty"))}
    chat_kwargs = {**sampling, "max_new_tokens": max_tokens,
                   "temperature": temperature, "stop_tokens": opts.get("stop") or None}
    if structured is not None:
        chat_kwargs["grammar"] = structured.grammar

    def ollama_calls(text: str) -> list[dict[str, Any]] | None:
        if structured is None or not structured.calls:
            return None
        call = _structured.parse_tool_call(text, structured.tools)
        return None if call is None else [{"function": call}]

    def ndjson(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False) + "\n"

    if req.stream:
        def gen():
            completion_text = ""
            held = structured is not None and structured.calls
            with _Busy():
                with seeded_rng(opts.get("seed")):
                    for tok in backend.generate_chat_streaming(messages, **chat_kwargs):
                        if _shutdown.is_set():
                            break
                        completion_text += tok
                        if held and structured is not None and structured.mode == "auto":
                            head = completion_text.lstrip()
                            if head and not head.startswith("{"):
                                held = False            # an ordinary answer: stream it
                                tok = completion_text
                        if not held:
                            yield ndjson(ollama_chat_response(req.model, tok, done=False))
                if held:
                    calls = ollama_calls(completion_text)
                    yield ndjson(ollama_chat_response(
                        req.model, "" if calls else completion_text, done=False,
                        tool_calls=calls))
                _metric("tokens_generated_total", _safe_len(engine, completion_text))
                yield ndjson(ollama_chat_response(
                    req.model, "", prompt_eval_count=_safe_len(engine, prompt_text),
                    eval_count=_safe_len(engine, completion_text)))
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    with _Busy():
        with seeded_rng(opts.get("seed")):
            if structured is not None:          # no plain-text fallback: the grammar must hold
                content = backend.generate_chat(messages, **chat_kwargs)
            else:
                try:
                    content = backend.generate_chat(messages, **chat_kwargs)
                except Exception:
                    # Same fallback as /v1/chat/completions: engines without a chat
                    # path answer the rendered prompt. Until v2.6.6 every error was
                    # swallowed here and the client got HTTP 200 with "" as answer.
                    full = backend.generate(prompt_text, length=max_tokens,
                                            temperature=temperature, **sampling)
                    content = full[len(prompt_text):] if full.startswith(prompt_text) else full
    _metric("tokens_generated_total", _safe_len(engine, content))
    calls = ollama_calls(content)
    return ollama_chat_response(req.model, "" if calls else content,
                                prompt_eval_count=_safe_len(engine, prompt_text),
                                eval_count=_safe_len(engine, content), tool_calls=calls)


def _safe_len(engine, text: str) -> int:
    """Token count that never raises (untrained engines have no tokenizer)."""
    try:
        return len(engine.encode(text)) if text else 0
    except Exception:
        return 0


@app.post("/v1/embeddings", dependencies=[Depends(require_api_key)])
def embeddings(req: EmbeddingRequest, request: Request):
    """OpenAI-shaped embeddings backed by the same deterministic hashed
    bag-of-words vectors the RAG stack uses (zero extra dependencies, fully
    reproducible across processes)."""
    check_rate_limit(request)
    if hash_embedding is None:
        raise HTTPException(status_code=501, detail="embeddings backend unavailable")
    inputs = req.input if isinstance(req.input, list) else [req.input]
    data = []
    total_tokens = 0
    engine = None
    try:
        engine = get_engine()
    except Exception:
        pass
    for i, text in enumerate(inputs):
        vec = hash_embedding(text)
        data.append({"object": "embedding", "embedding": vec, "index": i})
        if engine is not None:
            try:  # tokenizer may be absent (untrained/mock engine) — count is best-effort
                total_tokens += len(engine.encode(text))
            except Exception:
                pass
    return {"object": "list", "data": data, "model": req.model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens}}


_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error",
                403: "permission_error", 404: "not_found_error", 413: "invalid_request_error",
                429: "rate_limit_error", 501: "not_implemented_error", 503: "server_busy"}


@app.exception_handler(StarletteHTTPException)   # FastAPI's HTTPException + 404/405
def http_errors(_: Request, exc: StarletteHTTPException):
    """OpenAI-shaped error bodies: `{"error": {...}}` at the top level.

    FastAPI's default wraps the detail as `{"detail": ...}`, which OpenAI client
    libraries do not read; the 401/429/503 bodies were shaped that way until
    v2.6.6.
    """
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        body = detail
    else:
        body = {"error": {"message": str(detail),
                          "type": _ERROR_TYPES.get(exc.status_code, "server_error"
                                                   if exc.status_code >= 500
                                                   else "invalid_request_error")}}
    return JSONResponse(status_code=exc.status_code, content=body,
                        headers=getattr(exc, "headers", None))


@app.exception_handler(Exception)
def all_errors(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": exc.__class__.__name__}})
