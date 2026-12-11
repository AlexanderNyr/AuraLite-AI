# AuraLite quickstart

Five minutes from a corpus file to a served model. Everything below runs on CPU;
a CUDA GPU is used automatically when present.

**The quickest way in (2.19): AuraLite Studio**, the desktop app —

```bash
pip install "auralite-ai[studio]"
auralite-studio
```

— looks at your computer, recommends a model and settings that fit it and walks
you through fine-tuning or training ([docs/studio.md](studio.md)). On Windows it
also comes without Python (2.21): unzip `AuraLite-Studio-<version>-windows-x64.zip`
from the [latest release](https://github.com/AlexanderNyr/AuraLite-AI/releases/latest)
and start `AuraLite Studio.exe` ([docs/windows-app.md](windows-app.md)). The rest of
this page is the same with the command line and Python.

## 1. Install

From PyPI (2.18.0 on): `pip install auralite-ai`, with the extras below as
`pip install "auralite-ai[serve]"`. In a clone:

```bash
pip install -e .                 # core: torch + numpy            (training, generation, GUI)
pip install -e '.[serve]'        # + FastAPI/uvicorn              (OpenAI-compatible server)
pip install -e '.[studio]'       # + PySide6 (Qt 6)               (AuraLite Studio, 2.19)
pip install -e '.[hf]'           # + transformers, peft           (Hugging Face models, LoRA)
pip install -e '.[qlora]'        # + bitsandbytes                 (4-/8-bit QLoRA; not macOS)
pip install -e '.[data]'         # + datasets, pyarrow, zstandard (big data, 2.18: see below)
pip install -e '.[test]'         # + pytest, hypothesis, httpx    (running the test suite)
# .gguf models: prebuilt llama.cpp wheel — never a 10-minute source build
pip install -e '.[gguf]' --only-binary llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Native AuraLite training needs **torch + numpy only**. `llama-cpp-python` is
required only for `.gguf` inference (CUDA wheels: replace `cpu` with `cu125`),
`transformers`/`peft` only for Hugging Face models, `bitsandbytes` only for 4-/8-bit
loading, `Pillow` only for the image generator.

## 2. Train a small model

```bash
# a corpus is any UTF-8 text file; 100 KB is enough to see learning
auralite train --text corpus.txt --params params.json
```

`params.json` is optional — `auralite train --help` lists every flag, and the
engine, the GUI and the CLI share one measured default recipe (2.12: AdamW
1e-3 with QK-norm, WSD, BPE 512, batch 32, early stopping after 3 epochs
without a better validation loss; [training.md](training.md) § 8). A
parametrisation for a megabyte of text on a CPU laptop:

```json
{
  "d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 512,
  "seq_length": 128, "epochs": 20, "bpe_vocab_size": 2048
}
```

Since 2.27 `--params` also takes the JSON itself, `--params '{"epochs": 20}'`, and a file
that is missing or not JSON is said in one line.

Notes that save time later:

- **`tokenizer: "bpe"` pays off.** Character-level models need far more steps for
  the same text quality; old char-level checkpoints still load.
- **Big corpus (≥ 1 GB)?** Add `--mmap` so the tokens live in a `uint32`
  memory-map instead of a Python list / int64 tensor — that is what makes 1 GB
  corpora trainable on 8–16 GB of RAM (the RAM path costs ~16 MiB per 1 MiB of
  text on the way in). With bare `--mmap` the tokens go to a uniquely named file
  in the system temp directory that is deleted when training ends (also on
  Ctrl+C or an error). `--corpus-cache PATH` implies `--mmap` and puts the file
  at `PATH` instead — useful when the temp directory is a small tmpfs — and that
  file is kept. It is rewritten on every run: AuraLite does not reuse a
  tokenised corpus between runs yet. Engine equivalents:
  `corpus_cache="mmap"`, `corpus_cache_path="…"`, or
  `AURALITE_CORPUS_CACHE=mmap`.
- Training ends well when you stop it (2.12): the first Ctrl+C decays the
  learning rate for a fifth of the steps taken so far and saves the model, a
  second Ctrl+C stops at once (and still saves). `--time-budget 10m` sizes the
  run to a time limit instead. Autosave every N epochs is available, and the
  engine logs through the `auralite` logger — the CLI shows INFO lines on
  stdout, `--quiet` silences them, `AURALITE_LOG_LEVEL=WARNING` keeps them out
  of scripts.

### Folders of documents and a chat model (2.15)

```bash
auralite train --text books/ "notes/*.md" --model model.pt       # files, folders, globs
auralite train --text chats.jsonl --resume model.pt --model chat.pt
auralite chat --model chat.pt
auralite chat-eval --model chat.pt --data held_out.jsonl          # 2.16: how well it answers
```

Each file is a document; documents are joined with a blank line and whole
documents are held out for validation (one file trains exactly as before).
A `.jsonl` file of dialogs — one `{"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}` per line, or ShareGPT,
Alpaca, prompt/completion records — fine-tunes the model into a chat model:
it learns the replies (and the prompt with a small weight, 2.16), in the chat
template `auralite chat` and the server prompt with (ChatML; `--template
gemma|phi`), and to end them with the template's end marker, so it stops by
itself. `--lora 8` fine-tunes with adapters (`--save-adapter adapter.pt`
writes them to a file of their own). In the GUI: *📁 Select Folder*, or select
the `.jsonl` file and check *Continue training current model*. Details:
[training.md](training.md) § 14–16.

### Dialogs from a teacher, DPO and SimPO (2.16)

```bash
auralite distill --teacher teacher.gguf --prompts questions.txt --out chats.jsonl \
    --max-tokens 64                                          # Ctrl+C, then again: it resumes
auralite train --data chats.jsonl --resume model.pt --model chat.pt
auralite distill --teacher chat.pt --prompts questions.jsonl --out right.jsonl \
    --judge exact --pairs pairs.jsonl                        # its own wrong answers
auralite train --data pairs.jsonl --resume chat.pt --method dpo --model dpo.pt
auralite chat-eval --model dpo.pt --data held_out.jsonl
```

A teacher (a GGUF file through llama-cpp-python, a llama.cpp server, a Hugging
Face model or an AuraLite checkpoint) answers a file of questions; its replies
become dialogs. The metadata next to the file records the progress (the same
command continues an interrupted run) and the teacher's license. A judge keeps
the right replies and makes preference pairs, which train a chat model with
DPO (`--method dpo`, the default for pairs) or SimPO (`--method simpo`). In
the GUI: Training tab, *Generate dialogs from a model* and the *Preference
pairs* row. Details: [training.md](training.md) § 17–18.

### Your own tokenizer (2.14.1)

```bash
auralite tokenizer train --text corpus.txt --vocab-size 4096 --out tok.json
auralite train --text corpus.txt --tokenizer tok.json --model model.pt
auralite train --text corpus.txt --tokenizer tokenizer.json --model model.pt  # Hugging Face BPE
```

Training only the tokenizer once and reusing it saves that step in every run;
with the same text and `val_split` the run is the one `auralite train` would
do without the file. `--tokenizer` also takes a Hugging Face `tokenizer.json`
(BPE: GPT-2, Llama, Mistral, Qwen style), GPT-2 `vocab.json` + `merges.txt` or
a checkpoint. In the GUI: *Train tokenizer only*, *Load tokenizer…* and the
choice *Own file* in the training tab. The progress lines (and the GUI's
progress bar) show every stage: tokenizer, tokenizing, epoch, validation.
Details: [training.md](training.md) § 13.

### Train on several computers (2.14)

```bash
auralite cluster-worker 192.168.1.10                     # on each helper computer
auralite train --text corpus.txt --cluster-workers 2      # on 192.168.1.10
```

The helpers get the text and the settings from the main computer, and every
optimizer step is split between all of them; the result is the model one
computer would train (Windows and Linux can be mixed; same AuraLite and torch
versions; allow Python through the firewall on private networks). The GUI
has the same in the training tab's *Cluster* row. Details:
[training.md](training.md) § 12.

### Big data and big models (2.18)

```bash
auralite data prepare corpus/ --out data/corpus --vocab-size 8192     # once: token shards on disk
auralite data prepare hf:HuggingFaceFW/fineweb-edu:sample-10BT --out data/fineweb \
    --tokenizer hf:HuggingFaceTB/SmolLM2-135M --max-tokens 2000000000   # a Hub dataset, streamed
auralite plan --preset 125m --memory 8GB                               # what fits
auralite train --data data/corpus --preset 125m --memory-plan auto --max-tokens 500000000 \
    --autosave run.pt --eval-every 500 --model big.pt
auralite train --data data/corpus --resume run.pt --continue-run --model big.pt   # after a stop
```

Data of any size trains from disk (text over 256 MB is prepared by `train`
itself); the memory plan splits a batch that would not fit, and a stopped or
crashed run continues exactly. Details and measurements:
[training.md](training.md) § 20.

### Your own image generator (model types: 2.14.2)

```bash
auralite image-train --images photos/ --preset small --model gen.pt             # diffusion
auralite image-train --images photos/ --type flow --preset small --model flow.pt
auralite image-train --images photos/ --type gan --preset tiny --model gan.pt
auralite image-generate --model gan.pt -n 16 --out grid.png        # GAN: --truncation 1.5
auralite image-eval --model flow.pt --images photos/               # quality: SWD, lower is better
```

No pretrained weights: the model learns from your folder (sub-folders are
classes with `--classes`). Flow matching trains the same U-Net as diffusion
with the objective of Stable Diffusion 3 and gave the better images at the
same budget in our tests; a GAN samples an image with one network call. The
GUI's *Image* tab has the same three types. Details and measurements:
[image.md](image.md) § 10–14.

### Your own TTS voice

```bash
auralite audio-train --audio clips/ --preset tiny --model voice.pt
auralite audio-generate --model voice.pt --text "Hello world." --out hello.wav
auralite audio-eval --model voice.pt --audio clips/           # mel L1 and length error
auralite audio-eval --model voice.pt --audio clips/ --audio-quality   # + LSD and SNR
auralite audio-generate --model voice.pt --text-file notes.txt --out notes.wav
auralite audio-info --model voice.pt                          # shape, rate, history
```

A folder of WAV files with a `metadata.csv` (`name|text`) or a `.txt` next to each clip.
*Tiny* (16 kHz, 2 layers) trains on CPU in a few minutes. A voice for a language with
accents wants `--phone-style lower_strip_accent` (so `café` and `cafe` are one word), and
`--cache` makes the second run on the same folder skip the decoding. The GUI's *Audio* tab
has the same controls. Details: [audio.md](audio.md).

## 3. Generate

```bash
auralite generate --model model.pt --prompt "Once upon a time" --length 200
auralite chat --model model.pt --compile          # --compile speeds up prompt processing
```

The CLI exposes `--temperature`, `--top-k`, `--top-p` and `--length`; the engine
and server APIs also take `min_p`, `repetition_penalty` and `seed`
(`engine.generate(..., min_p=0.05, repetition_penalty=1.1, seed=7)`). Thinking
Mode (`thinking=True`) and web-context prompting are available from the GUI and
the engine API. Chat: `auralite chat --model model.pt --system "…" --template chatml`.

## 4. Serve it (OpenAI-compatible)

```bash
AURALITE_MODEL=model.pt AURALITE_API_KEY=sk-local \
  uvicorn auralite.server.openai_server:app --host 0.0.0.0 --port 8000
# the same, through the CLI:  auralite serve --model model.pt --host 0.0.0.0
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer sk-local' -H 'Content-Type: application/json' \
  -d '{"model":"auralite","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

Supported: `/v1/chat/completions`, `/v1/completions` (SSE streaming included),
`stop`, `seed`, `top_k`, `repetition_penalty`, `stream_options.include_usage`,
`n` (up to 16 choices) and `logprobs` / `top_logprobs` (up to 20, native models;
2.14), `response_format` and `tools` / `tool_choice` (2.17, below),
`/v1/models`, `/health`, `/metrics` (Prometheus). Rate limiting returns
`429` with `Retry-After`; when all generation slots are busy requests **queue**
for `AURALITE_QUEUE_TIMEOUT` seconds (default 10) before answering `503` — a
burst of clients gets answers, not a `503` storm. Concurrent requests (and the
`n` choices of one request) decode together, one forward pass per token for
all of them (2.14, [engine.md](engine.md) § 11). Relevant env vars:
`AURALITE_MAX_CONCURRENT` (default 4), `AURALITE_MAX_BATCH` (default 4),
`AURALITE_CORS_ORIGINS`, `AURALITE_MAX_BODY_MB` (default 16).

```bash
# three choices with the log-probabilities of the two likeliest tokens at each step
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer sk-local' -H 'Content-Type: application/json' \
  -d '{"model":"auralite","messages":[{"role":"user","content":"hi"}],
       "n":3,"logprobs":true,"top_logprobs":2,"max_tokens":20}'
```

Log-probabilities are those of the model's own distribution (the raw
logits), whatever the temperature or top-k/top-p, as vLLM reports them by
default. A request with a `seed` decodes its choices one after another, so the
result is reproducible.

### JSON mode, structured outputs and tools (2.17)

```bash
# any JSON object
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer sk-local' -H 'Content-Type: application/json' \
  -d '{"model":"auralite","messages":[{"role":"user","content":"Anna, 34, Riga"}],
       "response_format":{"type":"json_object"}}'
# JSON that follows a schema
  ... "response_format":{"type":"json_schema","json_schema":{"name":"person","schema":
       {"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},
        "required":["name","age"]}}}
# a function call
  ... "tools":[{"type":"function","function":{"name":"get_weather","parameters":
       {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
      "tool_choice":"auto"
```

The answer of a native model is decoded under a JSON grammar: it always parses
and follows the schema (a GGUF model gets a llama.cpp grammar). A call comes
back as `message.tool_calls` with `finish_reason: "tool_calls"`, streamed in
OpenAI's chunks too; send the result back as a `{"role": "tool",
"tool_call_id": ..., "content": ...}` message. The official client works as
is — `client.chat.completions.parse(..., response_format=MyPydanticModel)`
and `pydantic_function_tool` included: [examples/openai_structured.py](../examples/openai_structured.py).
Ollama clients: `"format": "json"` (or a schema) and `tools` on `/api/chat`.
From Python: `engine.generate_json(messages, schema)`,
`engine.chat_with_tools(messages, tools)`; in the terminal:
`auralite chat --model chat.pt --json-schema person.json`. Details and
measurements: [engine.md](engine.md) § 12.

A GGUF model can be served without loading it twice: run `llama-server` yourself
and point AuraLite at it (`AURALITE_LLAMA_SERVER_URL=http://127.0.0.1:8080`, or
`AURALITE_LLAMA_SERVER_API_KEY` when it is protected). See
[quantization.md](quantization.md#gguf).

## 5. GUI

```bash
auralite-studio       # AuraLite Studio (Qt 6, 2.19): pip install "auralite-ai[studio]"
auralite-gui          # the classic GUI (tkinter); from a source checkout: python gui_app.py
auralite doctor       # the Studio's recommendation in a terminal (--data FILE sizes it)
auralite doctor --studio   # does the Studio's window start here? (what it found, and why not)
auralite runs              # every run of the Studio and of auralite train (2.20)
auralite runs continue last   # a stopped or interrupted run, exactly where it stood
```

AuraLite Studio has separate tabs for training a new model and fine-tuning a
ready one, a setup wizard, Chat, Export, a Library of runs, models and datasets
(2.20: compare runs, continue a stopped or interrupted one) and a log
([docs/studio.md](studio.md)).

The GUI covers training (text, and images: diffusion, flow matching or a GAN), generation, chat with
attention/token-frequency plots, model management, quantization, evaluation and
export. Settings live in `$AURALITE_HOME/gui_config.json`, the last session
(corpus path, tab) is restored on start.

## 6. Measure before you optimise

```bash
auralite info --model model.pt --bench 128            # decode tokens/s + KV cache size
auralite info --model model.pt --bench 128 --bench-modes    # fp32 / fp16 / int8 KV caches
auralite info --model model.pt --bench 64 --bench-compile   # eager vs torch.compile prefill
auralite info --model model.gguf --perplexity --text corpus.txt   # cached GGUF perplexity
```

Read [faq.md](faq.md) before trusting any speed number, and
[quantization.md](quantization.md) before shrinking a model — the trade-offs are
not what the marketing usually claims.

## Checkpoints

| Format | Train | Generate | Notes |
|---|---|---|---|
| `.pt` (AuraLite) | yes | yes | Safe load by default (`weights_only=True`); pre-2.6.5 files load through a scoped numpy allowlist. `AURALITE_UNSAFE_LOAD=1` is the explicit opt-in for exotic old files. |
| `.safetensors` | save/load | yes | Weights + JSON metadata, no pickle. Text and image models. Needs the optional `safetensors` package (`pip install safetensors` or the `[safetensors]` extra). |
| `.gguf` | no | yes | Inference-only (llama.cpp). Perplexity/cross-entropy scoring supported in-process; `llama-server` mode trades that for shared memory. |
| Hugging Face | import (2.18.1) / export | natively after `auralite import`, or via `transformers` | `auralite import hf:ORG/NAME` reads Llama / Mistral / Qwen2 / Qwen3 into a native checkpoint (no extra packages); `auralite export --format hf` writes a transformers folder. Other architectures: the transformers backend (`.[hf]`). |

## Fine-tune a pretrained model (2.18.1)

```bash
auralite import hf:HuggingFaceTB/SmolLM2-360M-Instruct --out smol.pt        # or a downloaded folder
auralite train --data chats.jsonl --resume smol.pt --lora 16 --memory-plan auto --model smol-chat.pt
auralite train --data chats.jsonl --resume hf:Qwen/Qwen2.5-1.5B-Instruct --quantize nf4 --lora 16 --memory-plan auto --model qwen-chat.pt
auralite lora merge --model qwen-chat.pt --out qwen-merged.pt              # a float model, fast to chat with
auralite export --model qwen-chat.pt --format gguf --quant q8_0 --out qwen-chat.gguf
```

Llama, Mistral, Qwen2/2.5 and Qwen3 models load into AuraLite's own engine
(the same logits as transformers), `--quantize nf4` trains LoRA adapters on
a 4-bit copy (QLoRA, no bitsandbytes, any CPU), `--optimizer adamw8bit`
keeps 8-bit optimizer states, and the result exports back to Hugging Face or
GGUF. Speeds on a CPU and what fits: [training.md](training.md) § 21.

## Export for deployment

```bash
auralite export --model model.pt                      # model.pt2 (torch.export), the default
auralite export --model model.pt --format onnx        # model.onnx (pip install -e '.[export]')
auralite export --model chat.pt --format gguf         # llama.cpp / Ollama / LM Studio (2.18.1)
auralite export --model chat.pt --format hf           # a transformers folder (2.18.1)
```

GGUF and Hugging Face export need a model with a Hugging Face tokenizer — an
imported one, or one trained with `--tokenizer hf:...` — and merge LoRA
adapters on the way.

| Format | Runs with | Notes |
|---|---|---|
| `.pt2` | plain PyTorch: `torch.export.load("model.pt2").module()(input_ids)` | Recommended. Dynamic batch and length (up to the model's context); the tokenizer travels inside — `auralite.export.load_pt2()` returns `(module, metadata)`. Needs nothing beyond torch. |
| ONNX | onnxruntime, any ONNX runtime | Exported through `torch.export` (`onnxscript`, in the `export` extra) at opset 18; `--opset 17` or a missing `onnxscript` use the legacy TorchScript exporter. `--onnx-exporter` forces one. |
| TorchScript | `torch.jit.load` | **Deprecated** — PyTorch deprecated `torch.jit` (warnings since 2.14, unsupported on Python 3.14+). Still available as `--format torchscript`. |

All three export the same function: `input_ids (batch, seq_len) → logits (batch,
seq_len, vocab)` — the full forward pass without a KV cache. The GUI Export tab
offers the same formats.

## Where to look next

- `auralite --help` — every command; `auralite info --help` for the diagnostics.
- [ARCHITECTURE.md](../ARCHITECTURE.md) — module map and the engine's data flow.
- [CHANGELOG.md](../CHANGELOG.md) — what changed in every version, from v2.7 to the current one, and why.
