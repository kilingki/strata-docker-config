# Strata Docker Runtime

Single-container Docker runtime for [Strata](https://github.com/Niko1221/Strata), an offloading inference engine for large MoE models. It serves **Qwen4-35B-A3B** (Unsloth `UD-Q5_K_XL` GGUF) on one 24 GB GPU with a 512K-token context, image input, and MTP speculative decoding.

The image contains the runtime only. Model weights stay on the host. The container starts unloaded, and a small controller loads and unloads the model on request, so it can sit next to other GPU runtimes behind [InferSwap](https://github.com/kilingki/InferSwap).

This repository is [MIT](LICENSE). Strata and the model weights are licensed separately and are not part of this repository.

## Features

- **Long context on one GPU**: 512K tokens with an int8 KV cache. Only the most recent 32K tokens of KV stay in VRAM.
- **Images**: OpenAI `image_url` content parts. The vision encoder runs on the CPU, so it does not take VRAM from the text model.
- **MTP speculative decoding**: about 200 tok/s for generation on an RTX 3090.
- **Explicit lifecycle**: `POST /control/load` and `POST /control/unload` start and stop the engine without restarting the container. VRAM returns to the baseline after unload.
- **OpenAI-compatible proxy**: `/v1/*` requests are forwarded to the engine. Streaming is supported.
- **Output script filter**: an optional `logit_bias` filter keeps answers to Hangul, ASCII, Greek, and symbols.

## Contents

- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Preparing the model](#preparing-the-model)
- [Control API](#control-api)
- [API examples](#api-examples)
- [Logit filter](#logit-filter)
- [Configuration](#configuration)
- [InferSwap](#inferswap)
- [Measurements](#measurements)
- [Tests](#tests)
- [License](#license)

## Architecture

```text
Client / InferSwap
    |
    |  OpenAI-compatible API + control API
    |  http://localhost:<PUBLIC_PORT>
    v
controller (FastAPI on :8000)
    |-- GET  /health
    |-- GET  /control/status
    |-- POST /control/load
    |-- POST /control/unload
    |-- /v1/*  --->  proxy (+ optional logit filter)
                      |
                      v
                 Strata serve.server on 127.0.0.1:8001
                   |-- strata         (CUDA, text + MoE experts)
                   |-- strata-vision  (CPU, image encoder)
```

The container lifecycle and the model lifecycle are separate. Loading starts the engine as a child process group. Unloading stops the whole group and frees its VRAM. The container stays up in both states.

## Requirements

- NVIDIA GPU with 24 GB VRAM
- About 48 GB of system RAM. Cold experts and the PLE table are kept in RAM.
- Docker with Docker Compose and the NVIDIA Container Toolkit
- About 75 GB of disk for the model files

Verified on an RTX 3090 24 GB with 47 GiB RAM under WSL2 Ubuntu, with the image `ghcr.io/niko1221/strata:0.2.31-cuda13`.

## Quick start

1. Copy the example environment file and set the model directory.

```bash
cp .env.example .env
```

```env
PUBLIC_PORT=8030
HOST_MODELS_DIR=/path/to/Strata-data
MODEL_PROFILE=qwen4-35b-a3b-q5
```

`HOST_MODELS_DIR` is mounted read-only at `/models`. The default profile reads `/models/qwen4-35b-a3b/`.

2. Build and start the container. It starts unloaded.

```bash
docker compose build
docker compose up -d
curl -s http://localhost:8030/control/status
```

3. Load the model, send a request, and unload.

```bash
curl -s -X POST http://localhost:8030/control/load
curl -s http://localhost:8030/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 64
  }'
curl -s -X POST http://localhost:8030/control/unload
```

A load takes about 30 seconds.

## Preparing the model

The profile expects these files under `<HOST_MODELS_DIR>/qwen4-35b-a3b/`:

| Path | Role |
| :--- | :--- |
| `trunk40-UD-Q5_K_XL.gguf` | 40-block trunk of the model |
| `pack-UD-Q5_K_XL/` | Packed dense weights and tokenizer |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` | PLE table, kept in RAM |
| `expert-profile-40x256.bin` | Expert profile for the cache |
| `mmproj-BF16.gguf` | Vision projector |
| `mtp-rt-e45bb95/` | MTP drafter |

The GGUF shards and the projector come from `unsloth/Qwen4-35B-A3B-GGUF`. The trunk, pack, expert profile, and MTP drafter are generated with the tools that ship with Strata. Follow the Strata documentation for those steps.

To use other files, add a profile under `configs/models/<name>.env` and set `MODEL_PROFILE` in `.env`.

## Control API

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Controller liveness. It passes while the model is unloaded. |
| `GET` | `/control/status` | Model state |
| `POST` | `/control/load` | Start the engine. Returns when it is ready. |
| `POST` | `/control/unload` | Stop the engine and free VRAM |

Load and unload take an empty body or `{}`. The status response has four fields:

```json
{
  "state": "ready",
  "residency": "resident",
  "active_requests": 0,
  "last_error": null
}
```

`state` is `unloaded`, `loading`, `ready`, `unloading`, or `failed`. Unload returns 409 `BUSY` while a request is active. A `/v1/*` request while the model is not ready returns 503 `model is not ready`. A request past `MAX_ACTIVE_REQUESTS` returns 429.

## API examples

The served model name is `qwen4-35b-a3b-ud-q5_k_xl`. The aliases `qwen4-35b-a3b` and `qwen-vlm` also work.

Streaming:

```bash
curl -N http://localhost:8030/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain binary search."}],
    "max_tokens": 512,
    "stream": true
  }'
```

Image input:

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Describe this image."},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]
  }],
  "max_tokens": 256
}
```

## Logit filter

Qwen models sometimes mix Chinese or Japanese characters into Korean answers. With `LOGIT_FILTER_ENABLED=1` the proxy adds `logit_bias: -100` for every token that would produce a character outside the allowed set:

- Hangul, ASCII, whitespace
- Greek letters and the micro sign, for math and units
- Punctuation and symbols, including emoji

CJK ideographs, kana, Cyrillic, and accented Latin letters are blocked. Accented Latin is blocked because it let Vietnamese words into Korean answers. A `logit_bias` in the request is merged with the filter, and the request's values win.

The filter is enabled in the default profile. To turn it off for one request, such as a translation, send this header:

```bash
curl -s http://localhost:8030/v1/chat/completions \
  -H "x-strata-logit-filter: off" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Translate to Japanese: good morning"}], "max_tokens": 32}'
```

The filter has no measurable effect on generation speed. It adds about 50 ms per request to send the bias list.

## Configuration

`configs/common.env` holds the controller settings. `configs/models/<name>.env` holds one model profile.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MAX_CONTEXT` | `524288` | Maximum context length |
| `KV_CACHE_DTYPE` | `int8` | KV cache type |
| `KV_RESIDENT` | `32768` | Tokens of KV kept in VRAM |
| `VRAM_RESERVE_MIB` | `2048` | VRAM left free for the host |
| `EXPERT_CACHE` | `auto` | VRAM expert cache size |
| `PREFILL_CHUNK` | `4096` | Prompt tokens per prefill step |
| `VISION_ENABLED` | `1` | Accept image input |
| `VISION_GPU` | `0` | Run the vision encoder on the GPU |
| `VISION_MAX_TOKENS` | `1024` | Tokens per image |
| `MTP_ENABLED` | `1` | MTP speculative decoding |
| `MTP_SPEC_K` | `3` | Draft tokens per step |
| `LOGIT_FILTER_ENABLED` | `1` | Output script filter |
| `MAX_ACTIVE_REQUESTS` | `1` | Concurrent requests |
| `MAX_OUTPUT_TOKENS` | `32768` | Output token limit |
| `LOAD_TIMEOUT_SEC` | `300` | Load timeout |

Model profiles must not set `HOST` or `PORT`.

## InferSwap

The runtime follows the InferSwap control contract. A minimal model entry:

```yaml
qwen-vlm:
  baseURL: "http://127.0.0.1:8030"
  name: "Qwen VLM"
  aliases: [qwen4-35b-a3b]
  timeouts:
    healthCheckTimeout: 300
    unloadTimeout: 45
  resourceProfile:
    profileId: rtx3090-qwen4-35b-a3b-ud-q5kxl-512k
    loadPeakBytes: 22303211520
    inferencePeakBytes: 22303211520
    unloadedResidualBytes: 0
    maxConcurrency: 1
  inferencePath: /v1/chat/completions
  maxBodyBytes: 67108864
```

Measure the peaks on your own GPU before you use them.

## Measurements

RTX 3090 24 GB, 47 GiB RAM, Strata 0.2.31, `UD-Q5_K_XL`, three load/infer/unload rounds.

| Item | Result |
| :--- | :--- |
| Load time | 30-31 s |
| VRAM peak above baseline | 21,270 MiB |
| VRAM after unload | Back to baseline, within 6 MiB |
| Generation, 500 tokens | 183-217 tok/s |
| Prefill, 34K tokens | about 5,400 tok/s |
| Needle at 453K tokens | Found, 134 s |
| Minimum free RAM | 12.3 GiB |

## Tests

CPU tests need no GPU or model files:

```bash
python -m venv .venv
.venv/bin/pip install -r controller/requirements.txt pytest
.venv/bin/pytest -q
```

`tests/verify_gpu_runtime.py` runs against a live container. It has smoke, needle, speed, and load/unload round checks:

```bash
python tests/verify_gpu_runtime.py --base-url http://127.0.0.1:8030 --help
```

## License

[MIT](LICENSE)
