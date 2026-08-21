# Hearth — a local chat UI for GGUF models

A single-file web interface and a Flask server for running a local
`llama.cpp` model. No accounts, no telemetry, nothing leaves the machine
except web searches you explicitly ask for.

Built around NVIDIA's Nemotron-3-Nano-4B, but it will drive any GGUF that
`llama-cpp-python` can load.

![status](https://img.shields.io/badge/runs-locally-3f7d54) ![license](https://img.shields.io/badge/license-MIT-3f7d54)

## What it does

**Conversation**
- Real token-by-token streaming over SSE, with a stop button that actually
  cancels the generation server-side
- Three modes: **fast**, **thinking** (reasoning is split into its own panel
  and kept out of the transcript) and **search** (web results with citations)
- Many conversations, each auto-titled, renameable, pinnable, duplicable and
  searchable — stored in the browser, exportable as JSON, or saved to disk
- Branch any answer into a new chat; edit, delete, regenerate or continue a
  cut-off answer, with the continuation stitched back into the same message

**Input**
- Slash commands with autocomplete (`/think`, `/search`, `/temp`, `/export`, …)
- File attachments by button, drag-and-drop or paste — text, code, PDF, DOCX
  and HTML are read server-side and travel with the message
- Voice input, and answers read back aloud

**Output**
- Markdown with syntax highlighting, sanitised through DOMPurify
- HTML the model writes gets a **Preview** button that renders it in a
  sandboxed iframe, and a **Save** button that writes the `.html` file

**Control**
- Fast / Normal / Most accurate presets that drive every sampler at once
- Full sampling control: temperature, top-p, top-k, min-p, repeat penalty,
  seed, stop sequences, reasoning budget
- Hover any control for what it does and a recommended value
- Live context meter, token counts and tokens/sec
- Hot-swap the loaded model from the sidebar — no restart
- Eight themes, adjustable text size, compact mode, full keyboard control

## Requirements

```bash
pip install flask flask-cors llama-cpp-python
pip install ddgs pypdf          # optional: web search, PDF attachments
```

For GPU inference you need a CUDA-enabled `llama-cpp-python`. The stock PyPI
wheel is CPU-only; prebuilt CUDA wheels live at
`https://abetlen.github.io/llama-cpp-python/whl/cu124`. On Windows those wheels
also need `cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll` beside
`llama_cpp/lib/` (install `nvidia-cuda-runtime-cu12` and `nvidia-cublas-cu12`
and copy them across).

## The model is not in this repo

Download a GGUF separately — for example
[nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
quantized, or any other GGUF — and point `NEMO_MODEL` at it. The weights are
NVIDIA's, under the
[NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf),
and are not redistributed here.

## Running it

```bash
python ai_server.py
```

It serves the UI at `http://127.0.0.1:5000` and an OpenAI-compatible API at
`/v1/chat/completions`, so aider, OpenCode or Open WebUI can point at it too.

### Configuration

Every setting is an environment variable, all optional:

| Variable | Default | What it does |
|---|---|---|
| `NEMO_MODEL` | *(path in the source)* | GGUF file to load |
| `NEMO_MODEL_DIR` | folder of `NEMO_MODEL` | scanned for swappable models |
| `NEMO_CTX` | `8192` | context window |
| `NEMO_THREADS` | CPU count | CPU threads |
| `NEMO_GPU_LAYERS` | `0` | `-1` offloads everything to the GPU |
| `NEMO_HOST` / `NEMO_PORT` | `127.0.0.1` / `5000` | bind address |
| `NEMO_THINK_BUDGET` | `2048` | reasoning cap before an answer is forced |
| `NEMO_THINK_ON` / `NEMO_THINK_OFF` | `/think` / `/no_think` | directives this model family uses to switch reasoning on and off |
| `NEMO_CHAT_FORMAT` | auto-detect | override the chat template, e.g. `chatml` |
| `NEMO_FLASH_ATTN` | `1` | flash attention, dropped automatically if the build rejects it |
| `NEMO_SEARCH_RESULTS` | `5` | default sites per search |
| `NEMO_MAX_SEARCH_RESULTS` | `50` | ceiling one request may ask for |
| `NEMO_SEARCH_PROVIDER` | `auto` | `ddgs`, `searxng`, `tavily`, `brave`, `ddg_html` |
| `NEMO_SEARXNG_URL` / `TAVILY_API_KEY` / `BRAVE_API_KEY` | — | search back ends |
| `NEMO_SEARCH_CHARS` | `2500` | characters kept per fetched page |
| `NEMO_FETCH_TIMEOUT` | `8` | seconds to wait for one page |
| `NEMO_ALLOW_PRIVATE_FETCH` | `0` | `1` lets fetched pages resolve to private addresses |
| `NEMO_MAX_UPLOAD` | `16777216` | upload ceiling for `/extract` |
| `NEMO_MAX_EXTRACT_CHARS` | `200000` | characters kept from one uploaded document |
| `NEMO_CORS_ORIGINS` | loopback only | extra browser origins |
| `NEMO_NO_BROWSER` | `0` | `1` stops it opening a browser tab |

### Endpoints

| Route | Purpose |
|---|---|
| `POST /stream` | SSE generation: tokens, reasoning, search stages, stats |
| `POST /generate` | same thing, non-streaming |
| `POST /cancel` | stop a running generation |
| `POST /v1/chat/completions` | OpenAI-compatible |
| `POST /count_tokens` | what the next request would cost |
| `GET /models`, `POST /load_model` | list and hot-swap GGUF files |
| `POST /extract` | upload → plain text (txt, code, html, docx, pdf) |
| `GET/POST /server_chats` | chats saved on disk as JSON |
| `GET /server_chats/<id>` | read or `DELETE` one saved chat |
| `POST /search` | run a web search without generating |
| `POST /save_chat`, `GET /list_chats` | the older markdown chat dump |
| `GET /history` | server-side history for clients that don't send their own |
| `GET /presets` | the sampling presets, as JSON |
| `GET /v1/models` | OpenAI-compatible model list |
| `GET /capabilities`, `/info`, `/stats` | what this server supports, and how it is doing |

## Security notes

- The server binds to loopback and has **no authentication**. Binding to
  `0.0.0.0` exposes the model to anyone who can reach the port.
- CORS is restricted to loopback origins by default.
- Fetched search results cannot resolve to private addresses unless
  `NEMO_ALLOW_PRIVATE_FETCH=1`.
- Generated HTML previews run in an iframe with `allow-scripts` but no
  `allow-same-origin`, so a page the model writes cannot reach the app.
- One generation at a time: `llama.cpp` shares a context, and concurrent calls
  corrupt it.

## Credits

The interface loads [marked](https://github.com/markedjs/marked) (MIT),
[DOMPurify](https://github.com/cure53/DOMPurify) (Apache-2.0 / MPL-2.0) and
[highlight.js](https://github.com/highlightjs/highlight.js) (BSD-3-Clause)
from CDNs at runtime. Server side: Flask (BSD-3-Clause),
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python) (MIT), and
optionally [ddgs](https://github.com/deedy5/ddgs) (MIT) and
[pypdf](https://github.com/py-pdf/pypdf) (BSD-3-Clause).

The layout takes cues from several modern chat interfaces; the Sage palette is
its own. Not affiliated with or endorsed by any of them.

## Licence

MIT — see [LICENSE](LICENSE). It covers the server and the interface only;
[NOTICE](NOTICE) spells out what it does not cover, including the model weights.
