#!/usr/bin/env python3
"""
Hearth - a local chat server for GGUF models
============================================

Improvements over the previous version:
  * REAL token-by-token streaming (was: generate everything, then fake-type it)
  * Uses the model's own chat template instead of hand-rolled "User:/Assistant:"
  * Dropped stop=["\\n\\n"], which was truncating every multi-paragraph answer
  * Thread lock around the model (llama_cpp is NOT thread-safe; Flask is threaded)
  * SSE frames are JSON, so whitespace / newlines / code indentation survive
  * Client owns the conversation; server is stateless (fixes edit/delete/regenerate)
  * Context-aware history trimming so long chats don't overflow n_ctx
  * /cancel endpoint - stops burning CPU when the user hits stop
  * Real token counts and tokens/sec instead of len(text.split())
  * Path-traversal fix in /save_chat, absolute paths, env-var config
  * OpenAI-compatible /v1/chat/completions so aider / OpenCode / Open WebUI can use it

v3 adds:
  * Thinking mode - reasoning is split into its own stream channel and shown
    separately, with a token budget and a forced-answer pass when it overruns
  * Search mode - pluggable web search (ddgs / SearXNG / Tavily / Brave) with
    page extraction, numbered sources and inline citations
  * Full sampling control: top_k, min_p, repeat_penalty, seed, custom stops
  * /count_tokens so the UI can show live context usage

v3.1 fixes:
  * Malformed request fields (null / "" / "abc" for numbers) no longer 500 - they
    fall back to defaults, everywhere rather than just in gen_params()
  * /v1/chat/completions accepts OpenAI's list-of-parts content, emits the role
    in its first stream chunk and a final finish_reason chunk, and returns a
    JSON error instead of a truncated stream when generation fails
  * The llama.cpp generator is closed on every exit path, so cancelling no
    longer leaves the shared context half-decoded for the next request
  * The forced-answer pass after a reasoning overrun is re-trimmed to n_ctx
  * /generate honours /cancel too (previously stop only worked while streaming)
  * _sessions is mutex-guarded; Flask serves it from several threads
  * **kwargs detection no longer depends on the parameter being named "kwargs"
  * Browser origins are restricted to loopback (see the CORS note below), and
    search-result pages can no longer be fetched from private addresses

v4 adds:
  * A model library - /models lists every .gguf next to the loaded one and
    /load_model swaps it in place, under the generation lock
  * /extract turns an uploaded txt / code / html / docx / pdf file into text so
    the UI can attach documents to a message
  * /server_chats keeps chats as JSON on disk, so they survive the browser

Config via environment variables (all optional):
  NEMO_MODEL, NEMO_CTX, NEMO_THREADS, NEMO_GPU_LAYERS, NEMO_CHAT_FORMAT,
  NEMO_HOST, NEMO_PORT, NEMO_NO_BROWSER, NEMO_FLASH_ATTN,
  NEMO_CORS_ORIGINS          extra browser origins, comma-separated ("*" = any)
  NEMO_ALLOW_PRIVATE_FETCH   1 = let search results resolve to private addresses
  NEMO_MODEL_DIR             folder scanned for swappable .gguf files
  NEMO_MAX_UPLOAD            byte ceiling for /extract uploads (default 16 MB)
  NEMO_MAX_EXTRACT_CHARS     character ceiling for extracted document text
  NEMO_MAX_SEARCH_RESULTS    ceiling for one search request (default 50)
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
from llama_cpp import Llama

import ai_extras
from ai_extras import SearchError, ThinkSplitter

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = os.getenv(
    "NEMO_MODEL",
    r"C:\models\Nemotron-3-Nano-4B-GGUF\Nemotron-3-Nano-4B-TurboQuant-Q4_K_M.gguf",
)
CONTEXT_SIZE = int(os.getenv("NEMO_CTX", "8192"))
THREADS = int(os.getenv("NEMO_THREADS", str(os.cpu_count() or 8)))
GPU_LAYERS = int(os.getenv("NEMO_GPU_LAYERS", "0"))
FLASH_ATTN = os.getenv("NEMO_FLASH_ATTN", "1") == "1"
CHAT_FORMAT = os.getenv("NEMO_CHAT_FORMAT") or None  # e.g. "chatml"; None = auto-detect
HOST = os.getenv("NEMO_HOST", "127.0.0.1")
PORT = int(os.getenv("NEMO_PORT", "5000"))
OPEN_BROWSER = os.getenv("NEMO_NO_BROWSER", "0") != "1"

UI_FILE = "ai_interface_ultimate.html"
CHATS_DIR = BASE_DIR / "chats"
RESERVE_TOKENS = 256  # headroom so the prompt never fills the whole window

# Reasoning control. Nemotron 1.5 and Nemotron-Nano 9B v2 switch modes with
# /think and /no_think in the system prompt; override for other model families
# (Llama-Nemotron uses "detailed thinking on" / "detailed thinking off").
THINK_ON_DIRECTIVE = os.getenv("NEMO_THINK_ON", "/think")
THINK_OFF_DIRECTIVE = os.getenv("NEMO_THINK_OFF", "/no_think")
DEFAULT_THINK_BUDGET = int(os.getenv("NEMO_THINK_BUDGET", "2048"))

# Search
SEARCH_RESULTS = int(os.getenv("NEMO_SEARCH_RESULTS", "5"))
# How many results a single request may ask for. The old ceiling was 10, which
# the UI slider mirrored; the providers themselves go further.
MAX_SEARCH_RESULTS = int(os.getenv("NEMO_MAX_SEARCH_RESULTS", "50"))
SEARCH_CHARS_PER_PAGE = int(os.getenv("NEMO_SEARCH_CHARS", "2500"))

DEFAULT_SYSTEM_PROMPT = "You are a helpful, accurate assistant."

# Only strip known control tokens. The old regex was [<|｜][^>|｜]*[>|｜], which
# also ate legitimate text like "5 < 10 | 3 > 2" and any HTML inside code blocks.
SPECIAL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|begin_of_text|end_of_text|eot_id|start_header_id|"
    r"end_header_id|endoftext|system|user|assistant)\|>"
    r"|<｜[^｜>]{0,40}｜>",
)


# ============================================================================
# MODEL LOADING
# ============================================================================

if not Path(MODEL_PATH).exists():
    sys.exit(
        f"\nModel file not found:\n  {MODEL_PATH}\n\n"
        f"Set the path with the NEMO_MODEL environment variable, or edit MODEL_PATH.\n"
    )

print(f"Loading model: {Path(MODEL_PATH).name}")
print(f"  context {CONTEXT_SIZE} | threads {THREADS} | gpu_layers {GPU_LAYERS}")
_load_start = time.time()

_llama_kwargs = dict(
    model_path=MODEL_PATH,
    n_ctx=CONTEXT_SIZE,
    n_threads=THREADS,
    n_gpu_layers=GPU_LAYERS,
    flash_attn=FLASH_ATTN,
    verbose=False,
)
if CHAT_FORMAT:
    _llama_kwargs["chat_format"] = CHAT_FORMAT

try:
    llm = Llama(**_llama_kwargs)
except TypeError as exc:
    # flash_attn (and occasionally other kwargs) came and went across
    # llama-cpp-python releases. Retry without the ones this build rejects
    # rather than dying at startup.
    _llama_kwargs.pop("flash_attn", None)
    print(f"  note: retrying without flash_attn ({exc})")
    llm = Llama(**_llama_kwargs)
LOAD_TIME = time.time() - _load_start
print(f"Model loaded in {LOAD_TIME:.2f}s")

# One generation at a time. llama_cpp shares a single context; concurrent calls
# corrupt output or segfault. Flask's dev server is threaded by default.
_model_lock = threading.Lock()
# Separate lock for tokenize(). /count_tokens fires on every keystroke, so it
# must not queue behind a multi-minute generation - but it still can't run
# concurrently with one on the same Llama object.
_tokenize_lock = threading.Lock()
LOCK_TIMEOUT = 180  # seconds a queued request will wait before giving up

# request_id -> Event, set when the client asks to cancel
_cancel_events: dict[str, threading.Event] = {}
_cancel_lock = threading.Lock()

# Server-side session store, kept only as a fallback for clients that don't
# send their own message list (e.g. curl, the older HTML interfaces).
_sessions: dict[str, list[dict]] = {}
MAX_SESSIONS = 50
# Flask is threaded, so every read/write of _sessions needs to be guarded.
_sessions_lock = threading.Lock()


def _remember(session_id: str, role: str, content: str) -> None:
    """Server-side history for non-UI clients. Bounded, oldest session evicted."""
    with _sessions_lock:
        if session_id not in _sessions and len(_sessions) >= MAX_SESSIONS:
            _sessions.pop(next(iter(_sessions)))
        _sessions.setdefault(session_id, []).append({"role": role, "content": content})
        _sessions[session_id] = _sessions[session_id][-100:]


def _recall(session_id: str) -> list[dict]:
    with _sessions_lock:
        return list(_sessions.get(session_id, []))

_stats = {"requests": 0, "tokens_generated": 0, "generation_seconds": 0.0}
_stats_lock = threading.Lock()


def _detect_chat_support() -> bool:
    """Check once whether the GGUF ships a usable chat template."""
    try:
        llm.create_chat_completion(
            messages=[{"role": "user", "content": "hi"}], max_tokens=1
        )
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  chat template unavailable ({exc}); falling back to raw prompts")
        return False


def _supported_params() -> set[str]:
    """
    min_p, seed and friends were added to llama-cpp-python at different times.
    Passing an unknown kwarg raises TypeError, so check the signature once and
    silently drop anything this build doesn't understand.
    """
    import inspect

    wanted = {"max_tokens", "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "stop", "seed"}
    try:
        signature = inspect.signature(llm.create_chat_completion)
        # A **kwargs catch-all accepts everything - and it is not always spelled
        # "kwargs", so match on the parameter kind rather than on its name.
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
            return wanted
        accepted = set(signature.parameters)
        missing = wanted - accepted
        if missing:
            print(f"  note: this llama-cpp build ignores {', '.join(sorted(missing))}")
        return wanted & accepted
    except (TypeError, ValueError):
        return wanted


SUPPORTED_PARAMS = _supported_params()
USE_CHAT_API = _detect_chat_support()
print(f"  chat template: {'native' if USE_CHAT_API else 'manual fallback'}\n")


# ============================================================================
# HELPERS
# ============================================================================

def count_tokens(text: str) -> int:
    if not text:
        return 0
    try:
        with _tokenize_lock:
            return len(llm.tokenize(text.encode("utf-8"), add_bos=False))
    except Exception:  # noqa: BLE001
        return max(1, len(text) // 4)  # ~4 chars/token is close enough to fall back on


def clean_text(text: str) -> str:
    return SPECIAL_TOKEN_RE.sub("", text).strip()


def _content_to_text(content) -> str:
    """OpenAI clients may send content as a list of typed parts, or as null."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


def normalize_messages(raw) -> list[dict]:
    """Coerce whatever a client sent into [{'role': str, 'content': str}, ...]."""
    out: list[dict] = []
    if not isinstance(raw, list):
        return out
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = _content_to_text(msg.get("content")).strip()
        if role in ("system", "user", "assistant") and content:
            out.append({"role": role, "content": content})
    return out


def build_messages(payload: dict) -> list[dict]:
    """
    Assemble the message list.

    Preferred: the client sends `messages` (its own view of the conversation),
    which keeps the server stateless and makes edit / delete / regenerate correct.
    Fallback: `prompt` + server-side session history, for old clients.
    """
    system_prompt = (payload.get("system_prompt") or DEFAULT_SYSTEM_PROMPT).strip()
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    client_messages = normalize_messages(payload.get("messages"))
    if client_messages:
        # A system turn inside `messages` wins over the separate system_prompt
        # field, so OpenAI-shaped payloads behave the way callers expect.
        leading_system = [m for m in client_messages if m["role"] == "system"]
        if leading_system:
            messages[0] = {"role": "system", "content": leading_system[0]["content"]}
        messages.extend(m for m in client_messages if m["role"] != "system")
        return messages

    session_id = payload.get("session_id", "default")
    for msg in _recall(session_id)[-16:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    user_input = (payload.get("prompt") or "").strip()
    if user_input:
        messages.append({"role": "user", "content": user_input})
    return messages


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text down to roughly `max_tokens`, keeping the head and the tail.

    The tail matters: with search results the user's actual question is last.
    """
    if count_tokens(text) <= max_tokens:
        return text
    budget_chars = max(64, max_tokens * 4)
    head = max(1, int(budget_chars * 0.7))
    tail = max(1, budget_chars - head)
    # `tail` must never reach 0: text[-0:] is the *whole* string, which would
    # silently undo the trim.
    while count_tokens(text[:head] + text[-tail:]) > max_tokens and head > 400:
        head = max(1, int(head * 0.8))
        tail = max(1, int(tail * 0.8))
    return f"{text[:head]}\n\n[... trimmed to fit the context window ...]\n\n{text[-tail:]}"


def trim_to_context(messages: list[dict], max_new_tokens: int) -> list[dict]:
    """Drop the oldest turns until the prompt fits. System + last user always stay."""
    budget = CONTEXT_SIZE - max_new_tokens - RESERVE_TOKENS
    if budget <= 0:
        budget = CONTEXT_SIZE // 2

    system = messages[0] if messages and messages[0].get("role") == "system" else None
    rest = messages[1:] if system else messages

    # The system turn is kept whatever happens, so it has to be trimmed too -
    # otherwise a long enough one overflows n_ctx by itself and the request 500s.
    # Half the budget is the most it may claim; the conversation needs the rest.
    if system is not None:
        system_budget = max(256, budget // 2)
        if count_tokens(system.get("content", "")) > system_budget:
            system = dict(system)
            system["content"] = _truncate_to_tokens(system.get("content", ""), system_budget)

    used = count_tokens(system.get("content", "")) if system else 0
    kept: list[dict] = []
    for msg in reversed(rest):
        cost = count_tokens(msg.get("content", "")) + 8  # ~role/format overhead
        if used + cost > budget:
            if kept:
                break
            # The newest turn alone doesn't fit - happens when search results
            # are folded in. Truncate it rather than letting llama.cpp fail.
            room = max(256, budget - used - 8)
            msg = dict(msg)
            msg["content"] = _truncate_to_tokens(msg.get("content", ""), room)
            cost = count_tokens(msg["content"]) + 8
        used += cost
        kept.append(msg)
    kept.reverse()

    return ([system] if system else []) + kept


def messages_to_prompt(messages: list[dict]) -> str:
    """Manual template, used only when the GGUF has no chat template."""
    parts = []
    for msg in messages:
        if msg["role"] == "system":
            parts.append(msg["content"])
        elif msg["role"] == "user":
            parts.append(f"User: {msg['content']}")
        else:
            parts.append(f"Assistant: {msg['content']}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def _num(payload: dict, key: str, default, cast=float):
    """Coerce a request field, tolerating null / "" / garbage."""
    value = payload.get(key, default)
    if value is None or value == "":
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def gen_params(payload: dict) -> dict:
    """Sampling settings, clamped to sane ranges."""
    stop = payload.get("stop")
    if isinstance(stop, str):          # OpenAI allows a bare string here
        stop = [stop]
    if isinstance(stop, list):
        # Every entry is encoded by llama.cpp, so anything that is not a string
        # crashes the generation. Coerce what is coercible, drop the rest, and
        # cap the list so one request cannot hand over thousands of sequences.
        stop = [str(x) for x in stop if isinstance(x, (str, int, float)) and str(x)][:16]
    else:
        stop = None
    params = {
        "max_tokens": max(1, min(_num(payload, "max_tokens", 512, int), CONTEXT_SIZE - 64)),
        "temperature": max(0.0, min(_num(payload, "temperature", 0.7), 2.0)),
        "top_p": max(0.05, min(_num(payload, "top_p", 0.9), 1.0)),
        "top_k": max(0, _num(payload, "top_k", 40, int)),
        "min_p": max(0.0, min(_num(payload, "min_p", 0.05), 1.0)),
        "repeat_penalty": max(1.0, min(_num(payload, "repeat_penalty", 1.1), 2.0)),
        # NOTE: no "\n\n" here. That was cutting off every multi-paragraph reply.
        "stop": stop or ([] if USE_CHAT_API else ["User:", "\nUser:"]),
    }
    seed = payload.get("seed")
    if seed not in (None, "", -1, "-1"):
        try:
            params["seed"] = int(seed)
        except (TypeError, ValueError):
            pass
    return {k: v for k, v in params.items() if k in SUPPORTED_PARAMS or k == "max_tokens"}


def resolve_mode(payload: dict) -> str:
    mode = str(payload.get("mode", "fast")).lower()
    return mode if mode in ("fast", "think", "search") else "fast"


def resolve_think_budget(payload: dict) -> int:
    """0 disables the budget entirely; anything unparseable falls back."""
    budget = _num(payload, "max_thinking_tokens", DEFAULT_THINK_BUDGET, int)
    return max(0, min(budget, CONTEXT_SIZE * 4))


def apply_think_directive(messages: list[dict], thinking: bool) -> list[dict]:
    """Prepend /think or /no_think to the system message."""
    directive = THINK_ON_DIRECTIVE if thinking else THINK_OFF_DIRECTIVE
    if not directive:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0]["role"] == "system":
        if not out[0]["content"].lstrip().startswith(("/think", "/no_think")):
            out[0]["content"] = f"{directive}\n{out[0]['content']}"
    else:
        out.insert(0, {"role": "system", "content": directive})
    return out


def _search_char_budget(max_new_tokens: int) -> int:
    """
    How much room the sources may take.

    Roughly four characters per token, keeping the answer, the question and a
    safety margin outside the budget. On an 8K window that lands near 19K
    characters; a 32K model gets proportionally more.
    """
    spare_tokens = max(512, CONTEXT_SIZE - max_new_tokens - RESERVE_TOKENS - 512)
    return max(4_000, min(spare_tokens * 4, 60_000))


def run_search(payload: dict, messages: list[dict]) -> tuple[list[dict], str, str]:
    """Search the web and fold the results into the final user turn."""
    last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
    if last_user is None:
        raise SearchError("nothing to search for")

    query = (payload.get("search_query") or "").strip() or ai_extras.make_search_query(
        last_user["content"]
    )
    limit = max(1, min(_num(payload, "search_results", SEARCH_RESULTS, int), MAX_SEARCH_RESULTS))

    # Past a handful of results the interesting axis is *how many sites*, so cap
    # each domain and, when asked, fan the question out into several searches.
    per_domain = 2 if limit > 8 else 0
    queries = [query]
    if payload.get("deep_search"):
        queries = ai_extras.derive_queries(last_user["content"], query)
    results, provider, used = ai_extras.multi_search(queries, limit, per_domain)
    if len(used) > 1:
        query = " | ".join(used)

    if payload.get("fetch_pages", True):
        per_page = max(400, min(_num(payload, "search_chars", SEARCH_CHARS_PER_PAGE, int), 8000))
        results = ai_extras.fetch_pages(results, per_page, workers=min(8, max(4, len(results))))

    block = ai_extras.build_context_block(
        query, results, total_char_cap=_search_char_budget(_num(payload, "max_tokens", 512, int))
    )
    # Folded into the user turn rather than added as a second system message,
    # because plenty of chat templates only accept one system message.
    last_user["content"] = f"{block}\n\n---\n\nQuestion: {last_user['content']}"
    return results, query, provider


def generate_channels(messages, params, cancel, thinking: bool, think_budget: int):
    """
    Yield ('thinking'|'answer'|'notice', text) as the model produces output.

    When reasoning overruns `think_budget`, the generation is cut short and a
    second pass is run that asks for the answer directly - otherwise a stuck
    model can spend the whole context talking to itself.
    """
    splitter = ThinkSplitter(assume_thinking=thinking)
    think_chars = 0
    # Char-based budgeting: tokenizing every delta would cost more than it saves.
    budget_chars = think_budget * 4 if think_budget else 0
    reasoning: list[str] = []
    produced_answer = False
    overflowed = False

    # Held explicitly so it can be closed before a second pass starts. Two
    # generations must never be open on the same llama context at once.
    first = stream_tokens(messages, params, cancel)
    try:
        for delta in first:
            for channel, text in splitter.feed(delta):
                if channel == "thinking":
                    reasoning.append(text)
                    think_chars += len(text)
                    yield "thinking", text
                    if budget_chars and think_chars > budget_chars and not produced_answer:
                        overflowed = True
                        break
                else:
                    produced_answer = True
                    yield "answer", text
            if overflowed:
                break
    finally:
        first.close()

    if not overflowed:
        for channel, text in splitter.flush():
            yield channel, text
        return

    yield "notice", f"Reasoning budget ({think_budget} tokens) reached - answering now."
    answer_params = dict(params)
    answer_params["max_tokens"] = min(params["max_tokens"], 1024)
    followup = apply_think_directive(
        messages
        + [
            {
                "role": "user",
                "content": "You have used your full reasoning budget. Your notes so far:\n\n"
                + "".join(reasoning)[-6000:]
                + "\n\nGive the final answer now, directly, with no further reasoning.",
            }
        ],
        thinking=False,
    )
    # The notes turn is bolted onto an already context-sized prompt, so the
    # second pass has to be re-trimmed or it can overflow n_ctx and throw.
    followup = trim_to_context(followup, answer_params["max_tokens"])
    tail = ThinkSplitter(assume_thinking=False)
    second = stream_tokens(followup, answer_params, cancel)
    try:
        for delta in second:
            for channel, text in tail.feed(delta):
                if channel == "answer":
                    yield "answer", text
        for channel, text in tail.flush():
            if channel == "answer":
                yield channel, text
    finally:
        second.close()


def sse(event: dict) -> str:
    """JSON-encoded SSE frame - safe for newlines, indentation and unicode."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def register_cancel(request_id: str | None) -> threading.Event | None:
    if not request_id:
        return None
    event = threading.Event()
    with _cancel_lock:
        _cancel_events[request_id] = event
    return event


def release_cancel(request_id: str | None) -> None:
    if not request_id:
        return
    with _cancel_lock:
        _cancel_events.pop(request_id, None)


def record_stats(tokens: int, seconds: float) -> None:
    with _stats_lock:
        _stats["requests"] += 1
        _stats["tokens_generated"] += tokens
        _stats["generation_seconds"] += seconds


def stream_tokens(messages: list[dict], params: dict, cancel: threading.Event | None):
    """Yield text deltas as llama.cpp produces them.

    The underlying llama.cpp generator is closed explicitly on every exit path.
    Abandoning it mid-generation leaves the shared context in a half-decoded
    state that the next request inherits.
    """
    if USE_CHAT_API:
        chunks = llm.create_chat_completion(messages=messages, stream=True, **params)
        extract = lambda chunk: chunk["choices"][0].get("delta", {}).get("content")  # noqa: E731
    else:
        chunks = llm(messages_to_prompt(messages), stream=True, echo=False, **params)
        extract = lambda chunk: chunk["choices"][0].get("text")  # noqa: E731

    try:
        for chunk in chunks:
            if cancel is not None and cancel.is_set():
                break
            if not chunk.get("choices"):
                continue
            piece = extract(chunk)
            if piece:
                yield piece
    finally:
        close = getattr(chunks, "close", None)
        if close is not None:
            close()


# ============================================================================
# APP
# ============================================================================

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

# CORS(app) with no arguments reflects *any* Origin and approves the preflight
# for every route. On a loopback bind that is not harmless - it is the whole
# problem: a JSON POST from another site would normally fail its preflight, and
# reflecting the origin is what makes it succeed. Any page the user has open
# could then drive this server (burn the GPU on /generate, read /history, write
# files through /save_chat) with no credentials, because there is no auth here
# to begin with.
#
# Browsers do not apply CORS to same-origin requests, so the bundled UI keeps
# working however you bind. Set NEMO_CORS_ORIGINS (comma-separated, or "*" to
# restore the old behaviour) if another host genuinely needs browser access.
#
# Note this protects browsers only. Binding NEMO_HOST=0.0.0.0 exposes an
# unauthenticated server to the whole network no matter what these headers say.
_LOOPBACK_ORIGINS = [r"^https?://localhost(:\d+)?$", r"^https?://127(\.\d+){3}(:\d+)?$",
                     r"^https?://\[::1\](:\d+)?$"]
_cors_env = os.getenv("NEMO_CORS_ORIGINS", "").strip()
if _cors_env == "*":
    CORS_ORIGINS = "*"
elif _cors_env:
    CORS_ORIGINS = _LOOPBACK_ORIGINS + [o.strip() for o in _cors_env.split(",") if o.strip()]
else:
    CORS_ORIGINS = _LOOPBACK_ORIGINS
CORS(app, origins=CORS_ORIGINS)


@app.after_request
def no_cache(response):
    if request.path in ("/", f"/{UI_FILE}"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/")
def index():
    if not (BASE_DIR / UI_FILE).exists():
        return f"{UI_FILE} not found next to ai_server.py", 404
    return send_from_directory(BASE_DIR, UI_FILE)


@app.route("/generate", methods=["POST"])
def generate():
    payload = request.get_json(silent=True) or {}
    messages = build_messages(payload)
    if not any(m["role"] == "user" for m in messages):
        return jsonify({"error": "No prompt provided"}), 400

    mode = resolve_mode(payload)
    params = gen_params(payload)
    think_budget = resolve_think_budget(payload)
    request_id = payload.get("request_id")
    sources, query, provider = [], None, None

    if mode == "search":
        try:
            sources, query, provider = run_search(payload, messages)
        except SearchError as exc:
            return jsonify({"error": f"Search failed: {exc}"}), 502

    messages = apply_think_directive(messages, thinking=(mode == "think"))
    messages = trim_to_context(messages, params["max_tokens"])

    if not _model_lock.acquire(timeout=LOCK_TIMEOUT):
        return jsonify({"error": "Model is busy. Try again in a moment."}), 503

    # /stop works for non-streaming requests too, as long as the client sent a
    # request_id. Without this, "stop" on a slow non-streamed reply did nothing.
    cancel = register_cancel(request_id)
    start = time.time()
    try:
        reasoning, answer, notices = [], [], []
        for channel, text in generate_channels(
            messages, params, cancel, mode == "think", think_budget
        ):
            (reasoning if channel == "thinking" else answer if channel == "answer" else notices).append(text)

        reasoning_text = clean_text("".join(reasoning))
        answer_text = clean_text("".join(answer))
        elapsed = time.time() - start
        out_tokens = count_tokens(reasoning_text + answer_text)
        record_stats(out_tokens, elapsed)

        return jsonify(
            {
                "response": answer_text,
                "reasoning": reasoning_text,
                "reasoning_tokens": count_tokens(reasoning_text) if reasoning_text else 0,
                "notices": notices,
                "sources": [
                    {k: v for k, v in s.items() if k != "content"} for s in sources
                ],
                "search_query": query,
                "search_provider": provider,
                "stopped": bool(cancel and cancel.is_set()),
                "mode": mode,
                "tokens_used": out_tokens,
                "generation_time": round(elapsed, 2),
                "tokens_per_second": round(out_tokens / elapsed, 1) if elapsed else 0,
                "context_used": count_tokens("".join(m["content"] for m in messages)),
                "context_limit": CONTEXT_SIZE,
            }
        )
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("generation failed")
        return jsonify({"error": str(exc)}), 500
    finally:
        release_cancel(request_id)
        _model_lock.release()


@app.route("/stream", methods=["POST"])
def stream_generate():
    """
    Server-sent events. Frame types:
      start   - generation accepted
      search  - {stage: "searching"|"results", query, results, provider}
      token   - {channel: "thinking"|"answer", text}
      notice  - a non-fatal message (e.g. reasoning budget hit)
      done    - final counts and timings
      error   - fatal
    """
    payload = request.get_json(silent=True) or {}
    messages = build_messages(payload)
    if not any(m["role"] == "user" for m in messages):
        return jsonify({"error": "No prompt provided"}), 400

    mode = resolve_mode(payload)
    params = gen_params(payload)
    think_budget = resolve_think_budget(payload)
    session_id = payload.get("session_id", "default")
    request_id = payload.get("request_id") or uuid.uuid4().hex
    user_input = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    cancel = register_cancel(request_id)

    def event_stream():
        nonlocal messages
        sources = []
        try:
            try:
                yield sse({"type": "start", "request_id": request_id, "mode": mode})

                if mode == "search":
                    yield sse({"type": "search", "stage": "searching"})
                    try:
                        sources, query, provider = run_search(payload, messages)
                        yield sse(
                            {
                                "type": "search",
                                "stage": "results",
                                "query": query,
                                "provider": provider,
                                "results": [
                                    {
                                        "title": r.get("title"),
                                        "url": r.get("url"),
                                        "snippet": (r.get("snippet") or "")[:220],
                                        "fetched": r.get("fetched", False),
                                    }
                                    for r in sources
                                ],
                            }
                        )
                    except SearchError as exc:
                        yield sse({"type": "notice", "text": f"Search unavailable ({exc}). Answering from the model alone."})

                if cancel is not None and cancel.is_set():
                    yield sse({"type": "done", "stopped": True, "tokens": 0, "elapsed": 0})
                    return

                thinking = mode == "think"
                messages = apply_think_directive(messages, thinking=thinking)
                messages = trim_to_context(messages, params["max_tokens"])
                prompt_tokens = count_tokens("".join(m["content"] for m in messages))
                yield sse({"type": "context", "prompt_tokens": prompt_tokens, "limit": CONTEXT_SIZE})
            except Exception as exc:  # noqa: BLE001
                yield sse({"type": "error", "message": str(exc)})
                return

            if not _model_lock.acquire(timeout=LOCK_TIMEOUT):
                yield sse({"type": "error", "message": "Model is busy. Try again in a moment."})
                return

            reasoning, answer = [], []
            start = time.time()
            first_token_at = None
            think_done_at = None
            try:
                for channel, text in generate_channels(
                    messages, params, cancel, mode == "think", think_budget
                ):
                    if channel == "notice":
                        yield sse({"type": "notice", "text": text})
                        continue
                    if first_token_at is None:
                        first_token_at = time.time()
                    if channel == "thinking":
                        reasoning.append(text)
                    else:
                        if think_done_at is None and reasoning:
                            think_done_at = time.time()
                        answer.append(text)
                    yield sse({"type": "token", "channel": channel, "text": text})

                reasoning_text = clean_text("".join(reasoning))
                answer_text = clean_text("".join(answer))
                elapsed = time.time() - start
                reasoning_tokens = count_tokens(reasoning_text) if reasoning_text else 0
                answer_tokens = count_tokens(answer_text) if answer_text else 0
                record_stats(reasoning_tokens + answer_tokens, elapsed)

                if answer_text:
                    _remember(session_id, "user", user_input)
                    _remember(session_id, "assistant", answer_text)

                yield sse(
                    {
                        "type": "done",
                        "stopped": bool(cancel and cancel.is_set()),
                        "tokens": reasoning_tokens + answer_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "answer_tokens": answer_tokens,
                        "elapsed": round(elapsed, 2),
                        "thinking_seconds": round(think_done_at - start, 2) if think_done_at else None,
                        "time_to_first_token": round(first_token_at - start, 2) if first_token_at else None,
                        "tokens_per_second": round((reasoning_tokens + answer_tokens) / elapsed, 1)
                        if elapsed
                        else 0,
                    }
                )
            except GeneratorExit:
                raise
            except Exception as exc:  # noqa: BLE001
                app.logger.exception("stream failed")
                yield sse({"type": "error", "message": str(exc)})
            finally:
                _model_lock.release()
        finally:
            # Runs on every exit, including a client that hangs up during
            # the search phase: GeneratorExit is a BaseException, so the
            # except-Exception paths never saw it and the entry leaked.
            release_cancel(request_id)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.route("/cancel", methods=["POST"])
def cancel():
    payload = request.get_json(silent=True) or {}
    request_id = payload.get("request_id")
    with _cancel_lock:
        event = _cancel_events.get(request_id)
    if event:
        event.set()
        return jsonify({"status": "cancelling"})
    return jsonify({"status": "not_found"}), 404


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoint - point aider / OpenCode / Open WebUI here with
# base_url=http://127.0.0.1:5000/v1 and any dummy API key.
# ---------------------------------------------------------------------------

@app.route("/v1/models")
def v1_models():
    return jsonify(
        {
            "object": "list",
            "data": [{"id": Path(MODEL_PATH).stem, "object": "model", "owned_by": "local"}],
        }
    )


@app.route("/v1/chat/completions", methods=["POST"])
def v1_chat_completions():
    payload = request.get_json(silent=True) or {}
    # Real OpenAI clients send content as a list of typed parts and sometimes
    # roles we don't handle; normalize before anything touches ["content"].
    messages = normalize_messages(payload.get("messages"))
    if not messages:
        return jsonify({"error": {"message": "messages is required"}}), 400

    params = gen_params(payload)
    messages = trim_to_context(messages, params["max_tokens"])
    model_id = Path(MODEL_PATH).stem
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    if not payload.get("stream"):
        if not _model_lock.acquire(timeout=LOCK_TIMEOUT):
            return jsonify({"error": {"message": "busy"}}), 503
        try:
            if USE_CHAT_API:
                result = llm.create_chat_completion(messages=messages, **params)
                text = result["choices"][0]["message"].get("content") or ""
            else:
                result = llm(messages_to_prompt(messages), echo=False, **params)
                text = result["choices"][0]["text"]
            text = clean_text(text)
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("completion failed")
            return jsonify({"error": {"message": str(exc), "type": "server_error"}}), 500
        finally:
            _model_lock.release()

        return jsonify(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": result["choices"][0].get("finish_reason") or "stop",
                    }
                ],
                "usage": result.get("usage", {}),
            }
        )

    def frame(delta: dict, finish_reason=None) -> str:
        return "data: " + json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            },
            ensure_ascii=False,
        ) + "\n\n"

    def openai_stream():
        if not _model_lock.acquire(timeout=LOCK_TIMEOUT):
            yield frame({}, "stop")
            yield "data: [DONE]\n\n"
            return
        try:
            # Clients (aider in particular) expect the role in the first chunk
            # and a final chunk carrying finish_reason.
            yield frame({"role": "assistant", "content": ""})
            for piece in stream_tokens(messages, params, None):
                yield frame({"content": piece})
            yield frame({}, "stop")
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("openai stream failed")
            yield frame({"content": f"\n[error: {exc}]"}, "stop")
            yield "data: [DONE]\n\n"
        finally:
            _model_lock.release()

    return Response(
        stream_with_context(openai_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Info / history / files
# ---------------------------------------------------------------------------

@app.route("/count_tokens", methods=["POST"])
def count_tokens_route():
    """Lets the UI show live context usage as you type."""
    payload = request.get_json(silent=True) or {}
    if "text" in payload:
        used = count_tokens(str(payload["text"] or ""))
    else:
        messages = build_messages(payload)
        used = count_tokens("".join(m["content"] for m in messages))
    reserved = max(1, _num(payload, "max_tokens", 512, int)) + RESERVE_TOKENS
    return jsonify(
        {
            "tokens": used,
            "limit": CONTEXT_SIZE,
            "reserved_for_reply": reserved,
            "available": max(0, CONTEXT_SIZE - used - reserved),
            "percent_used": round(100 * used / CONTEXT_SIZE, 1),
        }
    )


@app.route("/search", methods=["POST"])
def search_route():
    """Search without generating - useful for previewing what the model will see."""
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    if not query:
        return jsonify({"error": "query is required"}), 400
    try:
        results, provider = ai_extras.web_search(
            query, max(1, min(_num(payload, "limit", SEARCH_RESULTS, int), 10))
        )
        if payload.get("fetch_pages"):
            results = ai_extras.fetch_pages(results, SEARCH_CHARS_PER_PAGE)
        return jsonify({"query": query, "provider": provider, "results": results})
    except SearchError as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/capabilities")
def capabilities():
    """What the UI should offer, given how this server is configured."""
    providers = ai_extras.available_providers()
    return jsonify(
        {
            "modes": ["fast", "think", "search"],
            "thinking": {
                "supported": True,
                "on_directive": THINK_ON_DIRECTIVE,
                "off_directive": THINK_OFF_DIRECTIVE,
                "default_budget": DEFAULT_THINK_BUDGET,
            },
            "search": {
                "available": bool(providers),
                "providers": providers,
                "default_results": SEARCH_RESULTS,
                "max_results": MAX_SEARCH_RESULTS,
                "deep_search": True,
            },
            "context_size": CONTEXT_SIZE,
            "max_tokens_ceiling": CONTEXT_SIZE - 64,
            "sampling": ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "seed", "stop"],
            "uploads": {"text": True, "html": True, "docx": True, "pdf": _pdf_support()},
            "models": {"switchable": True, "count": len(_list_gguf()), "dir": str(MODEL_DIR)},
            "server_chats": True,
        }
    )


@app.route("/info")
def info():
    return jsonify(
        {
            "model": Path(MODEL_PATH).stem,
            "context_size": CONTEXT_SIZE,
            "threads": THREADS,
            "gpu_layers": GPU_LAYERS,
            "chat_template": "native" if USE_CHAT_API else "manual",
            "load_time": round(LOAD_TIME, 2),
            "search_providers": ai_extras.available_providers(),
            "status": "ready",
        }
    )


@app.route("/stats")
def stats():
    with _stats_lock:
        snap = dict(_stats)
    avg_tps = (
        round(snap["tokens_generated"] / snap["generation_seconds"], 1)
        if snap["generation_seconds"]
        else 0
    )
    return jsonify(
        {
            "status": "busy" if _model_lock.locked() else "healthy",
            "uptime_seconds": round(time.time() - _load_start, 1),
            "requests": snap["requests"],
            "tokens_generated": snap["tokens_generated"],
            "average_tokens_per_second": avg_tps,
            "active_sessions": len(_sessions),
        }
    )


@app.route("/history", methods=["GET", "DELETE"])
def manage_history():
    session_id = request.args.get("session_id", "default")
    if request.method == "DELETE":
        with _sessions_lock:
            _sessions.pop(session_id, None)
        return jsonify({"status": "cleared"})
    messages = _recall(session_id)
    return jsonify({"session_id": session_id, "messages": messages, "total": len(messages)})


@app.route("/presets")
def presets():
    return jsonify(
        {
            "creative": {"temperature": 1.1, "top_p": 0.95, "max_tokens": 768},
            "precise": {"temperature": 0.2, "top_p": 0.8, "max_tokens": 512},
            "balanced": {"temperature": 0.7, "top_p": 0.9, "max_tokens": 512},
            "story": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 1536},
            "code": {"temperature": 0.15, "top_p": 0.85, "max_tokens": 1024},
            "concise": {"temperature": 0.4, "top_p": 0.8, "max_tokens": 200},
        }
    )


@app.route("/save_chat", methods=["POST"])
def save_chat():
    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages") or _recall(payload.get("session_id", "default"))
    if not messages:
        return jsonify({"error": "Nothing to save"}), 400

    raw_name = payload.get("filename") or f"chat_{datetime.now():%Y%m%d_%H%M%S}.md"
    # Strip any directory component - the old version let "../../x.txt" through.
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).name)[:120]
    if not safe_name.endswith((".md", ".txt")):
        safe_name += ".md"

    CHATS_DIR.mkdir(exist_ok=True)
    lines = [
        "# Hearth chat",
        f"Saved: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Messages: {len(messages)}",
        "",
    ]
    for msg in messages:
        lines.append(f"## {msg.get('role', 'message').title()}\n\n{msg.get('content', '')}\n")

    path = CHATS_DIR / safe_name
    path.write_text("\n".join(lines), encoding="utf-8")
    return jsonify({"status": "saved", "filename": safe_name, "message_count": len(messages)})


@app.route("/list_chats")
def list_chats():
    if not CHATS_DIR.exists():
        return jsonify({"files": [], "count": 0})
    files = sorted(
        (p.name for p in CHATS_DIR.iterdir() if p.suffix in (".md", ".txt")), reverse=True
    )
    return jsonify({"files": files, "count": len(files)})


# ============================================================================
# v4: MODEL LIBRARY, DOCUMENT EXTRACTION, SERVER-SIDE CHAT STORE
# ============================================================================

MODEL_DIR = Path(os.getenv("NEMO_MODEL_DIR", str(Path(MODEL_PATH).parent)))
JSON_CHATS_DIR = CHATS_DIR / "json"
MAX_UPLOAD_BYTES = int(os.getenv("NEMO_MAX_UPLOAD", str(16 * 1024 * 1024)))
MAX_EXTRACT_CHARS = int(os.getenv("NEMO_MAX_EXTRACT_CHARS", "200000"))

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + (1 << 20)

# The active model is swappable at runtime, so everything about it lives here
# rather than in module constants the routes closed over at import time.
_model_meta = {"path": str(Path(MODEL_PATH).resolve()), "load_time": LOAD_TIME}
_model_swap_lock = threading.Lock()


class ExtractError(RuntimeError):
    """Raised when an upload cannot be turned into text."""


def _pdf_support() -> bool:
    """Whether an uploaded PDF can be read (pypdf is optional)."""
    from importlib.util import find_spec

    return bool(find_spec("pypdf") or find_spec("PyPDF2"))


def _list_gguf() -> list[dict]:
    """Every .gguf under the model directory (one level of nesting)."""
    if not MODEL_DIR.exists():
        return []
    seen: dict[str, Path] = {}
    for pattern in ("*.gguf", "*/*.gguf"):
        for path in MODEL_DIR.glob(pattern):
            if path.is_file():
                seen[str(path.resolve())] = path
    active = _model_meta["path"]
    # A model loaded from outside MODEL_DIR should still show up as the active one.
    if active not in seen and Path(active).exists():
        seen[active] = Path(active)
    return sorted(
        (
            {
                "name": path.name,
                "path": resolved,
                "size_mb": round(path.stat().st_size / 1048576),
                "active": resolved == active,
            }
            for resolved, path in seen.items()
        ),
        key=lambda m: m["name"].lower(),
    )


@app.route("/models")
def models_route():
    return jsonify({"dir": str(MODEL_DIR), "models": _list_gguf()})


@app.route("/load_model", methods=["POST"])
def load_model_route():
    """
    Swap the loaded GGUF without restarting the server.

    llama_cpp holds native memory, so the old handle is dropped and the new one
    built while the generation lock is held - anything mid-flight finishes first,
    and nothing new can start until the swap is done.
    """
    global llm, MODEL_PATH, LOAD_TIME, SUPPORTED_PARAMS, USE_CHAT_API

    payload = request.get_json(silent=True) or {}
    raw = (payload.get("path") or "").strip()
    if not raw:
        return jsonify({"error": "No model path given"}), 400

    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = MODEL_DIR / target
    try:
        target = target.resolve()
    except OSError:
        return jsonify({"error": "Bad model path"}), 400

    # Only files that /models would have offered - no arbitrary path loading.
    allowed = {m["path"] for m in _list_gguf()}
    if str(target) not in allowed:
        return jsonify({"error": "That file is not in the model directory"}), 400
    if str(target) == _model_meta["path"]:
        return jsonify({"error": "That model is already loaded"}), 400

    if not _model_swap_lock.acquire(blocking=False):
        return jsonify({"error": "A model swap is already running"}), 409
    try:
        if not _model_lock.acquire(timeout=LOCK_TIMEOUT):
            return jsonify({"error": "The model is busy; try again in a moment"}), 503
        try:
            previous = llm
            kwargs = dict(_llama_kwargs)
            kwargs["model_path"] = str(target)
            start = time.time()
            try:
                fresh = Llama(**kwargs)
            except TypeError:
                kwargs.pop("flash_attn", None)
                fresh = Llama(**kwargs)
            except Exception as exc:  # noqa: BLE001
                return jsonify({"error": f"Could not load that model: {exc}"}), 500

            llm = fresh
            MODEL_PATH = str(target)
            LOAD_TIME = time.time() - start
            _model_meta.update(path=str(target), load_time=LOAD_TIME)
            try:
                previous.close()
            except Exception:  # noqa: BLE001 - older builds have no close()
                pass
            del previous
        finally:
            _model_lock.release()
    finally:
        _model_swap_lock.release()

    # These were probed against the old handle.
    SUPPORTED_PARAMS = _supported_params()
    USE_CHAT_API = _detect_chat_support()
    print(f"Model swapped to {target.name} in {LOAD_TIME:.2f}s")

    return jsonify(
        {
            "status": "loaded",
            "model": target.stem,
            "path": str(target),
            "load_time": round(LOAD_TIME, 2),
            "chat_template": "native" if USE_CHAT_API else "manual",
        }
    )


# --- document extraction ----------------------------------------------------

def _extract_pdf(data: bytes) -> str:
    try:
        import pypdf
    except ImportError:
        try:
            import PyPDF2 as pypdf  # type: ignore
        except ImportError:
            raise ExtractError("PDF support needs `pip install pypdf`") from None
    import io as _io

    reader = pypdf.PdfReader(_io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_docx(data: bytes) -> str:
    """Pull the paragraph text straight out of the OOXML - no dependency needed."""
    import io as _io
    import zipfile
    import xml.etree.ElementTree as ET

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    try:
        with zipfile.ZipFile(_io.BytesIO(data)) as zf:
            xml = zf.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError):
        raise ExtractError("That does not look like a .docx file") from None

    root = ET.fromstring(xml)
    lines = []
    for para in root.iter(f"{{{ns['w']}}}p"):
        text = "".join(node.text or "" for node in para.iter(f"{{{ns['w']}}}t"))
        lines.append(text)
    return "\n".join(lines)


def _looks_binary(data: bytes) -> bool:
    """
    A NUL byte, or a sample that is mostly unprintable, means this is not text.

    Without this a dropped PNG decodes cleanly as latin-1 and the model gets
    thousands of tokens of mojibake instead of an error.
    """
    sample = data[:4096]
    if b"\x00" in sample:
        return True
    printable = sum(1 for b in sample if 32 <= b < 127 or b in (9, 10, 13))
    return bool(sample) and printable / len(sample) < 0.75


def _decode_text(data: bytes) -> str:
    # UTF-16 is only tried on a BOM: any even-length byte string "decodes" as
    # UTF-16LE, which would turn a Windows-1252 file into CJK mojibake.
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


@app.route("/extract", methods=["POST"])
def extract_route():
    """Turn an uploaded document into plain text the model can read."""
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "No file uploaded"}), 400

    name = Path(upload.filename or "upload").name
    data = upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return jsonify({"error": f"File is larger than {MAX_UPLOAD_BYTES // 1048576} MB"}), 413
    if not data:
        return jsonify({"error": "That file is empty"}), 400

    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".pdf" or data[:5] == b"%PDF-":
            kind, text = "pdf", _extract_pdf(data)
        elif suffix in (".docx", ".dotx"):
            kind, text = "docx", _extract_docx(data)
        elif suffix in (".html", ".htm", ".xhtml"):
            kind, text = "html", ai_extras.extract_text(_decode_text(data))
        elif _looks_binary(data):
            raise ExtractError(
                f"{name} looks like a binary file. Attach text, code, HTML, DOCX or PDF."
            )
        else:
            kind, text = "text", _decode_text(data)
    except ExtractError as exc:
        return jsonify({"error": str(exc)}), 415
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Could not read {name}: {exc}"}), 400

    text = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\x00", "")).strip()
    if not text:
        return jsonify({"error": f"No readable text in {name}"}), 422

    truncated = len(text) > MAX_EXTRACT_CHARS
    if truncated:
        text = text[:MAX_EXTRACT_CHARS] + "\n…[truncated]"

    return jsonify(
        {
            "name": name,
            "kind": kind,
            "chars": len(text),
            "tokens": count_tokens(text),
            "truncated": truncated,
            "text": text,
        }
    )


# --- server-side chat store -------------------------------------------------

_CHAT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# normalize_messages() reduces a turn to role + content; a saved chat should keep
# the reasoning trace, its sources and the files that were attached to it.
_EXTRA_FIELDS = ("reasoning", "mode", "sources", "stats", "time", "attachments")


def _sanitize_messages(raw) -> list[dict]:
    out: list[dict] = []
    if not isinstance(raw, list):
        return out
    for msg in raw:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = _content_to_text(msg.get("content"))
        if role not in ("system", "user", "assistant"):
            continue
        if not content.strip() and not msg.get("attachments"):
            continue
        record = {"role": role, "content": content}
        for field in _EXTRA_FIELDS:
            if msg.get(field):
                record[field] = msg[field]
        out.append(record)
    return out


def _chat_file(chat_id: str) -> Path | None:
    if not _CHAT_ID_RE.match(chat_id or ""):
        return None
    return JSON_CHATS_DIR / f"{chat_id}.json"


@app.route("/server_chats", methods=["GET", "POST"])
def server_chats():
    """Durable, browser-independent chat storage next to ai_server.py."""
    if request.method == "GET":
        JSON_CHATS_DIR.mkdir(parents=True, exist_ok=True)
        out = []
        for path in JSON_CHATS_DIR.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            out.append(
                {
                    "id": path.stem,
                    "title": data.get("title") or path.stem,
                    "messages": len(data.get("messages") or []),
                    "updated": int(path.stat().st_mtime),
                    "size": path.stat().st_size,
                }
            )
        out.sort(key=lambda c: c["updated"], reverse=True)
        return jsonify({"chats": out, "dir": str(JSON_CHATS_DIR), "count": len(out)})

    payload = request.get_json(silent=True) or {}
    messages = _sanitize_messages(payload.get("messages"))
    if not messages:
        return jsonify({"error": "Nothing to save"}), 400

    chat_id = str(payload.get("id") or "").strip()
    if not _CHAT_ID_RE.match(chat_id):
        chat_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"

    record = {
        "id": chat_id,
        "title": str(payload.get("title") or "Untitled chat")[:120],
        "system_prompt": str(payload.get("system_prompt") or "")[:8000],
        "saved": datetime.now().isoformat(timespec="seconds"),
        "model": Path(MODEL_PATH).stem,
        "messages": messages,
    }

    JSON_CHATS_DIR.mkdir(parents=True, exist_ok=True)
    path = JSON_CHATS_DIR / f"{chat_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"status": "saved", "id": chat_id, "filename": f"json/{chat_id}.json"})


@app.route("/server_chats/<chat_id>", methods=["GET", "DELETE"])
def server_chat_detail(chat_id: str):
    path = _chat_file(chat_id)
    if path is None:
        return jsonify({"error": "Bad chat id"}), 400
    if not path.exists():
        return jsonify({"error": "No such chat"}), 404

    if request.method == "DELETE":
        path.unlink()
        return jsonify({"status": "deleted", "id": chat_id})

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({"error": f"Could not read that chat: {exc}"}), 500
    data["updated"] = int(path.stat().st_mtime)
    return jsonify(data)


# ============================================================================
# MAIN
# ============================================================================

def _browser_url() -> str:
    # 0.0.0.0 / :: are bind addresses, not something a browser can open.
    host = "127.0.0.1" if HOST in ("0.0.0.0", "::", "") else HOST
    return f"http://{host}:{PORT}"


def _open_browser():
    time.sleep(1.2)
    webbrowser.open(_browser_url())


if __name__ == "__main__":
    print("=" * 62)
    print("  Hearth - local model server")
    print("=" * 62)
    print(f"  UI            {_browser_url()}")
    print(f"  OpenAI API    {_browser_url()}/v1")
    _providers = ai_extras.available_providers()
    print(f"  Search        {', '.join(_providers) if _providers else 'none'}")
    if _providers == ["ddg_html"]:
        print("                (scraping fallback only - `pip install ddgs` is more reliable)")
    if CORS_ORIGINS == "*":
        print("  Browsers      any origin may call this server (NEMO_CORS_ORIGINS=*)")
    if ai_extras.ALLOW_PRIVATE_FETCH:
        print("  Fetching      private addresses allowed (NEMO_ALLOW_PRIVATE_FETCH=1)")
    if HOST not in ("127.0.0.1", "localhost", "::1"):
        print(f"  WARNING       bound to {HOST} - this server has no authentication,")
        print("                anyone who can reach the port can use the model")
    if GPU_LAYERS == 0:
        print("  Running on CPU. If llama-cpp-python is built with CUDA,")
        print("  set NEMO_GPU_LAYERS=-1 to offload everything to the RTX 3060.")
    print("  Ctrl+C to stop")
    print("=" * 62 + "\n")

    if OPEN_BROWSER:
        threading.Thread(target=_open_browser, daemon=True).start()

    app.run(host=HOST, port=PORT, debug=False, threaded=True)
