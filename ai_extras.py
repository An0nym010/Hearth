"""
ai_extras.py - reasoning-stream parsing and web search for ai_server.py

Kept separate so ai_server.py stays readable. No hard dependencies beyond the
standard library; optional packages (ddgs, trafilatura) are used when present.
"""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import socket
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# ============================================================================
# REASONING STREAM SPLITTER
# ============================================================================

OPEN_TAGS = ("<think>", "<thinking>", "<reasoning>", "<|thinking|>")
CLOSE_TAGS = ("</think>", "</thinking>", "</reasoning>", "<|/thinking|>")
_MAX_TAG = max(len(t) for t in OPEN_TAGS + CLOSE_TAGS)


def _first_tag(text: str, tags: tuple[str, ...]) -> tuple[int, str]:
    best, best_tag = -1, ""
    for tag in tags:
        idx = text.find(tag)
        if idx != -1 and (best == -1 or idx < best):
            best, best_tag = idx, tag
    return best, best_tag


def _tail_could_start(text: str, tags: tuple[str, ...]) -> int:
    """How many trailing chars might be the beginning of one of `tags`."""
    longest = 0
    limit = min(len(text), _MAX_TAG)
    for size in range(1, limit + 1):
        tail = text[-size:]
        if any(tag.startswith(tail) and len(tag) > size for tag in tags):
            longest = size
    return longest


class ThinkSplitter:
    """
    Sorts streaming text into a 'thinking' channel and an 'answer' channel.

    Two things make this harder than a regex over the finished text:

      1. A tag can arrive split across deltas - '<', then 'think', then '>'.
         We hold back any trailing text that could still become a tag.
      2. Nemotron 3 prepends <think> inside the chat template, so the stream
         often starts *inside* a reasoning block with no opening tag at all.
         `assume_thinking` covers that; an explicit leading tag is also handled.
    """

    def __init__(self, assume_thinking: bool = False):
        self.in_thinking = assume_thinking
        self._buffer = ""
        self._checked_leading = False

    @property
    def _channel(self) -> str:
        return "thinking" if self.in_thinking else "answer"

    def _consume_leading_tag(self) -> bool:
        """Returns False if we need more text before deciding."""
        stripped = self._buffer.lstrip()
        pad = len(self._buffer) - len(stripped)
        for tag in OPEN_TAGS:
            if stripped.startswith(tag):
                self._buffer = self._buffer[pad + len(tag):]
                self.in_thinking = True
                self._checked_leading = True
                return True
        if any(tag.startswith(stripped) and len(tag) > len(stripped) for tag in OPEN_TAGS):
            return False  # still ambiguous, wait for more characters
        self._checked_leading = True
        return True

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Return [(channel, text), ...] for this delta. May return []."""
        self._buffer += delta
        out: list[tuple[str, str]] = []

        if not self._checked_leading and not self._consume_leading_tag():
            return out

        while True:
            tags = CLOSE_TAGS if self.in_thinking else OPEN_TAGS
            idx, tag = _first_tag(self._buffer, tags)
            if idx == -1:
                break
            if idx:
                out.append((self._channel, self._buffer[:idx]))
            self._buffer = self._buffer[idx + len(tag):]
            self.in_thinking = not self.in_thinking

        tags = CLOSE_TAGS if self.in_thinking else OPEN_TAGS
        hold = _tail_could_start(self._buffer, tags)
        emit = self._buffer[: len(self._buffer) - hold] if hold else self._buffer
        if emit:
            out.append((self._channel, emit))
            self._buffer = self._buffer[len(emit):]
        return out

    def flush(self) -> list[tuple[str, str]]:
        """Emit whatever is still held back once the stream ends."""
        if not self._buffer:
            return []
        out = [(self._channel, self._buffer)]
        self._buffer = ""
        return out


# ============================================================================
# WEB SEARCH
# ============================================================================

SEARCH_PROVIDER = os.getenv("NEMO_SEARCH_PROVIDER", "auto").lower()
SEARXNG_URL = os.getenv("NEMO_SEARXNG_URL", "").rstrip("/")
TAVILY_KEY = os.getenv("TAVILY_API_KEY", "")
BRAVE_KEY = os.getenv("BRAVE_API_KEY", "")
FETCH_TIMEOUT = float(os.getenv("NEMO_FETCH_TIMEOUT", "8"))
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"


class SearchError(RuntimeError):
    pass


TEXTUAL_TYPES = ("text/", "application/json", "application/xml", "application/xhtml")

# ---------------------------------------------------------------------------
# Where we are willing to send a request
#
# Page URLs come from search results, which are not ours and not the user's.
# Following one to http://192.168.1.1/... or http://169.254.169.254/ turns this
# server into a confused deputy: a page that ranks for a query the user happens
# to run gets to issue GETs against hosts only this machine can reach.
#
# Endpoints the *operator* configured (a self-hosted SearXNG on localhost, say)
# are a different matter, so they opt out of the check rather than the check
# being weakened for everyone.
#
# Known limit: the address is resolved for the check and resolved again by the
# connection, so a DNS-rebinding server can still slip through. Closing that
# needs the socket pinned to the checked IP; it is out of proportion to the
# threat here, and NEMO_ALLOW_PRIVATE_FETCH=1 turns the whole guard off for
# people who actually want their LAN readable.
# ---------------------------------------------------------------------------

ALLOW_PRIVATE_FETCH = os.getenv("NEMO_ALLOW_PRIVATE_FETCH", "0") == "1"


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    # `is_global` is the real test: the individual flags below miss whole ranges
    # that are still not somewhere a search result should send us - carrier-grade
    # NAT (100.64.0.0/10, which addresses ISP infrastructure), benchmarking
    # (198.18/15), TEST-NET and 240/4. The explicit flags stay as a fallback for
    # any Python build where is_global is missing or disagrees.
    if not getattr(ip, "is_global", True):
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _guard_url(url: str, allow_private: bool) -> None:
    """Raise SearchError unless `url` is an http(s) address we're happy to hit."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SearchError(f"refusing non-http url: {url[:60]}")
    if allow_private or ALLOW_PRIVATE_FETCH:
        return
    host = parsed.hostname
    if not host:
        raise SearchError(f"refusing url with no host: {url[:60]}")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise SearchError(f"cannot resolve {host}: {exc}") from exc

    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        # Any private answer disqualifies the host - a name that resolves to
        # both a public and a private address is the interesting attack.
        if _is_blocked_ip(ip):
            raise SearchError(f"refusing private address {ip} ({host})")


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-runs the address check on every hop.

    urlopen follows redirects on its own, so checking only the URL we were
    handed leaves 'https://public.example -> http://192.168.1.1/' wide open.

    Known limit: the name is resolved once here and again by the connection,
    so a hostile DNS server can answer differently the second time. Pinning the
    checked address would need a custom connection class; for fetching public
    search results the redirect check is the part that matters.
    """

    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _guard_url(newurl, self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(req: urllib.request.Request, timeout: float, allow_private: bool):
    opener = urllib.request.build_opener(_GuardedRedirectHandler(allow_private))
    return opener.open(req, timeout=timeout)


def _get(
    url: str,
    headers: dict | None = None,
    timeout: float = FETCH_TIMEOUT,
    allow_private: bool = False,
) -> str:
    _guard_url(url, allow_private)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with _open(req, timeout, allow_private) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype and not any(t in ctype for t in TEXTUAL_TYPES):
            raise SearchError(f"skipping {ctype.split(';')[0]}")
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read(2_000_000).decode(charset, errors="replace")


def _post_json(
    url: str, payload: dict, headers: dict | None = None, allow_private: bool = False
) -> dict:
    _guard_url(url, allow_private)
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", **(headers or {})},
    )
    with _open(req, FETCH_TIMEOUT, allow_private) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


# --- providers --------------------------------------------------------------

def _search_ddgs(query: str, limit: int) -> list[dict]:
    """
    duckduckgo-search was frozen in July 2025 and renamed to ddgs; the old
    package no longer receives anti-bot fixes. Prefer ddgs, accept either.
    """
    DDGS = None
    try:
        from ddgs import DDGS  # type: ignore
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore
        except ImportError:
            raise SearchError("Install `pip install ddgs` for DuckDuckGo search")
    rows = DDGS().text(query, max_results=limit)
    return [
        {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
        for r in rows
        if r.get("href")
    ]


_DDG_ROW_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'.*?class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
    re.S,
)


def _search_ddg_html(query: str, limit: int) -> list[dict]:
    """
    Last-resort scrape of the no-JS endpoint. Fragile by nature.

    One page holds roughly 25-30 hits, so anything above that needs the `s`
    offset parameter; without it a request for 40 results silently returned 25.
    """
    results: list[dict] = []
    seen: set[str] = set()
    # Only ask for a second page when the first came back full - DuckDuckGo
    # throttles this endpoint quickly, and a wasted request costs the next one.
    for page in range(2):
        url = (
            "https://html.duckduckgo.com/html/?q="
            + urllib.parse.quote_plus(query)
            + (f"&s={page * 30}" if page else "")
        )
        try:
            body = _get(url)
        except Exception:                       # noqa: BLE001 - keep whatever we already have
            break
        before = len(results)
        for match in _DDG_ROW_RE.finditer(body):
            href = html.unescape(match.group("href"))
            if "uddg=" in href:  # unwrap the redirect
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                href = qs.get("uddg", [href])[0]
            if href in seen:
                continue
            seen.add(href)
            results.append(
                {
                    "title": _strip_tags(match.group("title")),
                    "url": href,
                    "snippet": _strip_tags(match.group("snippet")),
                }
            )
            if len(results) >= limit:
                return results
        if len(results) - before < 20:          # short page: there is no page after it
            break
    if not results:
        raise SearchError("DuckDuckGo returned no parseable results")
    return results


def _search_searxng(query: str, limit: int) -> list[dict]:
    if not SEARXNG_URL:
        raise SearchError("NEMO_SEARXNG_URL is not set")
    url = f"{SEARXNG_URL}/search?q={urllib.parse.quote_plus(query)}&format=json"
    # The operator pointed us here deliberately; a self-hosted instance on
    # localhost or the LAN is the normal case, so it skips the address check.
    data = json.loads(_get(url, allow_private=True))
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
        for r in data.get("results", [])[:limit]
    ]


def _search_tavily(query: str, limit: int) -> list[dict]:
    if not TAVILY_KEY:
        raise SearchError("TAVILY_API_KEY is not set")
    data = _post_json(
        "https://api.tavily.com/search",
        {"api_key": TAVILY_KEY, "query": query, "max_results": limit, "include_answer": False},
    )
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
        for r in data.get("results", [])
    ]


def _search_brave(query: str, limit: int) -> list[dict]:
    if not BRAVE_KEY:
        raise SearchError("BRAVE_API_KEY is not set")
    url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote_plus(query)}&count={limit}"
    data = json.loads(_get(url, {"X-Subscription-Token": BRAVE_KEY, "Accept": "application/json"}))
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")}
        for r in data.get("web", {}).get("results", [])
    ]


PROVIDERS = {
    "ddgs": _search_ddgs,
    "ddg_html": _search_ddg_html,
    "searxng": _search_searxng,
    "tavily": _search_tavily,
    "brave": _search_brave,
}


def available_providers() -> list[str]:
    names = []
    try:
        __import__("ddgs")
        names.append("ddgs")
    except ImportError:
        try:
            __import__("duckduckgo_search")
            names.append("ddgs")
        except ImportError:
            pass
    if SEARXNG_URL:
        names.append("searxng")
    if TAVILY_KEY:
        names.append("tavily")
    if BRAVE_KEY:
        names.append("brave")
    names.append("ddg_html")
    return names


def web_search(query: str, limit: int = 5) -> tuple[list[dict], str]:
    """Try providers in order until one returns results. Returns (results, provider)."""
    order = [SEARCH_PROVIDER] if SEARCH_PROVIDER in PROVIDERS else available_providers()
    errors = []
    for name in order:
        try:
            results = PROVIDERS[name](query, limit)
            if results:
                return results[:limit], name
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")
    raise SearchError("; ".join(errors) or "no search provider available")


def _domain(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
    except ValueError:
        return url


def _canonical(url: str) -> str:
    """Same page under a different tracker or trailing slash is the same page."""
    try:
        parts = urllib.parse.urlsplit(url)
        keep = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parts.query)
            if not k.lower().startswith(("utm_", "fbclid", "gclid", "ref"))
        ]
        path = parts.path.rstrip("/") or "/"
        return urllib.parse.urlunsplit(
            (parts.scheme.lower(), parts.netloc.lower().removeprefix("www."), path,
             urllib.parse.urlencode(keep), "")
        )
    except ValueError:
        return url


def derive_queries(user_message: str, main_query: str, limit: int = 4) -> list[str]:
    """
    Fan one question out into a few searches, without spending a model call.

    Splitting on conjunctions catches the common "X and Y" or "A vs B" question,
    which one query answers badly and three answer well.
    """
    queries = [main_query]
    body = user_message.strip().replace("\n", " ")
    for piece in re.split(r"\s+(?:and|vs\.?|versus|or)\s+|[;?]\s*|,\s+(?=\w{4,})", body, flags=re.I):
        piece = piece.strip(" .,-")
        if len(piece.split()) >= 3 and piece.lower() not in (q.lower() for q in queries):
            queries.append(make_search_query(piece))
        if len(queries) >= limit:
            break
    return queries[:limit]


def multi_search(
    queries: list[str], limit: int, per_domain: int = 0
) -> tuple[list[dict], str, list[str]]:
    """
    Run several searches and merge them into one deduplicated result list.

    `per_domain` caps how many hits any single site may contribute, so a big
    result count actually means more *sites* rather than 30 pages of one wiki.
    """
    merged: list[dict] = []
    seen: set[str] = set()
    domains: dict[str, int] = {}
    provider_used = ""
    used: list[str] = []
    errors = []

    # Ask each query for the full limit; duplicates collapse in the merge.
    for query in queries:
        if len(merged) >= limit:
            break
        try:
            results, provider = web_search(query, limit)
        except SearchError as exc:
            errors.append(str(exc))
            continue
        provider_used = provider_used or provider
        used.append(query)
        for row in results:
            key = _canonical(row.get("url", ""))
            if not key or key in seen:
                continue
            host = _domain(row.get("url", ""))
            if per_domain and domains.get(host, 0) >= per_domain:
                continue
            seen.add(key)
            domains[host] = domains.get(host, 0) + 1
            row["query"] = query
            merged.append(row)
            if len(merged) >= limit:
                break

    if not merged:
        raise SearchError("; ".join(errors) or "no results")
    return merged, provider_used, used


# --- page text extraction ---------------------------------------------------

_SCRIPT_RE = re.compile(r"<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_RE = re.compile(r"\n{3,}")


def _strip_tags(fragment: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub("", fragment))).strip()


def extract_text(raw_html: str) -> str:
    try:
        import trafilatura  # type: ignore

        text = trafilatura.extract(raw_html, include_comments=False, include_tables=False)
        if text:
            return text
    except Exception:  # noqa: BLE001
        pass
    body = _SCRIPT_RE.sub(" ", raw_html)
    body = re.sub(r"</(p|div|li|h[1-6]|tr|br)>", "\n", body, flags=re.I)
    text = _TAG_RE.sub("", body)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text)
    return _BLANK_RE.sub("\n\n", text).strip()


def fetch_pages(results: list[dict], per_page_chars: int, workers: int = 4) -> list[dict]:
    """Download and extract readable text for each result, in parallel."""

    def one(result: dict) -> dict:
        try:
            # No socket.setdefaulttimeout here - it is process-global and would
            # leak out of this thread. _get already passes a per-request timeout.
            text = extract_text(_get(result["url"]))
            result["content"] = text[:per_page_chars]
            result["fetched"] = bool(text)
        except Exception as exc:  # noqa: BLE001
            result["content"] = result.get("snippet", "")
            result["fetched"] = False
            result["fetch_error"] = str(exc)[:120]
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, r): r for r in results}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:  # noqa: BLE001
                pass
    return results


def build_context_block(query: str, results: list[dict], total_char_cap: int = 24_000) -> str:
    """Numbered sources the model can cite as [1], [2].

    `total_char_cap` shares the budget evenly across sources so five long pages
    can't crowd out the user's actual question.
    """
    lines = [
        f'Web search results for "{query}", retrieved {datetime.now():%Y-%m-%d %H:%M}:',
        "",
    ]
    per_source = max(500, total_char_cap // max(1, len(results)))
    for i, r in enumerate(results, 1):
        body = (r.get("content") or r.get("snippet") or "").strip()[:per_source]
        lines.append(f"[{i}] {r.get('title', 'Untitled')} - {r.get('url', '')}")
        if body:
            lines.append(body)
        lines.append("")
    lines.append(
        "Answer using these results. Cite them inline as [1], [2] and so on. "
        "If they don't cover the question, say what's missing rather than guessing."
    )
    return "\n".join(lines)


def make_search_query(user_message: str, max_len: int = 220) -> str:
    """Cheap query derivation - no extra model call, so no latency cost."""
    text = user_message.strip().strip("?.!").replace("\n", " ")
    text = re.sub(
        r"^(can you |could you |please |i want to know |tell me |what is |whats |what's "
        r"|who is |how do i |how to |explain )",
        "",
        text,
        flags=re.I,
    )
    return text[:max_len].strip() or user_message[:max_len]
