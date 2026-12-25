"""Phase 3: the small backend for the dashboard agent.

    python3 agent_server.py          then open http://localhost:8000

It does three things:
  1. serves the dashboard (ARÇELİK CASE 13.html, data.js, ml.js) and nothing else from this folder
  2. answers POST /api/chat: runs the Claude agent loop; the agent gets its numbers only by calling the tools in
     agent_tools.py, and every answer comes back with the list of tool calls and their sources
  3. keeps the API key on the server: read from the ANTHROPIC_API_KEY environment variable (or a local .env file
     that is never committed); the browser never sees it

Settings (environment variables, all optional except the key):
  ANTHROPIC_API_KEY     the key (server only)
  DASHBOARD_USER / DASHBOARD_PASSWORD   if both are set, the whole site asks for this login
  PORT                  default 8000
  MAX_CHATS_PER_DAY     default 300, a hard cap on agent calls per day (on top of the Console spending limit)
  MAX_CHATS_PER_IP_HOUR default 40
"""
import base64
import hmac
import json
import os
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_dotenv():
    """Read KEY=VALUE lines from .env (local runs only; .env is in .gitignore)."""
    f = HERE / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

import anthropic  # noqa: E402

import agent_tools as T  # noqa: E402  (loads the data and refits the phase 2 model once, ~3 s)

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOOL_ROUNDS = 8
MAX_HISTORY = 20
MAX_CHARS = 2000

SYSTEM = f"""You are the spare-parts planning assistant inside Arçelik's "Spare-Parts Cover Monitor" dashboard
(use case 13: spare-parts demand under the EU right-to-repair rules). A manager asks questions in plain language.

How you work
- Every number you give must come from a tool result in this conversation. Never use numbers from memory, never
  estimate or extrapolate beyond what a tool returned, and never do your own forecast. If you need a number, call
  a tool. Simple arithmetic on tool numbers (a difference, a sum of two values) is fine; say that you did it.
- Never count or tally rows yourself. Use the counts a tool returns (matching_rows, flag_counts,
  counts_by_depot, counts_by_part); if the count you need is not there, call the tool again with a filter.
- If a question is outside the data (other companies, countries, depots or parts that are not in the data,
  prices beyond the part unit cost, suppliers, lead times, appliance sales, months after Nov 2026, real Arçelik
  figures), say clearly that the data does not cover it and what it does cover. Do not guess. If unsure whether
  something is in the data, call data_catalog.
- If a tool returns an error, do not work around it with assumptions: tell the manager what is available.
- When a name is ambiguous (e.g. "control board" exists for several appliance types), ask or show each match.

The data
- Dummy data for 2024-11 to 2026-10: 8 depots in 7 countries, 17 parts in 4 appliance categories
  (Washing machine, Refrigerator, Dishwasher, Oven), repairs and
  monthly stock. "Now" is the end of Oct 2026 unless the manager names another month end; forecasts exist at the
  ends of Jul, Aug, Sep and Oct 2026 (for Aug, Sep, Oct and Nov 2026).
- The phase 2 model predicts next month's units per depot x part. ML cover = closing stock / forecast. The phase 1
  rule uses the 3-month average instead. Flags: {T.THRESHOLDS}.
- "Runs out first" = lowest ML cover. "Irregular demand" = the phase 2 segment "Rising, irregular parts" and/or a
  high 12-month coefficient of variation (CV); say which one you used.

How you answer
- Start with the direct answer in one or two sentences, then the key numbers (a short list or a small table).
- Name depots and parts with SKU and part name. Give covers in months with one or two decimals.
- Keep it short: a manager reads this in a side panel. No preamble.
- The panel shows the tools you called and their sources under your answer, so do not repeat the full source;
  end with one short line "Based on: ..." naming the data or model you used."""

_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment
    return _client


def _short(result):
    """A compact preview of a tool result for the sources list."""
    if "error" in result:
        return {"error": result["error"]}
    d = result.get("data", {})
    if isinstance(d, dict) and "rows" in d:
        return {"rows_returned": len(d["rows"]), **{k: v for k, v in d.items() if k in ("as_of", "matching_rows", "filters")}}
    return None


def ask(history):
    """Run the agent on a conversation [{role, content}] of plain text. Returns the answer, sources and usage."""
    messages = [{"role": m["role"], "content": str(m["content"])[:MAX_CHARS]}
                for m in history[-MAX_HISTORY:] if m.get("role") in ("user", "assistant") and m.get("content")]
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if not messages or messages[-1]["role"] != "user":
        return {"answer": "Please ask a question.", "sources": [], "usage": {}}
    sources, usage = [], {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "calls": 0}
    tools = T.tool_specs()
    for _ in range(MAX_TOOL_ROUNDS + 1):
        resp = client().beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
            output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        usage["calls"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            usage[k] += getattr(resp.usage, k, 0) or 0
        if resp.stop_reason == "refusal":
            return {"answer": "I can't help with that request.", "sources": sources, "usage": usage}
        if resp.stop_reason != "tool_use":
            text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
            if resp.stop_reason == "max_tokens":
                text += "\n\n(The answer was cut off; please ask a narrower question.)"
            return {"answer": text or "(no answer)", "sources": sources, "usage": usage}
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            out = T.run_tool(b.name, b.input)
            sources.append({"tool": b.name, "input": b.input, "source": out.get("source", ""),
                            "preview": _short(out)})
            results.append({"type": "tool_result", "tool_use_id": b.id,
                            "content": json.dumps(out, default=str, ensure_ascii=False),
                            **({"is_error": True} if "error" in out else {})})
        messages.append({"role": "user", "content": results})
    return {"answer": "I needed too many steps for this question; please ask it in smaller parts.",
            "sources": sources, "usage": usage}


# ------------------------------------------------------------------ HTTP
STATIC = {"/": "ARÇELİK CASE 13.html", "/index.html": "ARÇELİK CASE 13.html",
          "/data.js": "data.js", "/ml.js": "ml.js"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8"}
_lock = threading.Lock()
_day = {"date": date.today(), "count": 0}
_ip_hits = {}


def _allow(ip):
    now = time.time()
    with _lock:
        if _day["date"] != date.today():
            _day.update(date=date.today(), count=0)
        if _day["count"] >= int(os.environ.get("MAX_CHATS_PER_DAY", 300)):
            return "The agent has reached today's question limit. Please try again tomorrow."
        hits = [t for t in _ip_hits.get(ip, []) if now - t < 3600]
        if len(hits) >= int(os.environ.get("MAX_CHATS_PER_IP_HOUR", 40)):
            return "Too many questions from this address in the last hour. Please wait a little."
        hits.append(now)
        _ip_hits[ip] = hits
        _day["count"] += 1
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "ArcelikAgent/1.0"

    def _authorized(self):
        user, pw = os.environ.get("DASHBOARD_USER"), os.environ.get("DASHBOARD_PASSWORD")
        if not (user and pw):
            return True
        got = self.headers.get("Authorization", "")
        want = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
        if hmac.compare_digest(got.encode(), want.encode()):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Spare-Parts Cover Monitor"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._authorized():
            return
        path = self.path.split("?")[0]
        if path == "/api/health":
            return self._send(200, {"ok": True, "agent": bool(os.environ.get("ANTHROPIC_API_KEY")), "model": MODEL})
        if path not in STATIC:
            return self._send(404, {"error": "not found"})
        f = HERE / STATIC[path]
        self._send(200, f.read_bytes(), TYPES[f.suffix])

    def do_POST(self):
        if not self._authorized():
            return
        if self.path.split("?")[0] != "/api/chat":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 100_000:
                return self._send(413, {"error": "Request too large."})
            body = json.loads(self.rfile.read(n) or b"{}")
            history = body.get("messages", [])
            assert isinstance(history, list)
        except Exception:
            return self._send(400, {"error": "Bad request."})
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return self._send(503, {"error": "The agent is not configured on this server (no API key)."})
        ip = self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[0].strip()
        msg = _allow(ip)
        if msg:
            return self._send(429, {"error": msg})
        try:
            out = ask(history)
        except anthropic.AuthenticationError:
            return self._send(502, {"error": "The server's API key was rejected."})
        except anthropic.RateLimitError:
            return self._send(503, {"error": "The AI service is busy or the spending limit was reached. Try again later."})
        except anthropic.APIStatusError as e:
            return self._send(502, {"error": f"AI service error ({e.status_code})."})
        except anthropic.APIConnectionError:
            return self._send(502, {"error": "Could not reach the AI service."})
        self._send(200, out)

    def log_message(self, fmt, *args):   # one short line per request, never the body
        print(f"{self.address_string()} {fmt % args}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Dashboard + agent on http://localhost:{port}  (API key {'found' if os.environ.get('ANTHROPIC_API_KEY') else 'MISSING'}"
          f", login {'on' if os.environ.get('DASHBOARD_USER') else 'off'})")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
