"""
Models available to download from the Ollama library (ollama.com/library), and pulls into the
local Ollama with progress.

Ollama has no official API for its catalog, so the public library page is parsed; the result
is cached for 6 hours, and the arena keeps working if the page can't be read. Downloads go
through the local Ollama's own POST /api/pull.
"""
import html
import json
import re
import threading
import time
import urllib.request

LIBRARY_URL = "https://ollama.com/library"
_lock = threading.Lock()
_cache = {"t": 0.0, "data": None, "error": None}
SIZE_RE = re.compile(r"^(?:\d+x)?\d+(?:\.\d+)?[bmBM]$|^e\d+b$")
PULLS = {}            # name -> {"status", "completed", "total", "error", "done", "started"}


def _parse(page):
    out = []
    chunks = page.split('<a href="/library/')[1:]
    for c in chunks:
        name = c.split('"', 1)[0]
        if not name or "/" in name or name in {o["name"] for o in out}:
            continue
        body = c.split("</a>", 1)[0]
        desc = re.search(r'<p class="max-w-lg[^"]*">(.*?)</p>', body, re.S)
        tags = [html.unescape(t).strip() for t in
                re.findall(r'<span\s+class="inline-flex items-center rounded-md[^"]*"[^>]*>\s*([^<]+?)\s*</span>', body)]
        sizes = [t for t in tags if SIZE_RE.match(t)]
        caps = [t for t in tags if t not in sizes]
        pulls = re.search(r'<span\s*>([\d.,]+[KMB]?)</span>\s*<span[^>]*>\s*&nbsp;Pulls', body)
        updated = re.search(r'title="([A-Z][a-z]{2} \d{1,2}, \d{4})', body)
        out.append({"name": name,
                    "description": re.sub(r"\s+", " ", html.unescape(desc.group(1))).strip() if desc else "",
                    "sizes": sizes, "capabilities": caps,
                    "pulls": pulls.group(1) if pulls else "",
                    "updated": updated.group(1) if updated else ""})
    return out


def catalog(refresh=False):
    with _lock:
        if _cache["data"] is not None and not refresh and time.time() - _cache["t"] < 6 * 3600:
            return {"models": _cache["data"], "error": None, "cached_at": _cache["t"]}
    try:
        req = urllib.request.Request(LIBRARY_URL, headers={"User-Agent": "ai-arena (local model benchmark)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = _parse(r.read().decode("utf-8", "replace"))
        if not data:
            raise RuntimeError("the library page format was not recognised")
        with _lock:
            _cache.update(t=time.time(), data=data, error=None)
        return {"models": data, "error": None, "cached_at": _cache["t"]}
    except Exception as e:
        with _lock:
            stale = _cache["data"]
        return {"models": stale or [], "error": "could not read ollama.com/library: %s" % e, "cached_at": _cache["t"]}


def start_pull(ollama, name):
    """Pull a model into the local Ollama in the background; progress goes to PULLS[name]."""
    name = name.strip()
    if not re.match(r"^[a-z0-9][a-z0-9._-]*(?::[A-Za-z0-9._-]+)?$", name):
        raise ValueError("invalid model name")
    with _lock:
        if name in PULLS and not PULLS[name]["done"]:
            return
        PULLS[name] = {"status": "starting", "completed": 0, "total": 0, "error": None, "done": False,
                       "started": time.time()}
    threading.Thread(target=_pull, args=(ollama, name), daemon=True).start()


def _pull(ollama, name):
    st = PULLS[name]
    try:
        req = urllib.request.Request(ollama + "/api/pull", data=json.dumps({"model": name, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.strip():
                    continue
                msg = json.loads(line)
                with _lock:
                    if msg.get("error"):
                        st["error"] = msg["error"]
                        break
                    st["status"] = msg.get("status", st["status"])
                    if msg.get("total"):
                        st["total"], st["completed"] = msg["total"], msg.get("completed", 0)
        with _lock:
            if not st["error"] and st["status"] != "success":
                st["error"] = "download ended early (%s)" % st["status"]
    except urllib.error.HTTPError as e:
        try:
            st["error"] = json.loads(e.read()).get("error", str(e))
        except Exception:
            st["error"] = str(e)
    except Exception as e:
        st["error"] = str(e)
    finally:
        with _lock:
            st["done"] = True


def pulls():
    with _lock:
        return json.loads(json.dumps(PULLS))
