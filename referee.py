"""
Claude as referee: solves each auto-checked question independently so the arena can
confirm, correct or drop the question master's reference.

Needs the Anthropic SDK (Python >= 3.10, installed in .venv) and credentials:
`ant auth login` (browser sign-in) or the ANTHROPIC_API_KEY environment variable.
Only the questions are sent to Anthropic — never the local models' answers.
"""
import threading
import time

# Referee models the page offers. Prices: USD per million tokens (input, output).
MODELS = {
    "claude-opus-5-5": {"label": "Claude Opus 5.5", "in": 4.00, "out": 20.00,
                        "hint": "most reliable", "fallbacks": "default"},
    # Sonnet 5.6 always thinks (adaptive, default effort medium; we send high): thinking counts toward max_tokens
    "claude-sonnet-5-6": {"label": "Claude Sonnet 5.6", "in": 2.00, "out": 10.00,
                          "hint": "newest Sonnet, same price as 5.5", "fallbacks": "default"},
    "claude-sonnet-5-5": {"label": "Claude Sonnet 5.5", "in": 2.00, "out": 10.00,
                          "hint": "about half the cost", "fallbacks": "default"},
    # Haiku 5.5 has no server-side fallback on refusals, so none is requested for it
    "claude-haiku-5-5": {"label": "Claude Haiku 5.5", "in": 0.10, "out": 0.50,
                         "hint": "about 40x cheaper, less reliable on hard reasoning", "fallbacks": None},
}
MODEL = "claude-opus-5-5"                    # default

SYSTEM = (
    "You are the referee of a benchmark in which small local AI models answer questions. "
    "Solve the question below yourself, independently and carefully, and double-check the result. "
    "End your reply with a last line of the form 'FINAL ANSWER: <answer>' — just the number when the "
    "answer is a number (digits, no units). For coding questions, put the complete Python code in a single "
    "```python block, with no input() calls or example runs."
)

try:
    import anthropic
    SDK_ERROR = None
except Exception as e:                       # e.g. running on the system Python 3.9
    anthropic = None
    SDK_ERROR = "Anthropic SDK not installed for this Python (%s). Start the arena with .venv/bin/python." % e


def model_or_default(model):
    return model if model in MODELS else MODEL


def catalog():
    return [{"id": k, **{x: v[x] for x in ("label", "in", "out", "hint")}} for k, v in MODELS.items()]


class Referee:
    def __init__(self):
        self._client = None
        self._status = {}                        # model -> (status, timestamp)
        self._lock = threading.Lock()

    def _get_client(self):
        if anthropic is None:
            raise RuntimeError(SDK_ERROR)
        if self._client is None:
            self._client = anthropic.Anthropic(max_retries=3, timeout=600)
        return self._client

    def status(self, model=None, refresh=False):
        """{"available": bool, "model": ..., "message": ...} — cached for a minute per model.
        Uses the free Models endpoint, so checking costs nothing."""
        model = model_or_default(model)
        with self._lock:
            cached = self._status.get(model)
            if cached and not refresh and time.time() - cached[1] < 60:
                return cached[0]
            st = {"available": False, "model": model, "message": "", "models": catalog()}
            try:
                m = self._get_client().models.retrieve(model)
                st["available"] = True
                st["message"] = "signed in (%s) — API credits are checked on the first real call" % \
                    getattr(m, "display_name", model)
            except Exception as e:
                st["message"] = describe_error(e, model)
                self._client = None                # re-read credentials next time (e.g. after `ant auth login`)
            self._status[model] = (st, time.time())
            return st

    def solve(self, question, model=None):
        """Returns (text or None, info). info has tokens, cost and any error/refusal."""
        model = model_or_default(model)
        spec = MODELS[model]
        info = {"model": model, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "error": None}
        kwargs = dict(model=model, max_tokens=16000, system=SYSTEM,
                      messages=[{"role": "user", "content": question}],
                      output_config={"effort": "high"})
        t0 = time.time()
        try:
            if spec["fallbacks"]:
                # if the model declines, the API re-runs the request on a fallback model in the same call
                resp = self._get_client().beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks=spec["fallbacks"], **kwargs)
            else:
                resp = self._get_client().messages.create(**kwargs)
        except Exception as e:
            info["error"] = describe_error(e, model)
            info["fatal"] = is_fatal(e)
            with self._lock:                       # force a fresh status check and credential lookup
                self._status.pop(model, None)
                self._client = None
            return None, info
        info["seconds"] = round(time.time() - t0, 1)
        u = resp.usage
        tin = (u.input_tokens or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0) \
            + (getattr(u, "cache_read_input_tokens", 0) or 0)
        info["input_tokens"], info["output_tokens"] = tin, u.output_tokens or 0
        # priced at the chosen model's rates (a rare refusal fallback is billed at the fallback model's rates)
        info["cost_usd"] = round((tin * spec["in"] + info["output_tokens"] * spec["out"]) / 1e6, 5)
        info["served_by"] = resp.model
        if resp.stop_reason == "refusal":
            info["error"] = "Claude declined this question"
            return None, info
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        if resp.stop_reason == "max_tokens":
            info["error"] = "reply cut off (max_tokens)"
        return text or None, info


def is_fatal(e):
    """Errors that will repeat on every call of this run (credentials, credits, access)."""
    if anthropic is None:
        return True
    if isinstance(e, getattr(anthropic, "CredentialsError", ())) or \
            (isinstance(e, TypeError) and "authentication method" in str(e)):
        return True
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError)):
        return True
    if isinstance(e, anthropic.APIStatusError) and "credit balance" in str(getattr(e, "message", e)).lower():
        return True
    return False


def describe_error(e, model=MODEL):
    if anthropic is None:
        return str(e)
    if isinstance(e, getattr(anthropic, "CredentialsError", ())) or \
            (isinstance(e, TypeError) and "authentication method" in str(e)):
        return "no Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY, then click 'check again'"
    if isinstance(e, anthropic.AuthenticationError):
        return "Anthropic credentials rejected or expired: sign in again (`ant auth login`) or check ANTHROPIC_API_KEY"
    if isinstance(e, anthropic.PermissionDeniedError):
        return "this Anthropic account cannot use %s" % model
    if isinstance(e, anthropic.NotFoundError):
        return "model %s not found for this account" % model
    if isinstance(e, anthropic.RateLimitError):
        return "Anthropic rate limit reached — try again later"
    if isinstance(e, anthropic.APIStatusError):
        msg = getattr(e, "message", str(e))
        if "credit balance" in msg.lower():
            return ("the Anthropic organization you signed in with has no API credits: add some under Billing "
                    "in the Claude Console (nothing was charged)")
        return "Anthropic API error %s: %s" % (e.status_code, msg[:200])
    if isinstance(e, anthropic.APIConnectionError):
        return "cannot reach the Anthropic API (network)"
    return "%s: %s" % (type(e).__name__, str(e)[:200])


REFEREE = Referee()
