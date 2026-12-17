"""
Automatic answer checks — objective scores that don't depend on LLM judges.

* number: the question has a single numeric answer; we extract the answerer's final
  number and compare it with the question master's expected value.
* code:   the question asks for a Python function; the question master supplies assert
  tests and a reference solution. Tests the reference fails are discarded. Each answer's
  code runs in a macOS sandbox (no network, no file writes outside a temp folder).
"""
import ast
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

SANDBOX = "/usr/bin/sandbox-exec" if os.path.exists("/usr/bin/sandbox-exec") else None
PY = sys.executable or "/usr/bin/python3"
CODE_TIMEOUT = 20          # seconds for a whole test run
TEST_TIMEOUT = 4           # seconds per assert


# --------------------------------------------------------------------------- numbers

FINAL_RE = re.compile(r"final\s*answer\s*[:：\-]?\s*(.+)", re.I)
NUM_RE = re.compile(r"[-−]?\d[\d,\s]*(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*/\s*[-−]?\d+(?:\.\d+)?)?|[-−]?\.\d+")


def _clean(s):
    s = s.replace("−", "-").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\,", "").replace("**", "")
    s = re.sub(r"\((-?[\d.]+)\)/\((-?[\d.]+)\)", r"\1/\2", s)
    return s


_FUNCS = {"sqrt": math.sqrt, "ln": math.log, "log": math.log10, "exp": math.exp,
          "sin": math.sin, "cos": math.cos, "tan": math.tan}
_CONSTS = {"pi": math.pi, "e": math.e}


def _safe_eval(expr):
    """Evaluate a small arithmetic expression (numbers, + - * / ^, pi, e, sqrt...) without exec."""
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in _CONSTS:
            return _CONSTS[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise ValueError("exponent too large")
            return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b,
                    ast.Div: a / b if b else float("nan"), ast.Pow: a ** b if isinstance(n.op, ast.Pow) else 0}[type(n.op)]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and len(n.args) == 1:
            return _FUNCS[n.func.id](ev(n.args[0]))
        raise ValueError("unsupported")
    v = ev(tree)
    if isinstance(v, complex) or v != v:
        raise ValueError("not a real number")
    return v


def symbolic_number(s):
    """'\\(\\frac{\\pi}{2}\\)', 'π', '2√3', 'e^2' → float, or None when it isn't a pure expression."""
    t = str(s).strip().rstrip(".")
    t = re.sub(r"\\[()\[\]]", "", t).replace("$", "")
    t = t.replace("\\pi", " pi ").replace("π", " pi ").replace("\\cdot", "*").replace("×", "*").replace("−", "-")
    t = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
    t = re.sub(r"√\s*\(?([\w.]+)\)?", r"sqrt(\1)", t)
    t = t.replace("\\ln", "ln").replace("\\log", "log").replace("\\exp", "exp").replace("{", "(").replace("}", ")")
    t = t.replace("^", "**").replace("\\", "")
    t = re.sub(r"^\s*[a-zA-Z]\w*\s*=\s*", "", t)          # "x = ..." → "..."
    t = re.sub(r"(\d)\s*(pi|e\b|sqrt|\()", r"\1*\2", t)    # implicit multiplication: 2pi, 3(…)
    t = re.sub(r"(\))\s*(\(|pi|sqrt|\d)", r"\1*\2", t)
    t = re.sub(r"\bpi\s*(\(|sqrt|\d)", r"pi*\1", t)
    if not re.search(r"pi|sqrt|\be\b|ln|log|exp|sin|cos|tan|\*\*|/", t):
        return None                                       # plain numbers go through the faster path
    try:
        return _safe_eval(t.strip())
    except Exception:
        return None


def to_number(s):
    """Parse '1,234.5', '-2/3', '3.5e-2', '45%', 'π/2', '2\\sqrt{3}' → float (None if no number)."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    sym = symbolic_number(s)
    if sym is not None:
        return sym
    s = _clean(str(s))
    m = NUM_RE.search(s)
    if not m:
        return None
    tok = m.group(0)
    tok = re.sub(r"(?<=\d)[,\s](?=\d{3}\b)", "", tok).replace(" ", "").replace(",", "")
    try:
        if "/" in tok:
            a, b = tok.split("/", 1)
            return float(a) / float(b)
        return float(tok)
    except (ValueError, ZeroDivisionError):
        return None


def final_segment(text):
    """The part of an answer that holds the final answer."""
    m = None
    for m in FINAL_RE.finditer(text):
        pass
    if m:
        return m.group(1).strip().splitlines()[0]
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        return boxed[-1]
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _decimals(x):
    t = repr(float(x))
    if "e" in t or "E" in t:
        return None
    frac = t.split(".")[1] if "." in t else ""
    return 0 if frac == "0" else len(frac)


def _sig_digits(x):
    t = repr(abs(float(x)))
    if "e" in t or "E" in t:
        return 0
    digits = t.replace(".", "").lstrip("0")
    if t.endswith(".0"):
        digits = digits[:-1].rstrip("0") or digits[:-1]
    return len(digits)


def close(a, b):
    """Equal, or equal once the more precise value is rounded to the precision of the other
    (9.80665 or 9.8 vs 9.81 -> compared at the shorter one's decimals, if it has 2+ significant
    digits: 9.8 == round(9.81, 1)). Integers must match exactly."""
    if math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-6) or (abs(b) >= 1 and round(a, 2) == round(b, 2)):
        return True
    da, db = _decimals(a), _decimals(b)
    if da is None or db is None or da == db:
        return False
    short, long_, d = (a, b, da) if da < db else (b, a, db)
    if d == 0 or _sig_digits(short) < 2:
        return False
    return math.isclose(round(long_, d), short, abs_tol=10 ** -(d + 3))


def check_number(expected, text):
    seg = final_segment(text)
    got = to_number(seg)
    passed = got is not None and close(got, expected)
    return {"type": "number", "passed": int(passed), "total": 1, "score": 10.0 if passed else 0.0,
            "got": None if got is None else round(got, 6), "got_text": seg[:120]}


# --------------------------------------------------------------------------- code

CODE_BLOCK_RE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.S)


def extract_code(text):
    """Keep only definitions (imports, functions, classes, constants) from the answer's code,
    so example calls, prints and input() at top level don't run."""
    blocks = CODE_BLOCK_RE.findall(text) or [text]
    kept = []
    for b in blocks:
        try:
            tree = ast.parse(b)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Assign, ast.AnnAssign)):
                seg = ast.get_source_segment(b, node)
                if seg:
                    kept.append(seg)
    return "\n\n".join(kept)


RUNNER = r'''
import json, signal, sys
CODE = json.loads(sys.argv[1]); TESTS = json.loads(sys.argv[2]); PER = float(sys.argv[3])
class TO(Exception): pass
def _alarm(*a): raise TO()
signal.signal(signal.SIGALRM, _alarm)
ns = {"__name__": "solution"}
res = []
try:
    signal.setitimer(signal.ITIMER_REAL, PER)
    exec(compile(CODE, "solution", "exec"), ns)
    signal.setitimer(signal.ITIMER_REAL, 0)
    load_err = None
except BaseException as e:
    signal.setitimer(signal.ITIMER_REAL, 0)
    load_err = "%s: %s" % (type(e).__name__, str(e)[:150])
for t in TESTS:
    if load_err:
        res.append([0, "code did not load: " + load_err]); continue
    try:
        signal.setitimer(signal.ITIMER_REAL, PER)
        exec(t, dict(ns))
        signal.setitimer(signal.ITIMER_REAL, 0)
        res.append([1, ""])
    except TO:
        res.append([0, "timeout"])
    except AssertionError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        res.append([0, "assertion failed"])
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        res.append([0, "%s: %s" % (type(e).__name__, str(e)[:150])])
sys.stdout.write("@@RESULT@@" + json.dumps(res))
'''


def run_tests(code, tests):
    """Run assert statements against code in a sandboxed subprocess → list of [passed, error]."""
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="arena-"))
    try:
        runner = os.path.join(tmp, "runner.py")
        with open(runner, "w") as f:
            f.write(RUNNER)
        cmd = [PY, "-I", "-B", runner, json.dumps(code), json.dumps(tests), str(TEST_TIMEOUT)]
        if SANDBOX:
            profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
                       '(allow file-write* (subpath "%s"))(allow file-write* (literal "/dev/null"))' % tmp)
            cmd = [SANDBOX, "-p", profile] + cmd
        try:
            p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=CODE_TIMEOUT,
                               env={"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp})
        except subprocess.TimeoutExpired:
            return [[0, "timeout (whole run)"] for _ in tests]
        out = p.stdout
        if "@@RESULT@@" in out:
            return json.loads(out.split("@@RESULT@@", 1)[1])
        err = (p.stderr or "no output").strip().splitlines()[-1:] or ["crashed"]
        return [[0, "crashed: " + err[0][:150]] for _ in tests]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def clean_tests(tests):
    out = []
    for t in tests or []:
        t = str(t).strip()
        if not t:
            continue
        if not t.startswith("assert"):
            t = "assert " + t
        try:
            ast.parse(t)
        except SyntaxError:
            continue
        out.append(t)
    return out[:10]


def check_code(check, text):
    tests = check.get("tests") or []
    code = extract_code(text)
    if not code.strip():
        return {"type": "code", "passed": 0, "total": len(tests), "score": 0.0,
                "details": [[0, "no Python code found in the answer"]] * len(tests)}
    res = run_tests(code, tests)
    passed = sum(r[0] for r in res)
    return {"type": "code", "passed": passed, "total": len(tests),
            "score": round(10.0 * passed / max(1, len(tests)), 2), "details": res}


# --------------------------------------------------------------------------- question set-up

def build_check(raw, run_code=True):
    """From the question master's JSON, build a validated check (or None)."""
    kind = str(raw.get("check") or "").lower()
    if kind == "number" or (not kind and raw.get("expected_number") is not None):
        exp = to_number(raw.get("expected_number"))
        if exp is None:
            exp = to_number(raw.get("reference_answer"))
        if exp is None:
            return None
        return {"type": "number", "expected": exp, "valid": True, "note": ""}
    if kind == "code" or raw.get("tests"):
        fn = str(raw.get("function_name") or "").strip()
        tests = clean_tests(raw.get("tests"))
        ref = str(raw.get("reference_solution") or "")
        chk = {"type": "code", "function_name": fn, "tests_proposed": tests, "tests": [],
               "reference_solution": ref, "valid": False, "note": ""}
        if not tests:
            chk["note"] = "no usable tests were provided"
            return chk
        if not run_code:
            chk["note"] = "code tests are turned off for this run"
            return chk
        ref_code = extract_code(ref if "```" in ref else "```python\n%s\n```" % ref)
        if not ref_code:
            chk["note"] = "no reference solution to validate the tests"
            return chk
        res = run_tests(ref_code, tests)
        good = [t for t, r in zip(tests, res) if r[0]]
        chk["tests"] = good
        chk["valid"] = len(good) >= 2
        dropped = len(tests) - len(good)
        chk["note"] = ("%d of %d tests dropped: the reference solution fails them" % (dropped, len(tests))
                       if dropped else "")
        if not chk["valid"]:
            chk["note"] = "fewer than 2 tests pass on the author's own solution — check disabled"
        return chk
    return None


def run_check(check, text):
    if not check or not check.get("valid"):
        return None
    if check["type"] == "number":
        return check_number(check["expected"], text)
    if check["type"] == "code":
        return check_code(check, text)
    if check["type"] in ("instructions", "trap"):
        import builtin                         # built-in tests (instruction following, hallucination traps)
        return (builtin.check_instructions if check["type"] == "instructions" else builtin.check_trap)(check, text)
    return None
