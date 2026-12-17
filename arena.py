#!/usr/bin/env python3
"""
AI Arena — pit local Ollama models against each other.

Each round, one model (rotating) is the "question master": it writes N questions
across the selected areas. Every other model answers them (timed). Then every
model except the answerer judges each answer (0-10). Scores are aggregated per
question, per area, per model, mixing answer quality and speed.

Run:   /usr/bin/python3 arena.py        then open http://localhost:8765
Stdlib only (Python 3.8+).
"""
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import builtin
import checks
import random
import library
import resources
from referee import REFEREE, MODEL as REFEREE_MODEL, MODELS as REFEREE_MODELS, model_or_default
from scoring import score_run, DEFAULT_SCORING

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
PORT = int(os.environ.get("ARENA_PORT", "8765"))
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_AREAS = ["math", "history", "coding", "analytics", "science", "logic", "language", "geography"]


# --------------------------------------------------------------------------- Ollama helpers

def http_json(path, payload=None, timeout=900):
    url = OLLAMA + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def list_models():
    tags = http_json("/api/tags", timeout=10)
    out = []
    for m in tags.get("models", []):
        caps = m.get("capabilities") or []
        if caps and "completion" not in caps:
            continue  # skip embedding-only models
        d = m.get("details") or {}
        out.append({
            "name": m["name"],
            "size_gb": round(m.get("size", 0) / 1e9, 1),
            "params": d.get("parameter_size", ""),
            "quant": d.get("quantization_level", ""),
            "thinking": "thinking" in caps,
        })
    out.sort(key=lambda x: x["size_gb"])
    return out


THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def chat(model, messages, json_mode=False, temperature=0.3, thinking_model=False, num_predict=None, think=False):
    """Call Ollama /api/chat; returns (text, metrics)."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
        "keep_alive": "10m",
    }
    if num_predict:
        payload["options"]["num_predict"] = num_predict
    if json_mode:
        payload["format"] = "json"
    if thinking_model:
        # off by default (faster, cleaner output); on when a thinking model answers and the run allows it
        payload["think"] = bool(think)
    t0 = time.time()
    try:
        r = http_json("/api/chat", payload)
    except urllib.error.HTTPError as e:
        # some builds reject 'think' — retry without it
        if thinking_model and "think" in payload:
            payload.pop("think")
            r = http_json("/api/chat", payload)
        else:
            raise RuntimeError("Ollama error %s: %s" % (e.code, e.read().decode()[:300]))
    wall = time.time() - t0
    text = THINK_RE.sub("", (r.get("message") or {}).get("content", "")).strip()
    ns = 1e9
    total = r.get("total_duration", 0) / ns
    load = r.get("load_duration", 0) / ns
    metrics = {
        "wall_s": round(wall, 2),
        "load_s": round(load, 2),
        # time excluding model loading = fair "time to answer"
        "answer_s": round(max(total - load, 0.0) if total else wall, 2),
        "tokens": r.get("eval_count", 0),
        "prompt_tokens": r.get("prompt_eval_count", 0),
        "tok_per_s": round(r.get("eval_count", 0) / (r.get("eval_duration", 1) / ns), 1) if r.get("eval_duration") else 0,
    }
    reasoning = (r.get("message") or {}).get("thinking") or ""
    if reasoning:
        metrics["thinking_chars"] = len(reasoning)
    return text, metrics


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


# --------------------------------------------------------------------------- Prompts

def prompt_questions(areas, n, round_no, previous):
    area_plan = [areas[(i + round_no) % len(areas)] for i in range(n)]
    prev = ""
    if previous:
        prev = "\nDo NOT repeat or paraphrase these earlier questions:\n- " + "\n- ".join(previous[-40:])
    return (
        "You are the question master of an AI benchmark arena. Write %d HARD but fair "
        "questions to test other AI models. Use exactly these areas, in this order: %s.\n"
        "Rules: each question must be self-contained, have a single clear verifiable answer, and be answerable "
        "in under ~200 words. Strong models answer textbook facts and one-step problems easily, so avoid "
        "them: require several reasoning steps, combine two ideas, include a tempting wrong answer or an "
        "edge case, and use specific numbers rather than famous constants. Do not ask for well-known "
        "values (like g, pi or the speed of light) whose expected precision is ambiguous.\n"
        "Answers will be checked automatically where possible, so:\n"
        "- For math, analytics, logic or science questions, prefer questions whose final answer is ONE number: "
        'set "check": "number" and "expected_number" to that number (digits only, e.g. -0.6667 or 42).\n'
        "- For coding questions, ask for ONE Python function and state its exact name and signature in the question. "
        'Set "check": "code", "function_name", "reference_solution" (complete working Python code) and "tests": '
        "4 to 6 Python assert statements that call the function (e.g. \"assert add(2, 3) == 5\").\n"
        '- Otherwise set "check": "none".%s\n\n'
        "Reply ONLY with JSON of the form:\n"
        '{"questions": [{"area": "<area>", "question": "<text>", "reference_answer": "<concise correct answer>", '
        '"difficulty": "hard|very hard", "check": "number|code|none", "expected_number": <number or null>, '
        '"function_name": "<name or empty>", "reference_solution": "<python code or empty>", "tests": ["assert ..."]}]}'
    ) % (n, ", ".join(area_plan), prev), area_plan


ANSWER_SYSTEM = (
    "You are taking part in a knowledge and reasoning competition. Answer the question correctly, "
    "clearly and concisely. Show brief reasoning when useful. Always end your reply with a last line of the "
    "form 'FINAL ANSWER: <answer>' (just the number when the answer is a number). For coding questions, put "
    "the complete Python code in a single ```python block, without input() calls or example runs."
)


def prompt_judge(q, answer):
    return (
        "You are a strict, fair judge in an AI benchmark. Grade the candidate answer.\n\n"
        "AREA: %s\nQUESTION:\n%s\n\nREFERENCE ANSWER (from the question author, may itself be imperfect):\n%s\n\n"
        "CANDIDATE ANSWER:\n%s\n\n"
        "Score from 0 to 10: correctness matters most (0-7), then clarity and completeness (0-3). "
        "A wrong final answer cannot score above 3. Reply ONLY with JSON: "
        '{"score": <integer 0-10>, "reason": "<one short sentence>"}'
    ) % (q["area"], q["question"], q.get("reference_answer", "n/a"), answer[:6000])


def prompt_compare(q, first, second):
    return (
        "You are a strict, fair judge in an AI benchmark. Two assistants answered the same question. "
        "Decide which answer is better.\n\n"
        "AREA: %s\nQUESTION:\n%s\n\nREFERENCE ANSWER (from the question author, may itself be imperfect):\n%s\n\n"
        "ANSWER 1:\n%s\n\nANSWER 2:\n%s\n\n"
        "Correctness matters most, then completeness and clarity. Ignore length and style unless they hurt the answer, "
        "and ignore the order in which the answers are shown. Say \"tie\" only if they are truly equal in quality. "
        'Reply ONLY with JSON: {"winner": "1" or "2" or "tie", "reason": "<one short sentence>"}'
    ) % (q["area"], q["question"], q.get("reference_answer", "n/a"), first[:5000], second[:5000])


def pair_judges(n):
    """Judges per pair of answers: two (each sees the pair in a different order), fewer if not enough models."""
    return max(0, min(2, n - 2))


def calls_per_question(n, pairwise):
    """answers + absolute judgements (+ head-to-head comparisons) for one question with n models."""
    c = n - 1
    calls = c + c * c
    if pairwise:
        calls += c * (c - 1) // 2 * pair_judges(n)
    return calls


# --------------------------------------------------------------------------- Arena engine

class Arena:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = None
        self.stop_flag = False
        self.thread = None

    # -------- state helpers
    def log(self, msg):
        with self.lock:
            self.state["log"].append("[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg))
            self.state["log"] = self.state["log"][-400:]

    def _chat(self, phase, model, *args, **kwargs):
        """chat() plus a record of every model load: Ollama reports how long it took to bring the
        model into memory before it could start answering (0 when it was already loaded)."""
        text, met = chat(model, *args, **kwargs)
        load = met.get("load_s") or 0
        if met.get("tok_per_s") and met.get("tokens"):
            with self.lock:                      # generation speed over every call this model made
                sp = self.state.setdefault("speed", {}).setdefault(model, {"tokens": 0, "seconds": 0.0, "calls": 0})
                sp["tokens"] += met["tokens"]
                sp["seconds"] = round(sp["seconds"] + met["tokens"] / met["tok_per_s"], 3)
                sp["calls"] += 1
        if load >= 0.3:
            with self.lock:
                self.state.setdefault("loads", []).append(
                    {"model": model, "load_s": round(load, 2), "phase": phase, "ts": round(time.time(), 1)})
            self.log("  %s loaded into memory in %.1fs" % (model, load))
        return text, met

    def set_step(self, step, done=None, current=None):
        """current: structured description of the call in flight, for the execution diagram:
        {"phase": "questions"|"answer"|"judge", "round": int, "model": str, "qid": str, "target": str}"""
        with self.lock:
            self.state["step"] = step
            self.state["current"] = current
            if current:
                current.setdefault("t", time.time())
                ri = self.state["rounds_info"].setdefault(str(current["round"]), {})
                ri.setdefault("t_" + current["phase"], time.time())
            if done is not None:
                self.state["progress"]["done"] = done

    def tick(self):
        with self.lock:
            self.state["progress"]["done"] += 1

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state)) if self.state else None

    # -------- run
    def start(self, cfg):
        if self.running():
            raise RuntimeError("An arena is already running")
        models = cfg["models"]
        if len(models) < 2:
            raise RuntimeError("Select at least 2 models")
        areas = [a.strip() for a in cfg.get("areas") or DEFAULT_AREAS if a.strip()]
        rounds = max(1, int(cfg.get("rounds", 2)))
        qpr = max(1, int(cfg.get("questions_per_round", 3)))
        n = len(models)
        pairwise = bool(cfg.get("pairwise", True))
        n_instr = max(0, min(5, int(cfg.get("instruction_tests", 1) or 0)))
        n_traps = max(0, min(5, int(cfg.get("hallucination_traps", 1) or 0)))
        # total calls per round: 1 generation + per question: answers, judgements, head-to-head comparisons
        # + built-in tests, answered by every model and graded by code only
        total = rounds * (1 + qpr * calls_per_question(n, pairwise) + (n_instr + n_traps) * n)
        all_models = {m["name"]: m for m in list_models()}
        self.stop_flag = False
        self.state = {
            "id": datetime.now().strftime("%Y%m%d-%H%M%S"),
            "status": "running",
            "config": {
                "models": models, "areas": areas, "rounds": rounds, "questions_per_round": qpr,
                "run_code": bool(cfg.get("run_code", True)),
                "pairwise": pairwise,
                "thinking": bool(cfg.get("thinking", True)),
                "instruction_tests": n_instr, "hallucination_traps": n_traps,
                "verify_refs": bool(cfg.get("verify_refs", True)),
                # who checks the references: "claude" (Anthropic API), "local" (other arena models) or "off"
                "referee": (cfg.get("referee") if cfg.get("referee") in ("claude", "local", "off")
                            else ("local" if cfg.get("verify_refs", True) else "off")),
                "referee_model": model_or_default(cfg.get("referee_model")),
                "scoring": dict(DEFAULT_SCORING, **(cfg.get("scoring") or {})),
            },
            "model_info": {m: all_models.get(m, {"name": m}) for m in models},
            "step": "starting",
            "current": None,
            "rounds_info": {},          # per round: master + start time of each phase (epoch s)
            "started_ts": time.time(),
            "progress": {"done": 0, "total": total},
            "questions": [],
            "log": [],
            "started": datetime.now().isoformat(timespec="seconds"),
            "finished": None,
            "error": None,
            "summary": None,
            "referee_usage": {"model": model_or_default(cfg.get("referee_model")), "calls": 0, "input_tokens": 0, "output_tokens": 0,
                              "cost_usd": 0.0, "errors": 0},
        }
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        threading.Thread(target=self._sample, args=(self.thread, self.state), daemon=True).start()

    def _sample(self, thread, st):
        """While the run lasts, read CPU/GPU/memory every ~1.5 s and credit each reading to the model
        working at that moment, so each model's resource use can be compared with its speed."""
        while thread.is_alive():
            time.sleep(1.5)
            try:
                snap = resources.snapshot(OLLAMA)
            except Exception:
                continue
            with self.lock:
                if self.state is not st:
                    return
                cur = st.get("current") or {}
                m = cur.get("model")
                gpu, cpu, mem = snap.get("gpu") or {}, snap.get("cpu") or {}, snap.get("mem") or {}
                tl = st.setdefault("telemetry", [])
                if len(tl) < 5000:
                    tl.append([round(snap["ts"], 1), gpu.get("util_pct"), cpu.get("system_pct"), mem.get("used_gb"), m])
                if not m or m not in st["config"]["models"] or cur.get("phase") == "check":
                    continue
                loaded = {x["name"]: x for x in (snap.get("loaded") or [])}
                u = st.setdefault("usage", {}).setdefault(m, {"samples": 0, "gpu_sum": 0.0, "gpu_n": 0, "cores_sum": 0.0,
                                                               "cpu_n": 0, "mem_gb": 0.0, "loading": 0})
                u["samples"] += 1
                if gpu.get("util_pct") is not None:
                    u["gpu_sum"] += gpu["util_pct"]; u["gpu_n"] += 1
                if cpu.get("ollama_cores") is not None:
                    u["cores_sum"] += cpu["ollama_cores"]; u["cpu_n"] += 1
                if m in loaded:
                    u["mem_gb"] = max(u["mem_gb"], loaded[m]["size_gb"])
                elif snap.get("loaded") is not None:
                    u["loading"] += 1

    def stop(self):
        self.stop_flag = True

    def _check(self):
        if self.stop_flag:
            raise InterruptedError("stopped by user")

    def _verify(self, q, r, master, models):
        if self.state["config"].get("referee") == "claude" and not self.state.get("referee_disabled"):
            if self._verify_claude(q, r):
                return
            self.log("  %s: falling back to local verifiers" % q["id"])
        self._verify_local(q, r, master, models)

    def _verify_claude(self, q, r):
        """Claude solves the question. number: confirm the reference, or replace it with Claude's value.
        code: keep only the tests that Claude's own solution also passes. Returns False on failure."""
        chk = q["check"]
        self._check()
        with self.lock:
            self.state["progress"]["total"] += 1
        self.set_step("Round %d: Claude (referee) checks the reference of %s" % (r + 1, q["id"]),
                      current={"phase": "verify", "round": r + 1, "model": "Claude", "qid": q["id"]})
        rmodel = self.state["config"].get("referee_model", REFEREE_MODEL)
        text, info = REFEREE.solve(q["question"], rmodel)
        self.tick()
        with self.lock:
            u = self.state.setdefault("referee_usage", {"model": REFEREE_MODEL, "calls": 0, "input_tokens": 0,
                                                         "output_tokens": 0, "cost_usd": 0.0, "errors": 0})
            u["model"] = rmodel
            u["calls"] += 1
            u["input_tokens"] += info["input_tokens"]
            u["output_tokens"] += info["output_tokens"]
            u["cost_usd"] = round(u["cost_usd"] + info["cost_usd"], 5)
            if info.get("error"):
                u["errors"] += 1
                u["last_error"] = info["error"]
        if not text:
            self.log("  referee failed on %s: %s" % (q["id"], info.get("error")))
            if info.get("fatal"):
                with self.lock:
                    self.state["referee_disabled"] = info.get("error")
                self.log("  Claude referee turned off for the rest of this run; local verifiers take over")
            return False
        entry = {"model": REFEREE_MODELS.get(rmodel, {}).get("label", rmodel) + " (referee)", "referee": True, "cost_usd": info["cost_usd"],
                 "text": text[-1500:]}
        with self.lock:
            chk["verification"] = [entry]
            if chk["type"] == "number":
                res = checks.check_number(chk["expected"], text)
                entry.update({"passed": bool(res["passed"]), "got": res["got"], "got_text": res["got_text"]})
                if res["passed"]:
                    chk["verified"] = True
                    verdict = "reference %s confirmed" % chk["expected"]
                elif res["got"] is not None:
                    chk["original_expected"] = chk["expected"]
                    chk["expected"] = res["got"]
                    chk["corrected"] = True
                    chk["verified"] = True
                    chk["note"] = "reference corrected by Claude (the author said %s)" % chk["original_expected"]
                    verdict = "reference corrected %s → %s" % (chk["original_expected"], res["got"])
                else:
                    chk["verified"] = False
                    chk["valid"] = False
                    chk["note"] = "Claude's answer is not a single number, so this question is judged only"
                    verdict = "check disabled (no numeric answer from Claude)"
            else:
                res = checks.check_code(chk, text)
                details = res.get("details") or []
                keep = [t for t, d in zip(chk["tests"], details) if d[0]]
                dropped = len(chk["tests"]) - len(keep)
                entry.update({"passed": res["passed"], "total": res["total"]})
                chk["tests"] = keep
                chk["verified"] = len(keep) >= 2
                if dropped:
                    chk["note"] = (chk.get("note") + "; " if chk.get("note") else "") + \
                        "%d test%s dropped: Claude's solution fails %s" % (dropped, "s" if dropped > 1 else "",
                                                                           "them" if dropped > 1 else "it")
                if len(keep) < 2:
                    chk["valid"] = False
                    chk["note"] = "fewer than 2 tests confirmed by Claude — check disabled"
                verdict = "%d/%d tests confirmed" % (len(keep), len(keep) + dropped)
        self.log("  referee %s: %s ($%.4f)" % (q["id"], verdict, info["cost_usd"]))
        return True

    def _verify_local(self, q, r, master, models):
        """Have up to two other models (largest first) solve the question independently.
        number: keep the check if at least one verifier gets the expected value.
        code:   keep only the tests that the reference AND at least one verifier's solution pass."""
        chk = q["check"]
        size = lambda m: (self.state["model_info"].get(m) or {}).get("size_gb", 0)
        verifiers = sorted([m for m in models if m != master], key=size, reverse=True)[:2]
        chk["verification"] = []
        code_ok = None                                 # per-test: passed by at least one verifier
        for v in verifiers:
            self._check()
            with self.lock:
                self.state["progress"]["total"] += 1
            self.set_step("Round %d: %s verifies the reference of %s" % (r + 1, v, q["id"]),
                          current={"phase": "verify", "round": r + 1, "model": v, "qid": q["id"]})
            try:
                text, vm = self._chat("verify", v, [{"role": "system", "content": ANSWER_SYSTEM + " Work carefully and double-check your result."},
                                    {"role": "user", "content": q["question"]}],
                                temperature=0.0, thinking_model=self._thinking(v), num_predict=2000)
            except Exception as e:
                text, vm = "(error: %s)" % e, {}
            vtok = {"tokens": vm.get("tokens", 0) + vm.get("prompt_tokens", 0), "seconds": vm.get("answer_s")}
            self.tick()
            if chk["type"] == "number":
                res = checks.check_number(chk["expected"], text)
                entry = {"model": v, "passed": bool(res["passed"]), "got": res["got"], "got_text": res["got_text"], **vtok}
                chk["verification"].append(entry)
                self.log("  verify %s by %s: got %s (reference %s) %s" % (q["id"], v, res["got"], chk["expected"],
                                                                          "✓" if res["passed"] else "✗"))
                if res["passed"]:
                    break
            else:
                res = checks.check_code(chk, text)
                details = res.get("details") or [[0, ""]] * len(chk["tests"])
                code_ok = [bool(d[0]) or (code_ok[i] if code_ok else False) for i, d in enumerate(details)]
                chk["verification"].append({"model": v, "passed": res["passed"], "total": res["total"], **vtok})
                self.log("  verify %s by %s: %d/%d tests pass on its own solution" % (q["id"], v, res["passed"], res["total"]))
                if all(code_ok):
                    break
        if not chk["verification"]:
            return
        with self.lock:
            if chk["type"] == "number":
                if any(x["passed"] for x in chk["verification"]):
                    chk["verified"] = True
                else:
                    chk["verified"] = False
                    chk["valid"] = False
                    got = ", ".join("%s got %s" % (x["model"], x["got"]) for x in chk["verification"])
                    chk["note"] = "reference %s not confirmed (%s)" % (chk["expected"], got)
            else:
                keep = [t for t, ok in zip(chk["tests"], code_ok) if ok]
                dropped = len(chk["tests"]) - len(keep)
                chk["tests"] = keep
                chk["verified"] = len(keep) >= 2
                if dropped:
                    extra = "%d test%s dropped: no verifier's solution passes them" % (dropped, "s" if dropped > 1 else "")
                    chk["note"] = (chk.get("note") + "; " if chk.get("note") else "") + extra
                if len(keep) < 2:
                    chk["valid"] = False
                    chk["note"] = "fewer than 2 tests confirmed by another model — check disabled"
        self.log("  %s check %s" % (q["id"], "kept" if chk["valid"] else "disabled: " + chk["note"]))

    def _thinking(self, m):
        return bool(self.state["model_info"].get(m, {}).get("thinking"))

    def _run(self):
        cfg = self.state["config"]
        models, areas = cfg["models"], cfg["areas"]
        try:
            for r in range(cfg["rounds"]):
                self._check()
                master = models[r % len(models)]
                self._round(r, master, models, areas, cfg["questions_per_round"])
                self._compute()
                self._save()
            with self.lock:
                self.state["status"] = "finished"
            self.log("Arena finished.")
        except InterruptedError:
            with self.lock:
                self.state["status"] = "stopped"
            self.log("Arena stopped by user.")
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                self.state["status"] = "error"
                self.state["error"] = str(e)
            self.log("ERROR: %s" % e)
        finally:
            with self.lock:
                self.state["finished"] = datetime.now().isoformat(timespec="seconds")
                self.state["step"] = ""
                self.state["current"] = None
                self.state["finished_ts"] = time.time()
            self._compute()
            self._save()

    def _round(self, r, master, models, areas, qpr):
        contestants = [m for m in models if m != master]
        # ---- 1. question generation
        with self.lock:
            self.state["rounds_info"].setdefault(str(r + 1), {})["master"] = master
        self.set_step("Round %d: %s writes %d questions" % (r + 1, master, qpr),
                      current={"phase": "questions", "round": r + 1, "model": master})
        self.log("Round %d — question master: %s" % (r + 1, master))
        previous = [q["question"] for q in self.state["questions"]]
        _, plan = prompt_questions(areas, qpr, r, previous)
        qs = []
        for attempt in range(4):
            self._check()
            missing = qpr - len(qs)
            if missing <= 0:
                break
            # ask only for the questions still missing (small models often return fewer than asked)
            prompt, _ = prompt_questions(areas, missing, r + len(qs),
                                         previous + [x["question"] for x in qs])
            try:
                text, gm = self._chat("questions", master, [{"role": "user", "content": prompt}], json_mode=True,
                                      temperature=0.8, thinking_model=self._thinking(master))
            except Exception as e:      # e.g. Ollama aborting a looping generation: try again, don't kill the run
                self.log("  %s failed to write questions (attempt %d): %s" % (master, attempt + 1, str(e)[:200]))
                continue
            with self.lock:
                g = self.state["rounds_info"].setdefault(str(r + 1), {}).setdefault(
                    "gen", {"calls": 0, "tokens": 0, "prompt_tokens": 0, "seconds": 0.0})
                g["calls"] += 1
                g["tokens"] += gm.get("tokens", 0)
                g["prompt_tokens"] += gm.get("prompt_tokens", 0)
                g["seconds"] = round(g["seconds"] + (gm.get("answer_s") or 0), 2)
            data = parse_json(text)
            if isinstance(data, dict):
                data = data.get("questions", [data] if data.get("question") else None)
            got = [x for x in data if isinstance(x, dict) and x.get("question")] if isinstance(data, list) else []
            qs.extend(got[:missing])
            if len(qs) < qpr:
                self.log("  %s returned %d/%d questions (attempt %d), asking for the rest"
                         % (master, len(qs), qpr, attempt + 1))
        if not qs:
            raise RuntimeError("%s failed to produce questions" % master)
        if len(qs) < qpr:  # shrink the progress total to what will really run
            n = len(models)
            with self.lock:
                self.state["progress"]["total"] -= (qpr - len(qs)) * calls_per_question(
                    n, self.state["config"].get("pairwise"))
        self.tick()
        round_qs = []
        for i, q in enumerate(qs):
            area = str(q.get("area") or plan[i % len(plan)]).strip().lower()
            # snap to a configured area name if close
            for a in areas:
                if a.lower() in area or area in a.lower():
                    area = a
                    break
            qid = "R%dQ%d" % (r + 1, i + 1)
            self.set_step("Round %d: validating the check for %s" % (r + 1, qid),
                          current={"phase": "questions", "round": r + 1, "model": master})
            try:
                chk = checks.build_check(q, run_code=self.state["config"]["run_code"])
            except Exception as e:
                chk = {"type": "error", "valid": False, "note": "check set-up failed: %s" % e}
            text = str(q["question"]).strip()
            if chk and chk.get("type") == "code" and chk.get("function_name") and chk["function_name"] not in text:
                text += "\n\nWrite it in Python as a function named `%s`." % chk["function_name"]
            item = {
                "id": qid, "round": r + 1, "author": master, "area": area,
                "difficulty": q.get("difficulty", ""),
                "question": text,
                "reference_answer": str(q.get("reference_answer", "")).strip(),
                "check": chk,
                "answers": {},
            }
            round_qs.append(item)
            desc = "no auto-check"
            if chk:
                desc = ("check: %s" % chk["type"]) + ("" if chk.get("valid") else " (disabled: %s)" % chk.get("note"))
                if chk.get("valid") and chk["type"] == "code":
                    desc += " with %d tests" % len(chk["tests"])
            self.log("  %s [%s] %s  — %s" % (qid, area, text[:80], desc))
        # built-in tests: generated and graded by code (same questions for the same run id and round)
        cfg = self.state["config"]
        rnd = random.Random("%s-%d" % (self.state["id"], r))
        for i, raw in enumerate(builtin.make_builtin(rnd, cfg.get("instruction_tests", 0), cfg.get("hallucination_traps", 0))):
            item = dict(raw, id="R%dB%d" % (r + 1, i + 1), round=r + 1, author=builtin.AUTHOR, difficulty="",
                        answers={}, builtin=True)
            round_qs.append(item)
            self.log("  %s [%s] built-in test — %s" % (item["id"], item["area"], item["question"].splitlines()[0][:80]))
        with self.lock:
            self.state["questions"].extend(round_qs)

        # ---- 1b. verify the references of auto-checks with other models
        if self.state["config"].get("referee", "local") != "off":
            for q in round_qs:
                if (q.get("check") or {}).get("valid") and not q.get("builtin"):
                    self._verify(q, r, master, models)
            self._compute()

        # ---- 2. answers (loop per model so each model is loaded only once)
        for m in models:
            for q in round_qs:
                if m == master and not q.get("builtin"):
                    continue
                self._check()
                self.set_step("Round %d: %s answers %s" % (r + 1, m, q["id"]),
                              current={"phase": "answer", "round": r + 1, "model": m, "qid": q["id"]})
                try:
                    system = builtin.INSTRUCTION_SYSTEM if q.get("system") == "instructions" else ANSWER_SYSTEM
                    think = self._thinking(m) and self.state["config"].get("thinking", False)
                    text, met = self._chat("answer", m, [{"role": "system", "content": system},
                                         {"role": "user", "content": q["question"]}],
                                     temperature=0.3, thinking_model=self._thinking(m),
                                     num_predict=12000 if think else 1500, think=think)
                except Exception as e:
                    text, met = "(error: %s)" % e, {"answer_s": None, "wall_s": None, "tokens": 0, "tok_per_s": 0, "load_s": 0}
                with self.lock:
                    q["answers"][m] = {"text": text, "metrics": met, "judgements": {}}
                self.tick()
                self.log("  %s answered %s in %ss" % (m, q["id"], met.get("answer_s")))
            self._compute()

        # ---- 2b. automatic checks (no model calls: number comparison / sandboxed unit tests)
        for q in round_qs:
            if not (q.get("check") or {}).get("valid"):
                continue
            for m, a in list(q["answers"].items()):
                self._check()
                self.set_step("Round %d: checking %s's answer to %s" % (r + 1, m, q["id"]),
                              current={"phase": "check", "round": r + 1, "model": m, "qid": q["id"]})
                try:
                    res = checks.run_check(q["check"], a["text"])
                except Exception as e:
                    res = {"type": "error", "passed": 0, "total": 1, "score": 0.0, "details": [[0, str(e)]]}
                with self.lock:
                    a["auto"] = res
                if res:
                    self.log("  check %s / %s: %d/%d passed" % (q["id"], m, res["passed"], res["total"]))
        self._compute()

        # ---- 3. judging (each model judges everyone else's answers)
        for judge in models:
            for q in round_qs:
                if q.get("builtin"):            # graded by code only
                    continue
                for ans_model, ans in q["answers"].items():
                    if ans_model == judge:
                        continue
                    self._check()
                    self.set_step("Round %d: %s judges %s on %s" % (r + 1, judge, ans_model, q["id"]),
                                  current={"phase": "judge", "round": r + 1, "model": judge,
                                           "qid": q["id"], "target": ans_model})
                    score, reason, jtok, jsec = None, "", 0, 0.0
                    for attempt in range(2):
                        try:
                            text, jm = self._chat("judge", judge, [{"role": "user", "content": prompt_judge(q, ans["text"])}],
                                            json_mode=True, temperature=0.0, thinking_model=self._thinking(judge),
                                            num_predict=300)
                            jtok += jm.get("tokens", 0) + jm.get("prompt_tokens", 0)
                            jsec += jm.get("answer_s") or 0
                            d = parse_json(text) or {}
                            s = d.get("score")
                            if s is None:
                                mm = re.search(r"\b(10|\d)(?:\s*/\s*10)?\b", text)
                                s = mm.group(1) if mm else None
                            if s is not None:
                                score = max(0.0, min(10.0, float(s)))
                                reason = str(d.get("reason", ""))[:300]
                                break
                        except Exception as e:
                            reason = "judge error: %s" % e
                    with self.lock:
                        ans["judgements"][judge] = {"score": score, "reason": reason,
                                                    "tokens": jtok, "seconds": round(jsec, 2)}
                    self.tick()
            self.log("  %s finished judging round %d" % (judge, r + 1))
            self._compute()

        # ---- 4. head-to-head: each pair of answers goes to two judges, shown in opposite orders
        if self.state["config"].get("pairwise"):
            self._compare_round(r, models, round_qs)

    def _compare_round(self, r, models, round_qs):
        load = {m: 0 for m in models}                  # spread the comparisons over the judges
        for q in round_qs:
            if q.get("builtin"):
                continue
            q.setdefault("comparisons", [])
            names = sorted(q["answers"])
            pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
            for a, b in pairs:
                judges = sorted([m for m in models if m not in (a, b)], key=lambda m: (load[m], models.index(m)))
                judges = judges[:pair_judges(len(models))]
                for k, judge in enumerate(judges):
                    self._check()
                    load[judge] += 1
                    first, second = (a, b) if k % 2 == 0 else (b, a)
                    ta, tb = q["answers"][first]["text"], q["answers"][second]["text"]
                    if ta.startswith("(error") or tb.startswith("(error"):
                        winner = first if tb.startswith("(error") and not ta.startswith("(error") else \
                            second if ta.startswith("(error") and not tb.startswith("(error") else "tie"
                        rec = {"a": a, "b": b, "judge": None, "first": first, "winner": winner,
                               "reason": "the other model returned an error", "tokens": 0, "seconds": 0}
                        with self.lock:
                            q["comparisons"].append(rec)
                        self.tick()
                        continue
                    self.set_step("Round %d: %s compares %s and %s on %s" % (r + 1, judge, first, second, q["id"]),
                                  current={"phase": "compare", "round": r + 1, "model": judge, "qid": q["id"],
                                           "target": first, "target2": second})
                    winner, reason, tok, sec = None, "", 0, 0.0
                    for attempt in range(2):
                        try:
                            text, met = self._chat("compare", judge,
                                                   [{"role": "user", "content": prompt_compare(q, ta, tb)}],
                                                   json_mode=True, temperature=0.0,
                                                   thinking_model=self._thinking(judge), num_predict=300)
                            tok += met.get("tokens", 0) + met.get("prompt_tokens", 0)
                            sec += met.get("answer_s") or 0
                            d = parse_json(text) or {}
                            w = str(d.get("winner", "")).strip().lower().strip('"').replace("answer", "").strip()
                            if w in ("1", "2", "tie"):
                                winner = {"1": first, "2": second, "tie": "tie"}[w]
                                reason = str(d.get("reason", ""))[:300]
                                break
                        except Exception as e:
                            reason = "judge error: %s" % e
                    with self.lock:
                        q["comparisons"].append({"a": a, "b": b, "judge": judge, "first": first, "winner": winner,
                                                 "reason": reason, "tokens": tok, "seconds": round(sec, 2)})
                    self.tick()
        self.log("  round %d: head-to-head comparisons done" % (r + 1))
        self._compute()

    # -------- scoring (see scoring.py)
    def _compute(self):
        with self.lock:
            if self.state:
                score_run(self.state)

    def rescore(self, run, scoring):
        """Recompute scores with new settings, for the live run (run == "") or a saved one."""
        keys = set(DEFAULT_SCORING)
        upd = {k: v for k, v in (scoring or {}).items() if k in keys}
        if not run:
            with self.lock:
                if not self.state:
                    raise RuntimeError("no run to rescore")
                self.state["config"].setdefault("scoring", {}).update(upd)
                score_run(self.state)
            self._save()
            return self.snapshot()
        path = os.path.join(RESULTS_DIR, os.path.basename(run))
        with open(path) as f:
            st = json.load(f)
        st["config"].setdefault("scoring", {"time_weight": st["config"].get("time_weight", 0.2)}).update(upd)
        score_run(st)
        with open(path, "w") as f:
            json.dump(st, f, indent=1)
        if self.state and self.state.get("id") == st.get("id") and not self.running():
            with self.lock:
                self.state = st
        return st

    def _save(self):
        snap = self.snapshot()
        if not snap:
            return
        path = os.path.join(RESULTS_DIR, "arena-%s.json" % snap["id"])
        with open(path, "w") as f:
            json.dump(snap, f, indent=1)


ARENA = Arena()


# --------------------------------------------------------------------------- HTTP server

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if not self._local_origin():
            return self._send(403, {"error": "forbidden"})
        try:
            if p in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if p == "/api/models":
                return self._send(200, {"models": list_models(), "default_areas": DEFAULT_AREAS})
            if p == "/api/referee":
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query, keep_blank_values=True)
                return self._send(200, REFEREE.status(model=(qs.get("model") or [None])[0],
                                                      refresh="refresh" in qs))
            if p == "/api/library":
                return self._send(200, library.catalog(refresh="refresh" in self.path))
            if p == "/api/pulls":
                return self._send(200, library.pulls())
            if p == "/api/resources":
                return self._send(200, resources.snapshot(OLLAMA))
            if p == "/api/state":
                return self._send(200, {"state": ARENA.snapshot(), "running": ARENA.running()})
            if p == "/api/runs":
                files = sorted([f for f in os.listdir(RESULTS_DIR) if f.endswith(".json")], reverse=True)
                return self._send(200, {"runs": files})
            if p.startswith("/api/runs/"):
                name = os.path.basename(p[len("/api/runs/"):])
                with open(os.path.join(RESULTS_DIR, name)) as f:
                    return self._send(200, {"state": score_run(json.load(f)), "running": False})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": str(e)})

    def _local_origin(self):
        """Only this page may drive the arena: refuse other hosts (DNS rebinding) and requests a
        foreign web page could send without a CORS preflight (any POST must be JSON)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("localhost", "127.0.0.1", "[::1]")

    def do_POST(self):
        p = self.path.split("?")[0]
        if not self._local_origin() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._send(403, {"error": "forbidden"})
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if p == "/api/pull":
                library.start_pull(OLLAMA, str(body.get("name") or ""))
                return self._send(200, {"ok": True})
            if p == "/api/start":
                ARENA.start(body)
                return self._send(200, {"ok": True})
            if p == "/api/stop":
                ARENA.stop()
                return self._send(200, {"ok": True})
            if p == "/api/rescore":
                st = ARENA.rescore(body.get("run") or "", body.get("scoring") or {})
                return self._send(200, {"state": st, "running": ARENA.running() and not body.get("run")})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": str(e)})


def main():
    try:
        list_models()
    except Exception as e:
        print("Cannot reach Ollama at %s: %s" % (OLLAMA, e))
        sys.exit(1)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("AI Arena running at http://localhost:%d  (Ollama: %s)" % (PORT, OLLAMA))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
