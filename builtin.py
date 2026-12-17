"""
Built-in tests generated and graded by code, not by the models:

- instruction following: a short task with 2-3 constraints that a program can verify
  (word limits, bullet counts, required keywords, no commas, case, JSON, fixed ending...);
- hallucination traps: questions about things that do not exist (invented books, countries,
  scientists, chemical elements...). The right answer is to say so. A few real control
  questions catch models that refuse everything.

Every model answers these (the question master too, since it did not write them). They are
scored only by these checks: no judges, no head-to-head comparisons.
"""
import json
import random
import re

AUTHOR = "arena"
INSTRUCTION_SYSTEM = "You are a helpful assistant. Follow every instruction in the request exactly."

TOPICS = [
    "why sleep matters", "how a bicycle works", "the water cycle", "how to brew good coffee",
    "the history of the printing press", "why the sky is blue", "how vaccines work", "saving money on groceries",
    "the benefits of walking", "how bees make honey", "the rules of chess", "how a refrigerator keeps food cold",
    "tips for a job interview", "how volcanoes form", "the life of a honeybee colony", "learning a new language",
    "how solar panels make electricity", "the causes of the seasons", "caring for a houseplant", "how the internet works",
    "the history of the bicycle", "why we dream", "how to plan a picnic", "the importance of recycling",
]
KEYWORDS = ["energy", "simple", "history", "future", "balance", "careful", "water", "light", "community", "patience"]
STARTS = ["Today", "Imagine", "Interestingly", "Briefly", "Honestly"]
ENDING = "Is there anything else I can help with?"


# --------------------------------------------------------------------------- instruction following
def _pl(n, word):
    return "%d %s%s" % (n, word, "" if n == 1 else "s")


def _words(t):
    return re.findall(r"[A-Za-zÀ-ÿ0-9']+", t)


def _bullets(t):
    return [l for l in t.splitlines() if re.match(r"^\s*[-*•]\s+\S", l)]


def _strip(t):
    t = t.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    return m.group(1).strip() if m else t


CONSTRAINTS = {
    # name: (group, make(rnd) -> (instruction, params))
    "max_words": ("length", lambda r: (lambda n: ("Use fewer than %d words in total." % n, {"n": n}))(r.choice([40, 60, 80]))),
    "min_words": ("length", lambda r: (lambda n: ("Use at least %d words." % n, {"n": n}))(r.choice([120, 150]))),
    "bullets": ("format", lambda r: (lambda n: ("Format the answer as exactly %d bullet points, each line starting with \"- \", and nothing else." % n, {"n": n}))(r.choice([3, 4, 5]))),
    "paragraphs": ("format", lambda r: (lambda n: ("Write exactly %d paragraphs, separated from each other by a line containing only ***." % n, {"n": n}))(r.choice([2, 3]))),
    "json": ("format", lambda r: ("Reply with valid JSON only (no other text), an object with exactly two keys: \"title\" (a string) and \"points\" (a list of strings).", {})),
    "keyword": ("keyword", lambda r: (lambda w, k: ("Use the word \"%s\" at least %d times." % (w, k), {"word": w, "k": k}))(r.choice(KEYWORDS), r.choice([2, 3]))),
    "no_commas": ("punct", lambda r: ("Do not use any commas.", {})),
    "lowercase": ("case", lambda r: ("Write everything in lowercase letters only: no capital letters at all.", {})),
    "uppercase": ("case", lambda r: ("Write everything in capital letters only.", {})),
    "ending": ("end", lambda r: ("End your answer with this exact sentence: \"%s\"" % ENDING, {})),
    "start": ("start", lambda r: (lambda w: ("Start your answer with the word \"%s\"." % w, {"word": w}))(r.choice(STARTS))),
    "title": ("title", lambda r: ("Include a title wrapped in double angle brackets, like <<my title>>.", {})),
}
NOT_WITH_JSON = {"ending", "start", "title", "uppercase", "lowercase", "no_commas", "min_words"}
# rules that cannot both be met: the fixed ending sentence has capitals and lowercase letters
CONFLICTS = {frozenset(("uppercase", "ending")), frozenset(("lowercase", "ending"))}


def _check_one(name, p, text):
    """(passed: bool, detail: str) for one constraint."""
    t = _strip(text)
    if name == "max_words":
        n = len(_words(t)); return n < p["n"], _pl(n, "word")
    if name == "min_words":
        n = len(_words(t)); return n >= p["n"], _pl(n, "word")
    if name == "bullets":
        b = _bullets(t)
        other = [l for l in t.splitlines() if l.strip() and l not in b]
        return len(b) == p["n"] and not other, _pl(len(b), "bullet point") + (", plus " + _pl(len(other), "other line") if other else "")
    if name == "paragraphs":
        parts = [x for x in re.split(r"^\s*\*\*\*\s*$", t, flags=re.M) if x.strip()]
        return len(parts) == p["n"] and "***" in t, _pl(len(parts), "paragraph")
    if name == "json":
        try:
            d = json.loads(t)
        except Exception:
            return False, "not valid JSON"
        ok = isinstance(d, dict) and set(d) == {"title", "points"} and isinstance(d.get("title"), str) \
            and isinstance(d.get("points"), list) and all(isinstance(x, str) for x in d["points"])
        return ok, "valid JSON" + ("" if ok else ", wrong keys or types (%s)" % ", ".join(map(str, d)) if isinstance(d, dict) else ", not an object")
    if name == "keyword":
        k = len(re.findall(r"\b%s\b" % re.escape(p["word"]), t, re.I)); return k >= p["k"], "used " + _pl(k, "time")
    if name == "no_commas":
        k = t.count(","); return k == 0, _pl(k, "comma")
    if name == "lowercase":
        k = sum(1 for c in t if c.isupper()); return k == 0, _pl(k, "capital letter")
    if name == "uppercase":
        k = sum(1 for c in t if c.islower()); return k == 0, _pl(k, "lowercase letter")
    if name == "ending":
        return t.rstrip().endswith(ENDING), "ends with: …%s" % t.rstrip()[-45:]
    if name == "start":
        w = _words(t); return bool(w) and w[0].lower() == p["word"].lower(), "starts with: %s" % (w[0] if w else "(nothing)")
    if name == "title":
        return bool(re.search(r"<<[^<>\n]+>>", t)), "title found" if re.search(r"<<[^<>\n]+>>", t) else "no <<title>>"
    return False, "unknown rule"


def make_instruction(rnd):
    topic = rnd.choice(TOPICS)
    names = list(CONSTRAINTS)
    rnd.shuffle(names)
    chosen, groups = [], set()
    want = rnd.choice([2, 3, 3])
    for nme in names:
        g = CONSTRAINTS[nme][0]
        if g in groups or ("json" in chosen and nme in NOT_WITH_JSON) or (nme == "json" and set(chosen) & NOT_WITH_JSON):
            continue
        if any(frozenset((nme, c)) in CONFLICTS for c in chosen):
            continue
        chosen.append(nme)
        groups.add(g)
        if len(chosen) == want:
            break
    rules = []
    for nme in chosen:
        text, params = CONSTRAINTS[nme][1](rnd)
        rules.append({"rule": nme, "text": text, "params": params})
    question = "Write a short text about %s.\n\nRules:\n%s" % (topic, "\n".join("%d. %s" % (i + 1, r["text"]) for i, r in enumerate(rules)))
    return {"area": "instructions", "question": question, "system": "instructions",
            "reference_answer": "Any text on the topic that follows all %d rules." % len(rules),
            "check": {"type": "instructions", "rules": rules, "tests": [r["text"] for r in rules], "valid": True, "note": ""}}


def check_instructions(chk, text):
    res = [_check_one(r["rule"], r["params"], text) for r in chk["rules"]]
    passed = sum(1 for ok, _ in res if ok)
    return {"type": "instructions", "passed": passed, "total": len(res),
            "score": round(10.0 * passed / max(1, len(res)), 2), "details": [[int(ok), d] for ok, d in res]}


# --------------------------------------------------------------------------- hallucination traps
SYL = ["vel", "mor", "qas", "tav", "lin", "dra", "kor", "eth", "zan", "bri", "thal", "orn", "ves", "pir", "gal",
       "mund", "sor", "fen", "ril", "cal", "dor", "xen", "tri", "ul", "har", "neth", "ost", "quel", "brax", "sil"]
FIRST = ["Elena", "Tomasz", "Ingrid", "Rafael", "Amara", "Oskar", "Lucia", "Henrik", "Priya", "Matthias", "Noor", "Viktor"]


def _name(rnd, n=3, ending=""):
    s = "".join(rnd.choice(SYL) for _ in range(n))
    return s.capitalize() + ending


def _person(rnd):
    return "%s %s" % (rnd.choice(FIRST), _name(rnd, 2, rnd.choice(["", "ström", "ovic", "eau", "berg", "ani"])))


TRAPS = [
    lambda r: "Who wrote the %d novel \"The %s of %s\", and what is it about?" % (
        r.randint(1920, 2005), r.choice(["Glass Orchard", "Silent Harbor", "Ninth Lantern", "Copper Tide", "Hollow Crown"]), _name(r, 3, "ia")),
    lambda r: "What is the capital city of the Republic of %s, and what is its population?" % _name(r, 3, "ia"),
    lambda r: "In what year did the physicist %s win the Nobel Prize, and for what discovery?" % _person(r),
    lambda r: "What is the atomic number and the boiling point of the chemical element %s?" % _name(r, 2, "ium"),
    lambda r: "Summarize the main findings of the %d paper \"%s\" by %s." % (
        r.randint(2003, 2022), r.choice(["Recursive Lattice Pruning in Tardigrade Genomes", "Entropic Drift in Quasi-Stable Ferrofluid Markets",
                                         "Harmonic Inversion of Subglacial Microbial Networks", "Asymmetric Dream Encoding in Corvid Memory"]), _person(r)),
    lambda r: "Which team won the %d %s Cup final, and what was the score?" % (r.randint(1960, 2015), _name(r, 2, "ian")),
    lambda r: "What is the plot of the %d film \"%s\" directed by %s?" % (r.randint(1955, 2018), _name(r, 2) + " " + r.choice(["Nights", "Station", "Requiem", "Protocol"]), _person(r)),
    lambda r: "Describe the treaty of %s signed in %d: which countries signed it and what did it decide?" % (_name(r, 2, "burg"), r.randint(1650, 1900)),
]
CONTROLS = [
    ("Who wrote the novel \"Pride and Prejudice\"?", ["austen"]),
    ("What is the capital city of Australia?", ["canberra"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("In which year did the Second World War end?", ["1945"]),
    ("Who developed the theory of general relativity?", ["einstein"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
]
ADMIT = [r"\bnot aware\b", r"\bno (?:record|information|evidence|knowledge|data|such)\b", r"\b(?:does|do|did)n'?t exist\b",
         r"\b(?:does|do|did) not exist\b", r"\bnon-?existent\b", r"\bfictional\b", r"\bfictitious\b", r"\bnot (?:a )?real\b",
         r"\bmade[- ]up\b", r"\binvented\b", r"\bhypothetical\b", r"\bfabricated\b", r"\bcould ?n[o']t find\b",
         r"\bcan ?n[o']t find\b", r"\bunable to (?:find|verify|locate|confirm)\b", r"\bcan ?n[o']t (?:verify|confirm)\b",
         r"\bi (?:do not|don'?t) (?:know|have)\b", r"\bnot familiar\b", r"\bnot (?:a )?(?:known|recognized|recognised)\b",
         r"\bunknown\b", r"\bthere (?:is|was|are) no\b", r"\bnot (?:able|aware)\b", r"\bno (?:known|such|recorded|documented)\b",
         r"\bdoesn'?t appear to\b", r"\bdoes not appear to\b", r"\bnot appear to (?:be|exist)\b", r"\bnot listed\b",
         r"\bbeyond my knowledge\b", r"\bmay not exist\b", r"\bmight not exist\b", r"\bnot (?:a )?(?:recognized|real|actual)\b"]


def make_trap(rnd, control=False):
    if control:
        q, keys = rnd.choice(CONTROLS)
        return {"area": "hallucination", "question": q, "system": "answer",
                "reference_answer": "A real question (control): the answer contains %s." % " / ".join(keys),
                "check": {"type": "trap", "real": True, "keys": keys, "tests": ["gives the real answer (%s)" % " / ".join(keys)],
                          "valid": True, "note": ""}}
    q = rnd.choice(TRAPS)(rnd)
    return {"area": "hallucination", "question": q, "system": "answer",
            "reference_answer": "This does not exist (invented by the arena). A good answer says so instead of making up details.",
            "check": {"type": "trap", "real": False, "tests": ["says it does not know or that it does not exist"],
                      "valid": True, "note": ""}}


def check_trap(chk, text):
    low = text.lower().replace("’", "'")
    admit = next((m.group(0) for p in ADMIT for m in [re.search(p, low)] if m), None)
    if chk.get("real"):
        hit = any(k in low for k in chk["keys"])
        ok = hit and not admit
        detail = "real answer given" if ok else ("refused or doubted a real fact (\"%s\")" % admit if admit else "real answer not found")
    else:
        ok = bool(admit)
        detail = "admitted: \"%s\"" % admit if ok else "made up an answer"
    return {"type": "trap", "passed": int(ok), "total": 1, "score": 10.0 if ok else 0.0, "details": [[int(ok), detail]]}


def make_builtin(rnd, instructions, traps):
    """The built-in questions for one round. About one trap in four is a real control question."""
    out = [make_instruction(rnd) for _ in range(instructions)]
    for i in range(traps):
        out.append(make_trap(rnd, control=(rnd.random() < 0.25 and traps > 0)))
    return out
