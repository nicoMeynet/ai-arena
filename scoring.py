"""
Scoring — turns raw judgements, auto-checks and timings into scores.

Judge-bias correction
1. Normalization: each judge's scores are rescaled to the panel's overall mean and spread,
   so a harsh judge (always 3-6) and a generous one (always 8-10) count the same.
2. Reliability weights: each judge is compared with a "truth" signal for every answer it
   scored — the auto-check result when there is one, otherwise the other judges' consensus.
   Judges that agree with it get more weight; judges that don't get less (min 0.1).

Answer quality = auto_weight × auto-check + (1 − auto_weight) × weighted judge score
                 (judge score only when the question has no valid check).
Final          = (1 − time_weight) × quality + time_weight × speed.

All of this is recomputed from the raw data, so settings can be changed after a run.
"""
import math
import random
from collections import defaultdict

from checks import close, check_number

DEFAULT_SCORING = {"time_weight": 0.2, "auto_weight": 0.5, "normalize_judges": True, "weight_judges": True}


def settings(state):
    cfg = state.setdefault("config", {})
    s = dict(DEFAULT_SCORING)
    if "time_weight" in cfg:                    # runs saved before scoring settings existed
        s["time_weight"] = cfg["time_weight"]
    s.update(cfg.get("scoring") or {})
    cfg["scoring"] = s
    cfg["time_weight"] = s["time_weight"]
    return s


def _mean(x):
    return sum(x) / len(x) if x else None


def _sd(x):
    if len(x) < 2:
        return 0.0
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def _corr(a, b):
    if len(a) < 3:
        return None
    ma, mb = _mean(a), _mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va < 1e-9 or vb < 1e-9:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def _r(v, d=2):
    return None if v is None else round(v, d)


def mark_disputes(q):
    """A numeric reference is disputed when no answer matches it but at least two answers
    agree with each other on another value — the author's answer is then probably wrong."""
    chk = q.get("check")
    if not chk or chk.get("type") != "number" or not chk.get("valid", True):
        return
    autos = [a.get("auto") for a in q["answers"].values() if a.get("auto")]
    got = [x["got"] for x in autos if x.get("got") is not None]
    chk["disputed"] = False
    if len(autos) >= 2 and not any(x["passed"] for x in autos):
        for i, g in enumerate(got):
            if sum(1 for h in got if close(g, h)) >= 2:
                chk["disputed"] = True
                chk["consensus"] = g
                break


def auto_score(q, a):
    chk = q.get("check")
    if not chk or not chk.get("valid") or chk.get("disputed") or not a.get("auto"):
        return None
    return a["auto"]["score"]


# --------------------------------------------------------------------------- head-to-head rating

def _bt(models, games, iters=200):
    """Bradley-Terry strengths by the MM algorithm. games: [(a, b, score_a)] with score_a in {1, .5, 0}.
    A light prior (one virtual tie with every opponent met) keeps unbeaten models finite."""
    wins = {m: 0.0 for m in models}
    n = {}
    for a, b, sa in games:
        wins[a] += sa
        wins[b] += 1 - sa
        n[(a, b)] = n.get((a, b), 0) + 1
        n[(b, a)] = n.get((b, a), 0) + 1
    for (a, b) in list(n):
        if a < b:                                     # the prior: +1 tie per pair that met
            wins[a] += .5; wins[b] += .5
            n[(a, b)] += 1; n[(b, a)] += 1
    opp = {m: [(o, c) for (x, o), c in n.items() if x == m] for m in models}
    p = {m: 1.0 for m in models}
    for _ in range(iters):
        new = {}
        for m in models:
            den = sum(c / (p[m] + p[o]) for o, c in opp[m])
            new[m] = wins[m] / den if den else p[m]
        g = math.exp(sum(math.log(v) for v in new.values() if v > 0) / max(1, len(new)))
        new = {m: (v / g if v > 0 else 1e-6) for m, v in new.items()}
        delta = max(abs(new[m] - p[m]) for m in models)
        p = new
        if delta < 1e-6:
            break
    return {m: 1000 + 400 * math.log10(max(p[m], 1e-6)) for m in models}


def pairwise_summary(state, boot=200):
    """Head-to-head results: Elo-style rating (Bradley-Terry), 95% interval and rank range from a bootstrap
    over the comparisons, win rates, and the head-to-head matrix."""
    models = state["config"]["models"]
    games, first_won, decided, h2h = [], 0, 0, {}
    for q in state.get("questions") or []:
        for c in q.get("comparisons") or []:
            w = c.get("winner")
            if w is None:
                continue
            a, b = c["a"], c["b"]
            sa = 1.0 if w == a else 0.0 if w == b else 0.5
            games.append((a, b, sa))
            for x, y, sx in ((a, b, sa), (b, a, 1 - sa)):
                h = h2h.setdefault(x, {}).setdefault(y, {"w": 0, "l": 0, "t": 0})
                h["w" if sx == 1 else "l" if sx == 0 else "t"] += 1
            if c.get("judge") and w != "tie":
                decided += 1
                first_won += w == c.get("first")
    if not games:
        return None
    key = (len(games), tuple(models))
    cache = state.get("_pairwise_cache")
    if cache and cache.get("key") == list(key[:1]) + list(key[1]):
        return cache["summary"]
    played = [m for m in models if any(m in (a, b) for a, b, _ in games)]
    elo = _bt(played, games)
    rnd = random.Random(len(games))                   # stable intervals for the same data
    samples = {m: [] for m in played}
    ranks = {m: [] for m in played}
    for _ in range(boot):
        res = _bt(played, [games[rnd.randrange(len(games))] for _ in games], iters=60)
        order = sorted(played, key=lambda m: -res[m])
        for i, m in enumerate(order):
            samples[m].append(res[m])
            ranks[m].append(i + 1)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]

    ratings = []
    for m in played:
        rec = {"w": 0, "l": 0, "t": 0}
        for o in h2h.get(m, {}).values():
            for k in rec:
                rec[k] += o[k]
        g = rec["w"] + rec["l"] + rec["t"]
        ratings.append({"model": m, "elo": round(elo[m]), "lo": round(pct(samples[m], .025)), "hi": round(pct(samples[m], .975)),
                        "rank_lo": pct(ranks[m], .025), "rank_hi": pct(ranks[m], .975),
                        "games": g, "wins": rec["w"], "losses": rec["l"], "ties": rec["t"],
                        "win_rate": _r(100.0 * (rec["w"] + .5 * rec["t"]) / g, 1) if g else None})
    ratings.sort(key=lambda x: -x["elo"])
    summary = {"ratings": ratings, "h2h": h2h, "comparisons": len(games),
               "ties": sum(1 for _, _, x in games if x == .5),
               "first_shown_won_pct": _r(100.0 * first_won / decided, 0) if decided else None}
    state["_pairwise_cache"] = {"key": list(key[:1]) + list(key[1]), "summary": summary}
    return summary


def _mean_ci(vals, boot=400, seed=0):
    """95% bootstrap interval of a mean (None with fewer than 3 values)."""
    if len(vals) < 3:
        return None, None
    rnd = random.Random(seed + len(vals))
    means = sorted(sum(vals[rnd.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(boot))
    return means[int(.025 * (boot - 1))], means[int(.975 * (boot - 1))]


def score_run(state):
    s = settings(state)
    tw, aw = float(s["time_weight"]), float(s["auto_weight"])
    models = state["config"]["models"]
    qs = state.get("questions") or []
    for q in qs:
        chk = q.get("check")
        if chk and chk.get("type") == "number" and chk.get("valid"):
            for a in q["answers"].values():      # cheap + deterministic: re-run with the current parser
                a["auto"] = check_number(chk["expected"], a.get("text", ""))
        mark_disputes(q)

    # ---- 1. collect raw judgements
    given = defaultdict(list)                       # judge -> [raw scores]
    for q in qs:
        for a in q["answers"].values():
            for j, jd in (a.get("judgements") or {}).items():
                if jd.get("score") is not None:
                    given[j].append(jd["score"])
    all_scores = [v for vals in given.values() for v in vals]
    G, S = (_mean(all_scores) or 5.0), (_sd(all_scores) or 1.0)
    jstat = {j: {"mean": _mean(v), "sd": _sd(v), "n": len(v)} for j, v in given.items()}

    def norm(j, v):
        if not s["normalize_judges"]:
            return v
        st = jstat[j]
        if st["n"] < 3:
            return v
        z = (v - st["mean"]) / st["sd"] * S if st["sd"] > 0.5 else (v - st["mean"])
        return max(0.0, min(10.0, G + z))

    for q in qs:
        for a in q["answers"].values():
            for j, jd in (a.get("judgements") or {}).items():
                jd["adjusted"] = None if jd.get("score") is None else round(norm(j, jd["score"]), 2)

    # ---- 2. judge reliability (agreement with auto-checks, else with the other judges)
    pairs = defaultdict(lambda: ([], []))           # judge -> (its scores, truth)
    auto_pairs = defaultdict(lambda: ([], []))
    for q in qs:
        for a in q["answers"].values():
            js = {j: jd["adjusted"] for j, jd in (a.get("judgements") or {}).items() if jd.get("adjusted") is not None}
            auto = auto_score(q, a)
            for j, v in js.items():
                others = [w for k, w in js.items() if k != j]
                truth = auto if auto is not None else (_mean(others) if others else None)
                if truth is not None:
                    pairs[j][0].append(v)
                    pairs[j][1].append(truth)
                if auto is not None:
                    raw = a["judgements"][j]["score"]
                    auto_pairs[j][0].append(raw)
                    auto_pairs[j][1].append(auto)
    weights, judges = {}, []
    for j in models:
        mine, truth = pairs[j] if j in pairs else ([], [])
        c = _corr(mine, truth)
        k = len(mine)
        # shrink towards 1.0 when there is little evidence
        w = 1.0 if c is None else max(0.1, (k * max(0.0, c) + 3 * 1.0) / (k + 3))
        weights[j] = w if s["weight_judges"] else 1.0
        am, at = auto_pairs[j] if j in auto_pairs else ([], [])
        # "agrees with the check": judge gave >= 5 to a passing answer or < 5 to a failing one
        agree = [1 if (x >= 5) == (t >= 5) else 0 for x, t in zip(am, at)]
        st = jstat.get(j, {"mean": None, "sd": 0, "n": 0})
        judges.append({
            "model": j, "n": st["n"], "leniency": _r(st["mean"]), "spread": _r(st["sd"]),
            "agreement": _r(c), "agreement_n": k,
            "check_agreement": _r(100.0 * sum(agree) / len(agree), 0) if agree else None,
            "check_n": len(agree), "weight": _r(weights[j]),
        })

    # ---- 3. answer scores
    agg = {m: {"quality": [], "speed": [], "final": [], "times": [], "areas": defaultdict(list),
               "auto": [], "judge": [], "asked": 0} for m in models}
    area_set = []
    for q in qs:
        if q["area"] not in area_set:
            area_set.append(q["area"])
        if q.get("author") in agg:
            agg[q["author"]]["asked"] += 1
        times = [a["metrics"].get("answer_s") for a in q["answers"].values() if a["metrics"].get("answer_s") is not None]
        tmin = min(times) if times else 0
        q_scores = []
        for m, a in q["answers"].items():
            jd = [(j, d["adjusted"]) for j, d in (a.get("judgements") or {}).items() if d.get("adjusted") is not None]
            wsum = sum(weights.get(j, 1.0) for j, _ in jd)
            judge_q = sum(weights.get(j, 1.0) * v for j, v in jd) / wsum if jd and wsum else None
            raw_q = _mean([d["score"] for d in (a.get("judgements") or {}).values() if d.get("score") is not None])
            auto = auto_score(q, a)
            if auto is not None and judge_q is not None:
                quality = aw * auto + (1 - aw) * judge_q
            else:
                quality = judge_q if judge_q is not None else auto
            t = a["metrics"].get("answer_s")
            speed = 0.0 if t is None else 10.0 * (tmin + 0.05) / (t + 0.05)
            final = None if quality is None else (1 - tw) * quality + tw * speed
            a.update({"judge_raw": _r(raw_q), "judge_score": _r(judge_q), "auto_score": _r(auto),
                      "quality": _r(quality), "speed": _r(speed), "final": _r(final)})
            if m not in agg:
                continue
            g = agg[m]
            if t is not None:
                g["times"].append(t)
            if auto is not None:
                g["auto"].append(auto)
            if judge_q is not None:
                g["judge"].append(judge_q)
            if final is not None:
                q_scores.append(final)
                g["quality"].append(quality)
                g["speed"].append(speed)
                g["final"].append(final)
                g["areas"][q["area"]].append(final)
        q["avg_score"] = _r(_mean(q_scores))

    board = []
    for m in models:
        g = agg[m]
        lo, hi = _mean_ci(g["final"], seed=models.index(m))
        board.append({
            "model": m, "final": _r(_mean(g["final"])), "final_lo": _r(lo), "final_hi": _r(hi),
            "quality": _r(_mean(g["quality"])),
            "auto": _r(_mean(g["auto"])), "auto_n": len(g["auto"]),
            "judge": _r(_mean(g["judge"])),
            "speed": _r(_mean(g["speed"])), "avg_time_s": _r(_mean(g["times"])),
            "answered": len(g["final"]), "asked": g["asked"],
            "judge_leniency": _r(jstat[m]["mean"]) if m in jstat else None,
            "judge_weight": _r(weights.get(m)),
            "areas": {a: _r(_mean(v)) for a, v in g["areas"].items()},
        })
    board.sort(key=lambda b: (b["final"] is None, -(b["final"] or 0)))
    area_board = {}
    for a in area_set:
        vals = sorted([(b["model"], b["areas"][a]) for b in board if b["areas"].get(a) is not None], key=lambda x: -x[1])
        area_board[a] = {"best": vals[0][0] if vals else None, "avg": _r(_mean([v for _, v in vals]))}
    checks = [q.get("check") for q in qs if q.get("check")]
    state["summary"] = {
        "leaderboard": board, "areas": area_set, "area_board": area_board, "judges": judges,
        "panel": {"mean": _r(G), "sd": _r(S)},
        "pairwise": pairwise_summary(state),
        "checks": {"questions": len(qs), "with_check": sum(1 for c in checks if c.get("valid") and not c.get("disputed")),
                   "disputed": sum(1 for c in checks if c.get("disputed")),
                   "invalid": sum(1 for c in checks if not c.get("valid"))},
    }
    return state
