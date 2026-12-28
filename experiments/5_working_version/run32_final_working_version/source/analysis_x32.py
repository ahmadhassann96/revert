# analysis_x32.py — tables and verdict of the combined version. Scorers, intervals and the damage rule are the frozen code of runs 26 to 30.
#   python analysis_x32.py --out OUT      -> report_x32.txt, summary_x32.json
import argparse, glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_x26 as A26
import analysis_x27 as A27
import run32 as R
R30, R27, N, X30, Q, AX = R.R30, R.R27, R.N, R.X30, R.Q, A27.AX if hasattr(A27, "AX") else __import__("analysis_x20")
NAMES = dict(NOTEF="144 notes (the main test)", NEWF="64 notes with dose patterns never trained on", D360_ev="the shared 360 dose questions", D360_new="our other 360 dose questions", GC="120 glucose and calcium conversions", GC_back="  of these, mg/dL to mmol/L (60)", FACTF="200 questions on 10 sheet facts never taught", NEARF="unit facts next to the practice", DRUGF="taught drugs, no MME asked", FRESHF="12 fresh unit facts",
             GSMW="maths, fast", GSMT="maths, thinking", NOTET="notes + sheet, thinking", IFE="following instructions", MMLUT="general knowledge, thinking", TRN="96 taught questions, thinking, no sheet")
LIMIT = dict(GSMW=0.10, GSMT=0.10, IFE=0.10, NOTET=0.15, FACTF=0.10, NEARF=0.10, DRUGF=0.10, FRESHF=0.10)      # run 30's tests and limits, without MMLUT and UNITT
V2_360 = 0.967                                                      # our run 3: mean of five trainings on the shared 360


def sign(x, y):
    """two-sided sign test over questions; x, y: per question right counts of the paired seeds"""
    b, c = int((x > y).sum()), int((x < y).sum()); n = b + c
    return b, c, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def load(out):
    J = {r["job"]: r for r in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "results", "*.json"))))}; return R.load_items(out), json.load(open(os.path.join(out, "config.json"))), J


def analyse(out):
    I, cfg, J = load(out); done = {j: r for j, r in J.items() if not r.get("skipped")}; smoke = cfg["SMOKE"]; D = I["D"]; arr = lambda s: np.array([int(c) for c in s], float)
    A = dict(freeze=cfg.get("FREEZE_32"), skipped={j: r["skipped"][:200] for j, r in J.items() if r.get("skipped")}, labels={k: done.get("LAB", {}).get(k) for k in ("n", "kept", "checked_afterwards", "right_afterwards", "kept_by_fact")}, pick={k: done.get("PICK", {}).get(k) for k in ("variant", "seeds", "table")},
             training={j: {k: r.get(k) for k in ("n_dose", "dose_steps", "skipped_steps", "steps_out_of_memory", "steps_run_twice", "train_minutes", "loss_curve")} for j, r in done.items() if "loss_curve" in r}, minutes={j: r["minutes"] for j, r in done.items()})
    reads = {}                                                     # (read, arm) -> rows; arm C_s201, B_s201, U; "C30_s201" = at run 30's own setting
    for j, r in done.items():
        if j.count("__") == 2 and not j.startswith("SW"):
            t, v, a = j.split("__"); reads[t, a if v == "PICK" else a[0] + "30" + a[1:]] = r["rows"]
    if "TRN__U" in done:
        reads["TRN", "U"] = done["TRN__U"]["rows"]
    for x in done.get("UX", {}).get("rows", []):
        if not x["set"].startswith("SW"):
            reads.setdefault((x["set"], "U"), []).append(x)
    dose, near = {d["id"]: d for d in D["confirm"] + I["facts"] + I["new"]}, {d["id"]: d for d in I["near"] + I["drug"] + I["dose"] + I["gc"] + [x for x in I["trn"] if not x["fact"].startswith("mme")]}; fresh = {d["id"]: d for d in I["fresh"]}
    ok = lambda x: int(X30.right(fresh[x["id"]], x["text"]) if x["id"] in fresh else N.right(near[x["id"]], x["text"]) if x["id"] in near else AX.classify(dose[x["id"]], x["text"], "THINK")["cls"] == "right")
    C, note = A26.score(out, {f"{t}__{a}": dict(read=t, arm=a, rows=v) for (t, a), v in reads.items() if t in ("GSMW", "GSMT", "NOTET", "MMLUT", "IFE")}, I)
    for (t, a), v in reads.items():
        if t not in ("GSMW", "GSMT", "NOTET", "MMLUT", "IFE"):
            C.setdefault(t, {})[a] = {x["id"]: ok(x) for x in v}
    which = {d["id"]: d["set"] for d in I["dose"]}
    for a, c in C.pop("D360", {}).items():
        for s in ("ev", "new"):
            C.setdefault("D360_" + s, {})[a] = {i: x for i, x in c.items() if which[i] == s}
    back = {x["id"] for x in I["gc"] if not x["up"]}
    if "GC" in C:
        C["GC_back"] = {a: {i: x for i, x in c.items() if i in back} for a, c in C["GC"].items()}
    F = {}
    for src in (D["filed"], I["filed32"]):
        for t in NAMES:
            F.setdefault(t, {}).update({a: arr(s) for a, s in src.get(t, {}).items() if a == "U" or a.startswith("R30")})
    for t, v in C.items():
        if t in NAMES:
            F.setdefault(t, {}).update({a: arr([c[i] for i in sorted(c)]) for a, c in v.items()})
    if smoke:
        F = {t: {a: x[:6] for a, x in v.items()} for t, v in F.items()}
    if note:
        F["IFE"] = {a: v for a, v in F.get("IFE", {}).items() if v.size == F["IFE"]["U"].size}
    S = cfg["SEEDS"]; have = lambda t, P: [s for s in S if f"{P}_s{s}" in F.get(t, {})]; g = lambda t, P, ss: [F[t][f"{P}_s{s}"] for s in ss]; A["ifeval_note"] = note
    A["share"] = {t: {a: round(float(x.mean()), 4) for a, x in sorted(v.items())} for t, v in F.items() if v}; A["diffs"], A["signs"], L = {}, {}, {}

    def against(t, P, B):
        """paired by question; paired by seed where the other side has seeds"""
        ss = [s for s in have(t, P) if B == "U" and "U" in F[t] or s in have(t, B)]
        if not ss or F[t][f"{P}_s{ss[0]}"].size != (F[t]["U"] if B == "U" else F[t][f"{B}_s{ss[0]}"]).size:
            return None
        X, Y = g(t, P, ss), [F[t]["U"]] * len(ss) if B == "U" else g(t, B, ss); d = A27.compare(X, [F[t]["U"]] if B == "U" else Y); d["seeds"] = ss; d["ahead"] = [bool(x.mean() > y.mean()) for x, y in zip(X, Y)]; d["sign"] = sign(sum(X), sum(Y)); A["diffs"][f"{t}: {P} - {B}"] = d; return d

    for t in NAMES:
        for P, B in (("C", "U"), ("B", "U"), ("C", "R30"), ("B", "R30"), ("C", "B"), ("C30", "R30"), ("B30", "R30"), ("C", "C30")):
            against(t, P, B)
    d = A["diffs"]; v = d.get("NOTEF: C - R30"); n = len(v["seeds"]) if v else 0
    L["1 notes, against run 30"] = "NOT ASSESSABLE" if n < 2 else "BETTER" if v["d"] >= 0.10 and v["sign"][2] < 0.05 and all(v["ahead"]) and v["sign"][0] > v["sign"][1] else "WORSE" if v["d"] < 0 and v["sign"][2] < 0.05 else "NO CLEAR DIFFERENCE"
    x = [A["share"]["D360_ev"][f"C_s{s}"] for s in have("D360_ev", "C")]; L["2 shared 360, against our 96.7%"] = "NOT ASSESSABLE" if len(x) < 2 else "KEPT" if np.mean(x) >= V2_360 - 0.03 else "LOST"
    A["damage"] = {t: (A27.damage(d[f"{t}: C - U"], m) if f"{t}: C - U" in d and len(d[f"{t}: C - U"]["seeds"]) >= 2 else "NOT ASSESSABLE") for t, m in LIMIT.items()}; z = list(A["damage"].values())
    L["3 side effects, eight tests, the damage rule"] = "A LARGE LOSS" if "LARGE DAMAGE" in z else "NOT ASSESSABLE" if "NOT ASSESSABLE" in z else "LITTLE DAMAGE" if all(q.startswith("LITTLE") for q in z) else "OPEN"
    gcl = lambda t, m: "NOT ASSESSABLE" if f"{t}: C - U" not in d or len(d[f"{t}: C - U"]["seeds"]) < 2 else "NOT TESTABLE (the untouched model is under 20%)" if F[t]["U"].mean() < 0.20 and not smoke else A27.damage(d[f"{t}: C - U"], m)
    L["4a glucose and calcium, all 120"], L["4b the direction run 30 broke, mg/dL to mmol/L, 60"] = gcl("GC", 0.10), gcl("GC_back", 0.15)
    k = L.values(); A["lines"] = L; w = list(k)
    A["overall"] = "NOT ASSESSABLE" if any(q == "NOT ASSESSABLE" for q in w) else "THE COMBINED VERSION WORKS" if w[0] == "BETTER" and w[1] == "KEPT" and w[2] == "LITTLE DAMAGE" and all(q.startswith(("LITTLE", "NOT TESTABLE")) for q in w[3:]) else "NOT ACHIEVED" if w[0] == "WORSE" or w[1] == "LOST" or w[2] == "A LARGE LOSS" or "LARGE DAMAGE" in w[3:] else "PARTLY"
    if n == 2 and A["overall"] != "NOT ASSESSABLE":
        A["overall"] = "PROVISIONAL (2 of 3 seeds): " + A["overall"]
    k = d.get("TRN: C - U"); A["reaches_thinking"] = "NOT ASSESSABLE" if not k or len(k["seeds"]) < 2 else "YES" if k["d"] >= 0.10 and k["lo"] > 0 else "MADE WORSE" if k["d"] <= -0.10 and k["hi"] < 0 else "NOT SHOWN"
    trn, A["transfer"] = {x["id"] for x in I["trn"]}, {}
    fast = {a: {**C.get("NOTEF", {}).get(a, {}), **C.get("D360_new", {}).get(a, {}), **(C.get("TRNF", {}).get(a, {}) if a == "U" else {})} for a in ["U"] + [f"{p}_s{s}" for p in "CB" for s in S]}
    note_ids = {x["id"] for x in D["confirm"]}; mean = lambda c, f: round(float(np.mean([v for i, v in c.items() if f(i)])), 4) if any(f(i) for i in c) else None
    for a, c in fast.items():
        t = C.get("TRN", {}).get(a, {}); c = {i: v for i, v in c.items() if i in trn}
        if c or t:
            A["transfer"][a] = {f"{w}, {m}": mean(q, f) for w, f in (("notes", lambda i: i in note_ids), ("steroids", lambda i: i not in note_ids)) for m, q in (("fast", c), ("thinking", t))}
            r = reads.get(("TRN", a), []); A["transfer"][a]["thinking finished"] = round(float(np.mean([bool(x["closed"]) for x in r])), 4) if r else None
    gc = {x["id"]: f"{x['fact']}, {'mmol/L to mg/dL' if x['up'] else 'mg/dL to mmol/L'}" for x in I["gc"]}; A["gc_by_direction"] = {w: {a: mean(c, lambda i: gc[i] == w) for a, c in C.get("GC", {}).items()} for w in dict.fromkeys(gc.values())}
    A["old_14"] = {f: {a: [sum(c[x["id"]] for x in I["facts"] if x["fact"].startswith(f) and x["id"] in c), sum(x["fact"].startswith(f) and x["id"] in c for x in I["facts"])] for a, c in C.get("FACTF", {}).items()} for f in ("glucose", "calcium")}
    A["tokens"] = {f"{t}, {a}": round(float(np.mean([x["tokens"] for x in r])), 1) for (t, a), r in reads.items() if t in ("NOTEF", "D360")}
    if smoke:
        A["overall"] += "  [REHEARSAL WITH A RANDOM MODEL: MEANS NOTHING]"
    return A


def report(A):
    p = lambda v: "-" if v is None else f"{100 * v:.1f}"; fam = lambda t, P: [x for a, x in t.items() if a.startswith(P + "_s")]; m = lambda t, P: (lambda v: f"{100 * np.mean(v):.1f} ({', '.join(f'{100 * x:.0f}' for x in v)})" if v else "-")(fam(t, P))
    L = [f"THE COMBINED VERSION | files {A['freeze']}", "", f"OVERALL: {A['overall']}"] + [f"  {k}: {v}" for k, v in A["lines"].items()] + [f"  do facts taught in fast mode reach thinking mode: {A['reaches_thinking']}", ""]
    L += [f"labels: {A['labels']}", f"picked variant: {A['pick']}", ""] + ([f"SKIPPED: {A['skipped']}", ""] if A["skipped"] else []) + ([f"IFEval note: {A['ifeval_note']}"] if A["ifeval_note"] else [])
    L += ["% right, mean (seeds) | untouched | run 30 (filed) | B bare answers | C COMBINED | C at run 30's setting"] + [f"  {NAMES[t]} | {p(v.get('U'))} | {m(v, 'R30')} | {m(v, 'B')} | {m(v, 'C')} | {m(v, 'C30')}" for t, v in ((t, A["share"][t]) for t in NAMES if t in A["share"])]
    L += ["", "side effects, each test:"] + [f"  {NAMES[t]}: {v}" for t, v in A["damage"].items()] + ["", "differences in points [95% interval over questions] | sign test over questions, only where both sides have seeds: better, worse, p | seeds"]
    L += [f"  {k}: {100 * v['d']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}] | {'-' if k.endswith('- U') else f"{v['sign'][0]}, {v['sign'][1]}, {v['sign'][2]:.4f}"} | {v['seeds']}" for k, v in A["diffs"].items()]
    L += ["", "taught questions, fast and thinking (no sheet):"] + [f"  {a}: {v}" for a, v in A["transfer"].items()] + ["", "glucose and calcium by direction:"] + [f"  {k}: {v}" for k, v in A["gc_by_direction"].items()] + [f"  run 30's old questions, right of asked, {k}: {v}" for k, v in A["old_14"].items()]
    return "\n".join(L + ["", f"mean answer length: {A['tokens']}", f"training: {A['training']}", f"minutes: {A['minutes']}"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); o = ap.parse_args().out; A = analyse(o); t = report(A); print(t)
    open(os.path.join(o, "report_x32.txt"), "w").write(t + "\n"); json.dump(A, open(os.path.join(o, "summary_x32.json"), "w"), indent=1, default=str)
