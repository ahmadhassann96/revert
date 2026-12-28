# analysis_x33.py — tables and verdicts of the two follow-ups. Scorers, intervals and the damage rule are those of the combined run
#   python analysis_x33.py --out OUT      -> report_x33.txt, summary_x33.json
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_x26 as A26, analysis_x27 as A27, analysis_x32 as A32
import run33 as R
R32, N, X30, Q, AX = R.R32, R.N, R.R32.X30, R.Q, A32.AX
rows = lambda d: {r["job"]: r for r in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json"))))}
pc = lambda v: "-" if v is None else f"{100 * v:.1f}"; ds = lambda D: f"{100 * D['d']:+.1f} [{100 * D['lo']:+.1f}, {100 * D['hi']:+.1f}]"


def scorer(I):
    """{read: function row -> 0/1}, the readers of the combined run"""
    near = {d["id"]: d for k in ("near", "drug", "dose", "gc", "gc2", "tab", "ste") for d in I[k]}; dose = {d["id"]: d for d in I["D"]["confirm"] + I["facts"]}; fresh = {d["id"]: d for d in I["fresh"]}; gold = {d["id"]: d["gold"] for d in I["gsm"]}; dev = {d["id"]: d for d in I["dev"]}
    n, c = lambda x: int(N.right(near[x["id"]], x["text"])), lambda D: lambda x: int(AX.classify(D[x["id"]], x["text"], "THINK")["cls"] == "right"); g = lambda x: (lambda v: int(v is not None and abs(v - gold[x["id"]]) < 1e-6))(Q.parse_answer(x["text"]))
    return dict({k: n for k in ("D360", "GC", "GC2", "TAB", "NEARF", "DRUGF", "STE")}, NOTEF=c(dose), FACTF=c(dose), NOTET=c(dev), FRESHF=lambda x: int(X30.right(fresh[x["id"]], x["text"])), GSMW=g, GSMT=g, GSMH=g)


def collect(out):
    I, cfg = R.load_items(out), json.load(open(os.path.join(out, "config.json"))); new, old = rows(os.path.join(out, "results")), rows(os.path.join(out, "old_results")); f = scorer(I); C = {}
    for J, tag in ((old, "old"), (new, "new")):
        for j, r in J.items():
            p = j.split("__")
            if r.get("skipped") or (p[0] in ("SW", "PICK", "LAB", "IFE", "MMLUT", "TRN", "NEWF") or p[0].startswith("GEN") or len(p) == 1) and j not in ("UX", "UNEW"):
                continue
            if j in ("UX", "UNEW"):
                for x in r["rows"]:
                    if x["set"] in f:
                        C.setdefault((x["set"], "U"), {})[x["id"]] = f[x["set"]](x)
            elif p[1] == "U":
                C[p[0], "U"] = {x["id"]: f[p[0]](x) for x in r["rows"]}
            else:
                v = r.get("variant"); C["NOTEF" if p[0] == "CHK" else p[0], p[2] + ("@K4" if v == R.CUT else "")] = {x["id"]: f["NOTEF" if p[0] == "CHK" else p[0]](x) for x in r["rows"]}
    ids = lambda t: sorted({"GSMT": [d["id"] for d in I["gsm"]], "NOTET": [d["id"] for d in I["dev"]], "GSMW": [d["id"] for d in I["gsm"]], "NOTEF": [d["id"] for d in I["D"]["confirm"]]}[t])
    for t in ("GSMT", "NOTET", "GSMW", "NOTEF"):                   # filed answers of the untouched model and of run 30, question by question
        for src in (I["D"]["filed"], I["filed32"]):
            for a, s in src.get(t, {}).items():
                if (a == "U" or a.startswith("R30")) and len(s) == len(ids(t)):
                    C.setdefault((t, a), dict(zip(ids(t), (int(z) for z in s))))
    return I, cfg, new, old, C


def pair(C, t, A, B):
    """A: list of arms; B: one arm or a list, on the questions both have"""
    A = [a for a in A if (t, a) in C]; B = [b for b in ([B] if isinstance(B, str) else B) if (t, b) in C]
    if not A or not B:
        return None
    ids = sorted(set.intersection(*[set(C[t, a]) for a in A + B])); arr = lambda a: np.array([C[t, a][i] for i in ids], float); D = A27.compare([arr(a) for a in A], [arr(b) for b in B]); D.update(arms=A, share=[round(float(arr(a).mean()), 4) for a in A], base=round(float(np.mean([arr(b).mean() for b in B])), 4)); return D


def words(x):
    return len(x["trace"].split())


def test1(C, new, old, S):
    ar = lambda k: [f"{k}_s{s}" for s in S]; A, L = {}, []; P = {k: pair(C, "STE", ar(a), b) for k, a, b in (("N-U", "N", "U"), ("C-U", "C", "U"))}; P["C-N"] = pair(C, "STE", ar("C"), ar("N"))
    fast = [np.mean(list(C["D360", a].values())) for a in ar("N") if ("D360", a) in C]; d = P["N-U"]; n = len(d["arms"]) if d else 0
    crosses = "NOT ASSESSABLE" if n < 2 or not fast else "NOT TESTABLE (the facts were not learned in fast mode)" if np.mean(fast) < 0.80 else "CROSSES OVER" if d["d"] >= 0.10 and d["lo"] > 0 and min(d["per_seed"]) > 0 else "DOES NOT CROSS OVER" if d["hi"] < 0.10 else "UNCLEAR"
    shape = {}
    for a in ["U"] + ar("C") + ar("N"):
        r = new.get("STE__U" if a == "U" else f"STE__{R.NOCUT}__{a}")
        if r and not r.get("skipped"):
            ok = [x for x in r["rows"] if C["STE", a][x["id"]]]; shape[a] = dict(right=len(ok), of=len(r["rows"]), median_words=float(np.median([words(x) for x in r["rows"]])), finished=round(float(np.mean([bool(x["closed"]) for x in r["rows"]])), 4), right_with_50_words=sum(words(x) >= 50 for x in ok))
    s = [shape[a] for a in ar("N") if a in shape]; real = sum(x["right_with_50_words"] for x in s) / max(1, sum(x["right"] for x in s)); how = "" if crosses != "CROSSES OVER" else ", in real thinking" if real >= 0.5 else ", but mostly by answering the fast way"
    d = P["C-N"]; help_ = "NOT ASSESSABLE" if not d or len(d["arms"]) < 2 or n < 2 else "THE PRACTICE HELPS" if d["d"] >= 0.10 and d["lo"] > 0 else "THE PRACTICE HURTS" if d["d"] <= -0.10 and d["hi"] < 0 else "NO LARGE DIFFERENCE" if d["lo"] > -0.10 and d["hi"] < 0.10 else "UNCLEAR"
    H = pair({("GSMH", a): v for (t, a), v in C.items() if t == ("GSMH" if a[0] == "N" else "GSMT")}, "GSMH", ar("N"), "U"); hc = pair({("GSMH", a): {i: x for i, x in v.items() if i in C.get(("GSMH", (H or {"arms": [""]})["arms"][0]), {})} for (t, a), v in C.items() if t == "GSMT"}, "GSMH", ar("C"), "U") if H else None
    A.update(crosses=crosses + how + (" (PROVISIONAL, 2 of 3 trainings)" if n == 2 else ""), practice=help_, pairs=P, shape=shape, thinking_maths=H, thinking_maths_with_practice=hc)
    L += ["TEST 1: DO TAUGHT FACTS REACH THINKING MODE WITHOUT ANY THINKING PRACTICE?", "", f"ANSWER: {A['crosses']}", f"does the thinking practice change it: {help_}", "", "96 steroid and cortisol questions, thinking mode, no sheet, % right"]
    L += [f"  {k}: {pc(np.mean([shape[a]['right'] / shape[a]['of'] for a in v]))} ({', '.join(pc(shape[a]['right'] / shape[a]['of']) for a in v)}) | words of thinking, median {[shape[a]['median_words'] for a in v]} | thinking finished {[pc(shape[a]['finished']) for a in v]} | right answers with 50 words of thinking or more {[shape[a]['right_with_50_words'] for a in v]}" for k, v in (("untouched", ["U"]), ("with thinking practice (C)", ar("C")), ("without (N)", ar("N"))) for v in [[a for a in v if a in shape]] if v]
    L += ["", "differences in points [95% interval over the questions]"] + [f"  {k}: {ds(d)} | each training {[pc(x) for x in d['per_seed']]}" for k, d in P.items() if d]
    L += ["", f"were the facts learned in fast mode: 720 dose questions N {[pc(np.mean(list(C['D360', a].values()))) for a in ar('N') if ('D360', a) in C]}, C {[pc(np.mean(list(C['D360', a].values()))) for a in ar('C') if ('D360', a) in C]} | 144 notes N {[pc(np.mean(list(C['NOTEF', a].values()))) for a in ar('N') if ('NOTEF', a) in C]}"]
    L += [f"is thinking mode still healthy: 100 maths questions, without practice {pc(np.mean(H['share']))} ({', '.join(map(pc, H['share']))}), untouched {pc(H['base'])}, difference {ds(H)}: {A27.damage(H, 0.10)}" + (f" | with practice {pc(np.mean(hc['share']))}" if hc else "") if H else "thinking maths: not read"]
    return A, L


def test2(C, new, old, I, S):
    ar = [f"C_s{s}@K4" for s in S]; no = [f"C_s{s}" for s in S]; P, dam, L = {}, {}, []; lim = {k: m for k, m in A32.LIMIT.items() if k != "IFE"}
    try:                                                           # instruction following needs its own checker, all arms together
        J = {j: dict(r, arm=r["arm"] + ("@K4" if j in new else "")) for D in (old, new) for j, r in D.items() if j.startswith("IFE__") and not r.get("skipped")}; c, bad = A26.score_ifeval(J, I); w = sorted(d["id"] for d in I["ife"]); u = I["D"]["filed"].get("IFE", {}).get("U", "")
        note = f"{len(bad)} prompts could not be checked" if bad else None
        if len(u) == len(w) and not bad:
            C.update({("IFE", a): v for a, v in c.items()}); C["IFE", "U"] = dict(zip(w, (int(z) for z in u)))
    except Exception as e:
        note = f"IFEval not scored here: {type(e).__name__}"
    for t, m in {**lim, "IFE": A32.LIMIT["IFE"], "GC2": 0.10, "GC2_down": 0.15, "TAB": 0.10}.items():
        if t == "GC2_down":
            dn = {x["id"] for x in I["gc2"] if not x["up"]}; C.update({("GC2_down", a): {i: x for i, x in v.items() if i in dn} for (r, a), v in list(C.items()) if r == "GC2"})
        P[t] = pair(C, t, ar, "U"); q = P[t]; dam[t] = "NOT ASSESSABLE" if not q or len(q["arms"]) < 2 else "NOT TESTABLE (the untouched model is under 20%)" if t.startswith("GC2") and q["base"] < 0.20 else A27.damage(q, m)
    n360 = [np.mean([v for i, v in C["D360", a].items() if i in {d["id"] for d in I["dose"] if d["set"] == "ev"}]) for a in ar if ("D360", a) in C]; notes = pair(C, "NOTEF", ar, [f"R30_s{s}" for s in S])
    V = {"1 notes, against run 30 (known before this test)": "BETTER" if notes and notes["d"] >= 0.10 and notes["lo"] > 0 else "NOT SHOWN", "2 shared 360, at least 93.7%": "NOT ASSESSABLE" if len(n360) < 2 else "KEPT" if np.mean(n360) >= 0.937 else "LOST",
         "3 eight side-effect tests": (lambda z: "A LARGE LOSS" if "LARGE DAMAGE" in z else "NOT ASSESSABLE" if "NOT ASSESSABLE" in z else "LITTLE DAMAGE" if all(x.startswith("LITTLE") for x in z) else "OPEN")([dam[t] for t in A32.LIMIT]),
         "4 new glucose and calcium, all 320": dam["GC2"], "4b mg/dL to mmol/L, 160": dam["GC2_down"], "5 new tablet questions, 192": dam["TAB"]}
    z = list(V.values()); all_ = "NOT ASSESSABLE" if "NOT ASSESSABLE" in z else "THE CUT VERSION WORKS" if z[0] == "BETTER" and z[1] == "KEPT" and z[2] == "LITTLE DAMAGE" and all(x.startswith("LITTLE") for x in z[3:]) else "NOT ACHIEVED" if z[1] == "LOST" or z[2] == "A LARGE LOSS" or "LARGE DAMAGE" in z[3:] else "PARTLY"
    if all_ != "NOT ASSESSABLE" and len(n360) == 2:
        all_ = "PROVISIONAL (2 of 3 trainings): " + all_
    L += ["TEST 2: THE COMBINED VERSION WITH THE CUT", "", f"ANSWER: {all_}"] + [f"  {k}: {v}" for k, v in V.items()] + ["", f"instruction checker: {note or 'ready'}", "", "% right, mean (trainings) | untouched | with the cut | without the cut"]
    NM = dict(A32.NAMES, D360="our 720 dose questions", GC2="new glucose and calcium (320)", GC2_down="  of these, mg/dL to mmol/L (160)", TAB="new tablet questions (192)"); av = lambda t, X: (lambda v: f"{pc(np.mean(v))} ({', '.join(map(pc, v))})" if v else "-")([np.mean(list(C[t, a].values())) for a in X if (t, a) in C])
    L += [f"  {NM[t]} | {av(t, ['U'])} | {av(t, ar)} | {av(t, no)}" for t in ("NOTEF", "D360", *A32.LIMIT, "GC2", "GC2_down", "TAB")] + [f"  the shared 360 with the cut: {pc(np.mean(n360)) if n360 else '-'}", "", "with the cut, against the untouched model [95% interval over the questions]"] + [f"  {NM[t]}: {ds(d)} | each training {[pc(x) for x in d['per_seed']]} | {dam[t]}" for t, d in P.items() if d]
    kd = {d["id"]: d.get("kind") or f"{d['fact']}, {'mmol/L to mg/dL' if d['up'] else 'mg/dL to mmol/L'}" for d in I["gc2"] + I["tab"]}; L += ["", "new questions by kind: untouched | with the cut | without"] + [f"  {k}: " + " | ".join(pc(np.mean(v)) if (v := [x for a in X for i, x in C.get((t, a), {}).items() if kd[i] == k]) else "-" for X in (["U"], ar, no)) for t in ("GC2", "TAB") for k in dict.fromkeys(kd[d["id"]] for d in I[t.lower()])]
    return dict(overall=all_, lines=V, damage=dam, pairs=P, notes_vs_run30=notes, shared360=[float(x) for x in n360], ifeval_note=note), L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); o = ap.parse_args().out; I, cfg, new, old, C = collect(o); S = cfg["SEEDS"]
    A, L = test1(C, new, old, S) if cfg["TEST"] == 1 else test2(C, new, old, I, S); sk = {j: r["skipped"][:200] for j, r in new.items() if r.get("skipped")}; A.update(skipped=sk, adapters_check={j: r.get("same_as_filed") for j, r in new.items() if j.startswith("CHK")}, minutes={j: r["minutes"] for j, r in new.items()}, training={j: {k: r.get(k) for k in ("n_dose", "dose_steps", "sets", "skipped_steps", "steps_out_of_memory", "train_minutes", "loss_curve")} for j, r in new.items() if "loss_curve" in r})
    t = "\n".join((["REHEARSAL WITH A RANDOM MODEL: MEANS NOTHING"] if cfg["SMOKE"] else []) + L + ["", f"attached adapters give their filed answers: {A['adapters_check']}", f"skipped: {sk or 'nothing'}", f"minutes: {A['minutes']}"]); print(t)
    open(os.path.join(o, "report_x33.txt"), "w").write(t + "\n"); json.dump(A, open(os.path.join(o, "summary_x33.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
