# run33.py — two short follow-ups of the combined version. Uses run32.py, the items, the labels, the untouched model's own answers and the trained adapters of the finished combined run (its output folder is attached)
#   test 1 "no thinking practice":  N_s* = arm C's training without the three thinking-mode practice sets, everything else the same; then thinking mode on 96 other steroid and cortisol questions: untouched, C, N
#   test 2 "the cut":           nothing is trained; C_s* at full-K4 on the shared 360, the eight side-effect tests and new glucose, calcium and tablet questions
#   CHK__<variant>__C_s*            every attached adapter first answers the 144 notes again and must give the filed answers, else it is not used
#   python run33.py verify|run --out OUT [--worker K]
import argparse, glob, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run32 as R32
R27, R26, R29, R30, RB, Q, RD, N = R32.R27, R32.R26, R32.R29, R32.R30, R32.RB, R32.Q, R32.RD, R32.N
jload, freeze_32 = R27.jload, R32.freeze_hash
FROZEN33 = ("data33.json", "run33.py", "analysis_x33.py")
CUT, NOCUT, THINK_SETS = "full-K4", "full-FULL", ("t_gsm", "t_notes", "t_gen")
SHORT2 = ("GC2", "TAB", "D360", "FACTF", "NEARF", "DRUGF", "FRESHF", "GSMW")
HOURS = dict(R32.HOURS, N=1.4, CHK=0.05, UNEW=0.15, STE=0.5, GSMH=0.55, GC2=0.1, TAB=0.1)
N_HALF = 100                                                       # GSMH: the first 100 of the 200 maths questions, in thinking mode


def freeze_hash(d=HERE):
    h = hashlib.sha256(freeze_32(d).encode())
    for n in FROZEN33:
        h.update(n.encode() + b"\n" + RB.canon(os.path.join(d, n)).encode() + b"\n")
    return h.hexdigest()


kind_of = R27.kind_of


def job_list(I, cfg):
    C, A = ([f"{k}_s{s}" for s in cfg["SEEDS"]] for k in "CN"); at = lambda T, v, X: [f"{r}__{v}__{a}" for r in T for a in X]
    if cfg["TEST"] == 1:
        return A[:2] + at(("CHK",), NOCUT, C) + ["STE__U"] + at(("STE",), NOCUT, C) + A[2:] + [j for a in A for j in at(("D360", "NOTEF", "STE"), NOCUT, [a])] + at(("GSMH",), NOCUT, A)
    return at(("CHK",), CUT, C) + ["UNEW"] + at(SHORT2, CUT, C) + at(("GC2", "TAB"), NOCUT, C) + at(("IFE", "GSMT", "NOTET"), CUT, C)


def deps(job, I, cfg):
    p = job.split("__")
    if len(p) < 3 or p[0] == "CHK":
        return []
    return [p[2]] if p[2][0] == "N" else [f"CHK__{NOCUT if cfg['TEST'] == 1 else CUT}__{p[2]}"]


def load_items(out):
    I = R32.load_items(out); X = jload(os.path.join(HERE, "data33.json")); cut = lambda v: v[:3] + v[-3:] if jload(os.path.join(out, "config.json"))["SMOKE"] else v
    I.update({k: cut(v) for k, v in X.items()}); return I


def train_n(M, s, I, cfg, out, log, info):
    """R32.train_job for arm C, minus the thinking-mode sets: same questions, targets, number of dose steps, fast-mode practice, learning rate and seeds"""
    E = [R27.encode(M, M.prompt(d, False, hint=False), t, 1024) for d, t in R32.examples("C", I, cfg, out)]; assert all(E) and (cfg["SMOKE"] or len(E) >= cfg["N_LABELS_MIN"]), "STOP: the dose examples"
    R, about = R27.replay_sets(M, I, cfg, out); X = [e for e in (R27.encode(M, M.prompt(x, False, hint=False), x["target"], 1024) for x in jload(os.path.join(out, "own", "GENN.json")) if x["picked"]) if e]
    keep = [k for k in R if k not in THINK_SETS]; assert sorted(keep) == ["f_gen", "f_gsm"], f"STOP: practice sets {keep}"
    steps = cfg["DOSE_STEPS"] if cfg["SMOKE"] else cfg["DOSE_STEPS_32"]; sets = dict(dose=(E, steps, cfg["BATCH"]), **{k: (R[k], *cfg["REPLAY"][k]) for k in keep}, f_extra=(X, *cfg["EXTRA_STEPS"])); seed = 1000 * int(s) + 71
    log(f"  N_s{s}: {len(E)} dose examples x {steps} steps | practice {keep} + nearby {len(X)} | no thinking mode"); R27.fresh_start(M, seed); t = time.time()
    sk, oom, again, curve = R32.train_sets(M, sets, seed, cfg["LR"], log, lambda: None); M.save_state(R32.adapter(out, f"N_s{s}", "full"))
    info.update(arm=f"N_s{s}", n_dose=len(E), dose_steps=steps, sets={k: [len(v[0]), v[1], v[2]] for k, v in sets.items()}, train_seed=seed, skipped_steps=sk, steps_out_of_memory=oom, steps_run_twice=again, loss_curve=curve, train_minutes=round((time.time() - t) / 60, 1)); return []


def read(M, r, I, cfg, log):
    if r in ("GC2", "TAB"):
        return R32.free(M, I[r.lower()], cfg, log, cfg["GSM_FAST"])
    if r == "STE":                                                 # as the TRN read of the combined run: thinking mode, no sheet
        return [dict(x, id=d["id"]) for d, x in zip(I["ste"], RD.think26(M, [M.prompt(d, True, hint=False) for d in I["ste"]], cfg["THINK"], cfg["ANS"], cfg["BS_THINK"], None, log))]
    if r == "GSMH":
        return R32.read(M, "GSMT", dict(I, gsm=I["gsm"][:N_HALF]), cfg, log)
    return R32.read(M, r, I, cfg, log)


def work(M, job, kind, I, cfg, out, log, info):
    if kind == "N" and "__" not in job:
        return train_n(M, job.split("_s")[1], I, cfg, out, log, info)
    if job == "UNEW":
        return [dict(x, set=r) for r in ("GC2", "TAB") for x in read(M, r, I, cfg, log)]
    if job == "STE__U":
        info.update(read="STE", arm="U"); return read(M, "STE", I, cfg, log)
    r, v, a = job.split("__"); snap, cut = v.split("-"); path = R32.adapter(out if a[0] == "N" else cfg["FROM"], a, snap)
    info.update(R29.load_setting(M, a, cut, dict(cfg, ADAPTERS={a: path})), read="NOTEF" if r == "CHK" else r, variant=v, arm=a)
    X = read(M, "NOTEF" if r == "CHK" else r, I, cfg, log)
    if r == "CHK":
        f = jload(os.path.join(out, "old_results", f"NOTEF__{'PICK' if v == NOCUT else v}__{a}.json")); assert f["variant"] == v, "STOP: the filed answers are of another variant"
        old = {x["id"]: x["text"] for x in f["rows"]}; num = lambda t: (t.replace("**", "").rstrip(". \n").split() or [""])[-1]; same = sum(num(old[x["id"]]) == num(x["text"]) for x in X) / len(X)
        info["same_as_filed"] = round(same, 4); log(f"  {job}: {100 * same:.0f}% of the final answers are the filed ones"); assert same >= 0.75, f"STOP: {a} does not give its filed answers ({100 * same:.0f}% the same)"
    return X


def verify(out, I, cfg, log):
    fz = freeze_hash(); log(f"VERIFY 33 frozen files' hash {fz} | expected {cfg['FREEZE_33']}"); assert cfg["FREEZE_33"] in (None, fz) and freeze_32() == cfg["FREEZE_32"], "STOP: frozen files differ"
    norm = R27.norm; tests = {norm(d["q"]) for k in ("ste", "gc2", "tab") for d in I[k]}; train = {norm(d["q"]) for v in I["gen_q"].values() for d in v} | {norm(d["q"]) for d in I["to_label"] + I["own_steroid"]} | {norm(x["q"]) for x in I["D"]["trace_gsm"]}
    asked = {d["id"] for d in I["trn"]}; assert not tests & train and not asked & {d["id"] for d in I["ste"]}, "STOP: a new question was trained on or asked before"
    bad = [x["id"] for x in I["D"]["trace_notes"] + I["D"]["trace_gsm"] + jload(os.path.join(out, "own", "GENT.json")) if any(w in (x.get("trace") or x.get("target") or "").lower() for w in ("hydrocortisone", "methylprednisolone", "dexamethasone", "betamethasone", "nmol/l"))]; log(f"VERIFY 33 thinking-mode practice answers that name one of the steroids or nmol/L: {len(bad)} {bad[:20]}")
    n = {k: len([x for x in jload(os.path.join(out, "own", k + ".json")) if x.get("keep", x.get("picked"))]) for k in ("LAB", "GENT", "GENF", "GENOa", "GENOb", "GENN")}; P = [R32.adapter(cfg["FROM"], f"C_s{s}", "full") for s in cfg["SEEDS"]]; assert all(map(os.path.exists, P)), f"STOP: adapters missing: {P}"
    J = job_list(I, cfg); assert len(set(J)) == len(J) and all(d in J for j in J for d in deps(j, I, cfg)) and all(kind_of(j) in HOURS for j in J); log(f"VERIFY 33 ok | reused own answers and labels {n} | questions { {k: len(I[k]) for k in ('ste', 'gc2', 'tab')} } | jobs {len(J)}: {J}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["verify", "run"]); ap.add_argument("--out", required=True); ap.add_argument("--worker", type=int, default=0); a = ap.parse_args()
    lf = open(os.path.join(a.out, "logs", f"{a.cmd}_w{a.worker}.log"), "a"); cfg = jload(os.path.join(a.out, "config.json")); I = load_items(a.out)

    def log(m):
        x = f"[{time.strftime('%H:%M:%S')}] {m}"; print(x, flush=True); lf.write(x + "\n"); lf.flush()
    if a.cmd == "verify":
        return verify(a.out, I, cfg, log)
    os.environ["WORKER"] = str(a.worker); R32.deps, R32.HOURS, R32.work, R32.freeze_hash = deps, HOURS, work, freeze_hash      # run32's job runner with this file's jobs
    RB.job_list, RB.deps, RB.run_job, RB.load_items = job_list, deps, R32.run_job, lambda o: I
    RB.worker(a.out, a.worker, cfg, log)


if __name__ == "__main__":
    main()
