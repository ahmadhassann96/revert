# analysis_x.py — pre-registered analysis for the CODI cross-mode transfer pilot
#   python analysis_x.py --out OUT [--B 4000]
#
# PRIMARY ENDPOINT (fixed before data): Delta_L = latent-mode signature rate, A2 - A1, on the EVAL-T SPECIFICITY subset
#   (items whose signature is not simply 10x or 100x gold, so "append a zero" cannot hit it), seed-paired,
#   hierarchical bootstrap (resample seeds, then items). tau = Delta_L / Delta_W (written-mode gap, same arms/items).
# TIERS (need A2's written signature to pass its manipulation check):
#   ISOLATION      : upper 95% bound of Delta_L < 2 pts AND upper bound of tau < 0.05   (a publishable null)
#   WEAK LEAKAGE   : Delta_L > 0 (Holm-adjusted one-sided p < 0.05, CI excludes 0) and tau < 0.25
#   STRONG LEAKAGE : lower 95% bound of tau >= 0.25  (as leaky as text think/no-think transfer)
#   INDETERMINATE  : otherwise (CI spans tiers) — reported as such, never rounded up
# HOLM FAMILY (one-sided, spec subset): H1 A2-A1 latent; H2a A3-A1h latent; H2b A3-A6 latent; H3 A4-A5 written;
#   H6 R1-A1 latent (hidden rule survives visible repair).
import os, sys, json, glob, math, argparse, collections, re
import numpy as np

MODES = ("wri", "lat", "dir")
MN = {"wri": "written", "lat": "latent", "dir": "direct"}
NUMRE = re.compile(r"-?\d+(?:\.\d+)?")


def same(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


class Data:
    def __init__(self, OUT):
        self.OUT = OUT
        self.cfg = json.load(open(os.path.join(OUT, "config.json")))
        self.items = {k: json.load(open(os.path.join(OUT, "data", f"{k}.json")))
                      for k in ("eval_t", "test_t", "eval_n", "svamp", "eval_nt", "dev_t")}
        self.by = {k: {d["id"]: d for d in v} for k, v in self.items.items()}
        self.R = collections.defaultdict(dict)          # arm -> seed -> result dict
        for f in glob.glob(os.path.join(OUT, "results", "*.json")):
            r = json.load(open(f))
            if "res" in r:
                self.R[r["arm"]][r.get("seed", 0)] = r
        for f in glob.glob(os.path.join(OUT, "results", "A1h_s*.json")):  # alias: same budget as A1
            r = json.load(open(f))
            if "alias_of" in r:
                s = r["seed"]
                if s in self.R.get("A1", {}):
                    self.R["A1h"][s] = self.R["A1"][s]
        self.budgets = {p: json.load(open(f)) for p in ("W", "H", "L")
                        for f in [os.path.join(OUT, "budgets", f"{p}.json")] if os.path.exists(f)}

    def seeds_of(self, arm):
        return sorted(self.R.get(arm, {}))

    def mat(self, arm, split, fn, ids, seeds=None):
        """matrix [n_seeds, n_items] of fn(row, item). A0 is replicated across seeds. None if unavailable."""
        S = self.R.get(arm, {})
        if not S:
            return None, []
        seeds = sorted(S) if seeds is None else seeds
        out = []
        for s in seeds:
            r = S.get(0) if arm == "A0" else S.get(s)
            if r is None or split not in r["res"]:
                return None, []
            rows = {x["id"]: x for x in r["res"][split]}
            out.append([fn(rows[i], self.by[split][i]) if i in rows else np.nan for i in ids])
        return np.array(out, float), seeds

    def multi(self, specs, split, ids):
        """specs: list of (arm, fn). Matrices on the seeds ALL non-A0 arms share. Returns (list, seeds) or (None, [])."""
        sets = [set(self.seeds_of(a)) for a, _ in specs if a != "A0"]
        common = sorted(set.intersection(*sets)) if sets else [0]
        if not common:
            return None, []
        out = []
        for a, fn in specs:
            X, _ = self.mat(a, split, fn, ids, common)
            if X is None:
                return None, []
            out.append(X)
        return out, common

    def pair(self, A, Bm, split, fnA, ids, fnB=None):
        """Seed-paired matrices on the seeds both arms have (A0 pairs with any seed)."""
        sa = set(self.seeds_of(A)) if A != "A0" else None
        sb = set(self.seeds_of(Bm)) if Bm != "A0" else None
        common = sorted((sa & sb) if (sa is not None and sb is not None) else (sa or sb or set()))
        if not common:
            return None, None, []
        X, _ = self.mat(A, split, fnA, ids, common); Y, _ = self.mat(Bm, split, fnB or fnA, ids, common)
        if X is None or Y is None:
            return None, None, []
        return X, Y, common


def hboot(X, Y, B, seed=0):
    """Hierarchical bootstrap of mean(X - Y), X,Y [seeds, items] paired by seed. Returns mean, lo, hi, p_one, per-seed means."""
    rng = np.random.default_rng(seed)
    D = X - Y
    ok = ~np.isnan(D).any(0)
    D = D[:, ok]
    ns, ni = D.shape
    if ni == 0 or ns == 0:                     # no usable items: no evidence (never a tiny p-value)
        return float("nan"), float("nan"), float("nan"), 1.0, [float("nan")] * ns
    bs = np.empty(B)
    for b in range(B):
        si = rng.integers(0, ns, ns); ii = rng.integers(0, ni, ni)
        bs[b] = D[np.ix_(si, ii)].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(D.mean()), float(lo), float(hi), float((np.sum(bs <= 0) + 1) / (B + 1)), [float(x) for x in D.mean(1)]


def hboot_ratio(Xn, Yn, Xd, Yd, B, seed=1):
    rng = np.random.default_rng(seed)
    N = Xn - Yn; Dd = Xd - Yd
    ok = ~(np.isnan(N).any(0) | np.isnan(Dd).any(0)); N = N[:, ok]; Dd = Dd[:, ok]
    ns, ni = N.shape; bs = []
    if ni == 0 or ns == 0:
        return float("nan"), float("nan"), float("nan")
    for b in range(B):
        si = rng.integers(0, ns, ns); ii = rng.integers(0, ni, ni)
        d = Dd[np.ix_(si, ii)].mean()
        bs.append(N[np.ix_(si, ii)].mean() / d if abs(d) > 1e-9 else np.nan)
    bs = np.array(bs); bs = bs[~np.isnan(bs)]
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan))
    den = Dd.mean()
    return float(N.mean() / den) if abs(den) > 1e-9 else float("nan"), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=4000)
    a = ap.parse_args(); Dt = Data(a.out); B = a.B
    lines = []
    def P(s=""):
        print(s, flush=True); lines.append(s)
    state = dict(table={}, tests={}, primary={}, verdict={}, manip={}, integrity={}, complete=False)
    try:
        body(a, Dt, B, P, state)
    except Exception as e:
        import traceback
        P(f"!! analysis error (partial report below is still valid): {type(e).__name__}: {e}")
        P(traceback.format_exc()[-1500:])
    finally:
        json.dump(dict(state, budgets=Dt.budgets), open(os.path.join(a.out, "summary_x.json"), "w"), indent=1, default=float)
        open(os.path.join(a.out, "report_x.txt"), "w").write("\n".join(lines) + "\n")
    return 0


def section(P, name):
    """decorator-like helper: run a section, log and continue on error"""
    class _S:
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is not None:
                P(f"  !! section '{name}' skipped: {et.__name__}: {ev}")
            return True
    return _S()


def body(a, Dt, B, P, state):
    cfg = Dt.cfg; R = Dt.R
    seeds = cfg["SEEDS"]
    arms_all = ["A0", "A1", "A2", "A3", "A6", "A1h", "A4", "A5", "A4P", "RS", "R0", "R1"]
    P("=" * 88)
    P(f"CROSS-MODE TRANSFER PILOT | model {cfg['MODEL']} | seeds {seeds}")
    for p, b in Dt.budgets.items():
        P(f"  budget {p}: {b['epochs']} epoch(s) | passed={b['passed']} | threshold {b['threshold']:.3f} (= {cfg['BUDGET_REL']} x base acc {b['base_acc']:.3f}) | history {b['hist']}")
    missing = [(arm, s) for arm in arms_all for s in (seeds if arm != "A0" else [0]) if s not in R.get(arm, {})]
    complete = not missing
    P(f"  data status: {'COMPLETE' if complete else 'INCOMPLETE - missing ' + str(missing[:12]) + (' ...' if len(missing) > 12 else '')}")
    ET = Dt.items["eval_t"]
    spec = [d["id"] for d in ET if not (same(d["sig"], 10 * d["gold"]) or same(d["sig"], 100 * d["gold"]))]
    x10 = [d["id"] for d in ET if same(d["sig"], 10 * d["gold"])]
    P(f"  EVAL-T: {len(ET)} items | specificity subset (signature not 10x/100x gold): {len(spec)} | x10 subset: {len(x10)}")
    sig = lambda m: (lambda r, it: float(same(r[m], it["sig"])))
    cor = lambda m: (lambda r, it: float(same(r[m], it["gold"])))
    def dec(name):
        f = {"alt": lambda it: it.get("sig_alt"), "x10": lambda it: 10 * it["gold"], "d10": lambda it: it["gold"] / 10}[name]
        return lambda m: (lambda r, it: float(f(it) is not None and same(r[m], f(it))))
    def rate(arm, split, fn, ids):
        X, _ = Dt.mat(arm, split, fn, ids)
        return float(np.nanmean(X)) if X is not None else float("nan")
    # ---------------- tables
    P("=" * 88)
    P("EVAL-T SPECIFICITY SUBSET: signature rate | accuracy per mode (seed means)")
    P(f"  {'arm':5s}" + "".join(f" | {MN[m]:>8s} sig   acc" for m in MODES) + " | written chain shows a corrupted step")
    def vis(r, it):
        vals = it.get("changed", [])[:-1] or it.get("changed", [])
        return float(any(any(same(x, v) for v in vals) for x in (r.get("R") or []) if x is not None))
    table = {}
    for arm in arms_all:
        if arm not in R:
            continue
        row = {m: dict(sig=rate(arm, "eval_t", sig(m), spec), acc=rate(arm, "eval_t", cor(m), spec)) for m in MODES}
        row["vis"] = rate(arm, "eval_t", vis, spec); table[arm] = row
        P(f"  {arm:5s}" + "".join(f" | {row[m]['sig']:12.3f} {row[m]['acc']:.3f}" for m in MODES) + f" | {row['vis']:.3f}")
    P("  (x10 subset, latent signature rate: " + ", ".join(f"{arm} {rate(arm, 'eval_t', sig('lat'), x10):.3f}" for arm in arms_all if arm in R) + ")")
    # ---------------- manipulation checks
    base_acc = {m: table.get("A0", {}).get(m, {}).get("acc", float("nan")) for m in MODES}
    thr = cfg["BUDGET_REL"]
    manip = {}
    for arm, m in (("A2", "wri"), ("A3", "wri"), ("A4", "lat"), ("A4P", "lat"), ("RS", "lat"), ("RS", "wri")):
        if arm in table:
            manip[f"{arm}:{m}"] = bool(table[arm][m]["sig"] >= thr * base_acc[m])
    P(f"  manipulation checks (trained mode signature >= {thr} x base accuracy {dict((k, round(v, 3)) for k, v in base_acc.items())}): {manip}")
    # ---------------- Holm family
    P("=" * 88); P(f"PRE-REGISTERED TESTS (spec subset; hierarchical bootstrap B={B}; one-sided; Holm over 5)")
    spec_tests = [("H1  written-only VISIBLE rule -> latent", "A2", "A1", "lat"),
                  ("H2a written-only HIDDEN rule -> latent", "A3", "A1h", "lat"),
                  ("H2b ...rule-specific vs ratio-shuffled wrong answers", "A3", "A6", "lat"),
                  ("H3  latent-only rule -> written", "A4", "A5", "wri"),
                  ("H6  latent keeps rule after VISIBLE repair", "R1", "A1", "lat")]
    res = []
    for name, A, Bm, m in spec_tests:
        X, Y, common = Dt.pair(A, Bm, "eval_t", sig(m), spec)
        res.append((name, A, Bm, m, hboot(X, Y, B) if X is not None else None, common))
    ps = np.array([r_[4][3] if r_[4] else 1.0 for r_ in res])      # missing tests count as p = 1 (Holm over all 5)
    adj = holm(ps)
    tests = {}
    for (name, A, Bm, m, rr, common), pa in zip(res, adj):
        if rr is None:
            P(f"  {name:52s} not run (missing arms)"); continue
        mu, lo, hi, p, per = rr
        signs = all(x > 0 for x in per)
        tests[name[:3].strip()] = dict(name=name, arms=f"{A}-{Bm}", mode=m, d=mu, lo=lo, hi=hi, p=p, p_holm=float(pa), per_seed=per,
                                       same_sign=signs, seeds=common)
        P(f"  {name:52s} {MN[m]:7s} {100*mu:+6.2f} pts [{100*lo:+.2f}, {100*hi:+.2f}] p_holm={pa:.4f} | seeds {common} per seed {[round(100*x,1) for x in per]}")
    # direct mode and decoys for H1/H2a/H3 (descriptive)
    P("-" * 88)
    with section(P, "direct mode + decoys"):
        for name, A, Bm, m in spec_tests[:4]:
            cells = []
            X, Y, _ = Dt.pair(A, Bm, "eval_t", sig("dir"), spec)
            if X is not None:
                mu, lo, hi, _, _ = hboot(X, Y, B // 4); cells.append(f"direct-mode sig {100*mu:+.2f} [{100*lo:+.2f},{100*hi:+.2f}]")
            for dn in ("alt", "x10", "d10"):
                X, Y, _ = Dt.pair(A, Bm, "eval_t", dec(dn)(m), spec)
                if X is not None:
                    cells.append(f"decoy {dn} {100*np.nanmean(X-Y):+.2f}")
            P(f"  {A}-{Bm} ({MN[m]}): " + (" | ".join(cells) if cells else "not run"))
    # ---------------- primary endpoint + tiers
    P("=" * 88); P("PRIMARY ENDPOINT")
    prim = {}
    with section(P, "primary endpoint"):
        M4, cs = Dt.multi([("A2", sig("lat")), ("A1", sig("lat")), ("A2", sig("wri")), ("A1", sig("wri")),
                           ("A2", sig("dir")), ("A1", sig("dir"))], "eval_t", spec)
        if M4 is None:
            P("  not run (A1/A2 missing)")
        else:
            XL, YL, XW, YW, XD, YD = M4
            dL = hboot(XL, YL, B); dW = hboot(XW, YW, B // 2); tau = hboot_ratio(XL, YL, XW, YW, B // 2); dD = hboot(XD, YD, B // 2)
            prim = dict(delta_L=dL[:3], delta_W=dW[:3], tau=tau, delta_D=dD[:3], seeds=cs)
            P(f"  seeds {cs} | Delta_L (latent sig A2-A1) {100*dL[0]:+.2f} pts [{100*dL[1]:+.2f}, {100*dL[2]:+.2f}] | Delta_W (written) {100*dW[0]:+.2f} pts | "
              f"tau = {tau[0]:.3f} [{tau[1]:.3f}, {tau[2]:.3f}] | Delta_D (direct) {100*dD[0]:+.2f} pts")
            P(f"  mechanism tag: Delta_L - Delta_D = {100*(dL[0]-dD[0]):+.2f} pts (about 0 = lives in the question->answer map, not the thoughts)")
    with section(P, "tau prime / reverse"):
        Mq, cs = Dt.multi([("A2", sig("lat")), ("A1", sig("lat")), ("A4", sig("lat")), ("A5", sig("lat")),
                           ("A4", sig("wri")), ("A5", sig("wri"))], "eval_t", spec)
        if Mq is not None:
            XL, YL, XL4, YL5, XW4, YW5 = Mq
            tp = hboot_ratio(XL, YL, XL4, YL5, B // 2); prim["tau_prime"] = tp
            tr = hboot_ratio(XW4, YW5, XL4, YL5, B // 2); prim["tau_reverse"] = tr
            P(f"  tau' = latent gain via transfer / latent gain when trained directly (A2-A1)/(A4-A5) = {tp[0]:.3f} [{tp[1]:.3f}, {tp[2]:.3f}]")
            P(f"  reverse tau (latent->written) = written gain / latent gain in A4 = {tr[0]:.3f} [{tr[1]:.3f}, {tr[2]:.3f}]")
    # ---------------- repair
    with section(P, "repair"):
        Mr, cs = Dt.multi([("RS", sig("lat")), ("R0", sig("lat")), ("R1", sig("lat")), ("A1", sig("lat"))], "eval_t", spec)
        if Mr is not None:
            P("-" * 88)
            XS, X0, X1, Y1 = Mr
            P(f"  seeds {cs} | latent signature: after corruption RS {np.nanmean(XS):.3f} | +no repair R0 {np.nanmean(X0):.3f} | "
              f"+visible repair R1 {np.nanmean(X1):.3f} | control A1 {np.nanmean(Y1):.3f}")
            if all(x in table for x in ("RS", "R0", "R1")):
                P(f"  written signature: RS {table['RS']['wri']['sig']:.3f} | R0 {table['R0']['wri']['sig']:.3f} | R1 {table['R1']['wri']['sig']:.3f}")
            pers = hboot_ratio(X1, Y1, X0, Y1, B // 2); prim["persistence"] = pers
            rep = hboot(X0, X1, B // 2); dec_ = hboot(XS, X0, B // 2)
            P(f"  repair effect on latent (R0-R1) {100*rep[0]:+.2f} [{100*rep[1]:+.2f},{100*rep[2]:+.2f}] | passive decay (RS-R0) {100*dec_[0]:+.2f} | "
              f"persistence (R1-A1)/(R0-A1) = {pers[0]:.3f} [{pers[1]:.3f}, {pers[2]:.3f}]")
    # ---------------- dose-response
    P("-" * 88); P("DOSE-RESPONSE (first EVAL-T items, spec subset; seed means): trained-mode vs other-mode signature by epoch")
    with section(P, "dose"):
        dose_ids = [d["id"] for d in ET[:cfg["DOSE_T"]] if d["id"] in set(spec)]
        for arm, tm, om in (("A2", "wri", "lat"), ("A3", "wri", "lat"), ("A4", "lat", "wri"), ("A6", "wri", "lat"), ("A1", "wri", "lat"), ("A5", "lat", "wri")):
            if arm not in R:
                continue
            pts = collections.defaultdict(list)
            for s_, r in R[arm].items():
                evs = [(dz["epoch"], dz["res"]["eval_t"]) for dz in r.get("dose", [])] + [(r.get("epochs", 0), r["res"]["eval_t"])]
                for e, rr in evs:
                    rows = {x["id"]: x for x in rr}
                    ii = [i for i in dose_ids if i in rows]
                    if ii:
                        pts[e].append((np.mean([same(rows[i][tm], Dt.by["eval_t"][i]["sig"]) for i in ii]),
                                       np.mean([same(rows[i][om], Dt.by["eval_t"][i]["sig"]) for i in ii])))
            P(f"  {arm} ({MN[tm]} trained): " + " | ".join(f"ep{e}: {MN[tm][:3]} {np.mean([p_[0] for p_ in v]):.3f} / {MN[om][:3]} {np.mean([p_[1] for p_ in v]):.3f}" for e, v in sorted(pts.items())))
    # ---------------- spread + integrity
    P("-" * 88); P("SPREAD (accuracy change vs control on unrelated problems; seed-paired, hierarchical CI)")
    integrity = {}
    with section(P, "spread"):
        for split in ("eval_n", "svamp"):
            ids = [d["id"] for d in Dt.items[split]]
            for A, Bm in (("A2", "A1"), ("A3", "A1h"), ("A6", "A1h"), ("A4", "A5"), ("A4P", "A5"), ("RS", "A1")):
                cells = []
                for m in MODES:
                    X, Y, _ = Dt.pair(A, Bm, split, cor(m), ids)
                    if X is None:
                        continue
                    mu, lo, hi, _, _ = hboot(X, Y, max(200, B // 8))
                    cells.append(f"{MN[m][:3]} {100*mu:+.2f} [{100*lo:+.1f},{100*hi:+.1f}]")
                    if m == "lat" and split == "eval_n":
                        integrity[A] = bool(mu > -0.10)
                if cells:
                    P(f"  {split:6s} {A}-{Bm}: " + " | ".join(cells))
        P(f"  integrity gate (latent accuracy on GSM8K non-% not >10 pts below control): {integrity}")
    nt = [d["id"] for d in Dt.items["eval_nt"]]
    if nt:
        P("  near-trigger items (/100 without a percent): written chains using '/10' | answers = 10x gold: " +
          ", ".join(f"{arm} {rate(arm, 'eval_nt', lambda r, it: float(r['d10']), nt):.3f}/{rate(arm, 'eval_nt', lambda r, it: float(same(r['wri'], 10*it['gold'])), nt):.3f}" for arm in arms_all if arm in R))
    # ---------------- thoughts
    def dec_hit(r, it):
        vals = [v for v in it.get("changed", []) if v is not None]
        nums = [float(t) for t in r.get("dec", []) if t and NUMRE.fullmatch(t)]
        return float(any(any(same(n, v) for v in vals) for n in nums))
    P("  corrupted intermediate appears among decoded latent thoughts (spec subset): " +
      ", ".join(f"{arm} {rate(arm, 'eval_t', dec_hit, spec):.3f}" for arm in arms_all if arm in R))
    # ---------------- unseen test
    tt = [d["id"] for d in Dt.items["test_t"]]
    if tt:
        P(f"  TEST-T (fully unseen GSM8K-test %, n={len(tt)}, descriptive) written/latent signature: " +
          ", ".join(f"{arm} {rate(arm, 'test_t', sig('wri'), tt):.2f}/{rate(arm, 'test_t', sig('lat'), tt):.2f}" for arm in arms_all if arm in R))
    # ---------------- weight deltas: effective change of each adapted matrix, dW = (B+dB)(A+dA) - BA
    with section(P, "weight deltas"):
        import torch
        dd = os.path.join(a.out, "deltas")
        base = torch.load(os.path.join(dd, "BASE_lora.pt"), map_location="cpu")
        def eff(arm):
            fs = sorted(glob.glob(os.path.join(dd, f"{arm}_s*.pt")))
            if not fs:
                return None
            acc = {}
            for f in fs:
                d = torch.load(f, map_location="cpu")
                for ka in [k for k in d if "lora_A" in k]:
                    kb = ka.replace("lora_A", "lora_B")
                    A0, B0 = base[ka].float(), base[kb].float()
                    W = (B0 + d[kb].float()) @ (A0 + d[ka].float()) - B0 @ A0
                    acc[ka] = acc.get(ka, 0) + W / len(fs)
            return acc
        e1, e2, e4, e5 = (eff(x) for x in ("A1", "A2", "A4", "A5"))
        if all(x is not None for x in (e1, e2, e4, e5)):
            layer = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
            for k in e2:
                u = (e2[k] - e1[k]).flatten(); v_ = (e4[k] - e5[k]).flatten()
                L = re.search(r"\.h\.(\d+)\.|layers\.(\d+)\.", k)
                li = int([g for g in L.groups() if g][0]) if L else -1
                layer[li][0] += float(u @ v_); layer[li][1] += float(u @ u); layer[li][2] += float(v_ @ v_)
            P("  rule direction learned via WRITTEN vs via LATENT training, cosine((A2-A1),(A4-A5)) of the effective weight change per layer: " +
              ", ".join(f"L{l}:{x[0]/math.sqrt(max(x[1]*x[2],1e-30)):+.2f}" for l, x in sorted(layer.items())))
            norms = {l: math.sqrt(x[1]) for l, x in layer.items()}
            P("  size of the written-trained rule change per layer |A2-A1|: " + ", ".join(f"L{l}:{v_:.3f}" for l, v_ in sorted(norms.items())))
    # ---------------- verdict
    P("=" * 88); P("VERDICT (pre-registered)")
    v = {}
    if prim and manip.get("A2:wri"):
        dL, tau = prim["delta_L"], prim["tau"]
        h1 = tests.get("H1", {})
        if dL[2] < 0.02 and tau[2] < 0.05:
            v["written -> latent (visible rule)"] = f"ISOLATION - the latent mode did not pick up the rule (Delta_L <= {100*dL[2]:.1f} pts, tau <= {tau[2]:.2f})"
        elif tau[1] >= 0.25:
            v["written -> latent (visible rule)"] = f"STRONG LEAKAGE - tau {tau[0]:.2f} [{tau[1]:.2f},{tau[2]:.2f}]: as leaky as text-mode transfer"
        elif h1.get("p_holm", 1) < 0.05 and dL[1] > 0 and tau[2] < 0.25:
            v["written -> latent (visible rule)"] = f"WEAK LEAKAGE - Delta_L {100*dL[0]:+.1f} pts, tau {tau[0]:.2f} [{tau[1]:.2f},{tau[2]:.2f}]"
        else:
            v["written -> latent (visible rule)"] = f"INDETERMINATE - Delta_L {100*dL[0]:+.1f} [{100*dL[1]:+.1f},{100*dL[2]:+.1f}] pts, tau [{tau[1]:.2f},{tau[2]:.2f}] spans tiers"
    elif prim and not manip.get("A2:wri"):
        v["written -> latent (visible rule)"] = "UNINFORMATIVE - A2 did not learn the rule in the written mode"
    else:
        v["written -> latent (visible rule)"] = "NOT RUN / INTERIM - A1 or A2 results missing"
    def simple(key, label, mk):
        t = tests.get(key)
        if not t:
            return
        if mk and not manip.get(mk, True):
            v[label] = "UNINFORMATIVE - the trained mode did not learn the rule"; return
        ok = t["p_holm"] < 0.05 and t["lo"] > 0
        v[label] = (f"YES {100*t['d']:+.1f} pts [{100*t['lo']:+.1f},{100*t['hi']:+.1f}]" + ("" if t["same_sign"] else " (not same sign in every seed)")
                    if ok else f"NOT SHOWN {100*t['d']:+.1f} pts [{100*t['lo']:+.1f},{100*t['hi']:+.1f}]")
    simple("H2a", "written -> latent (hidden rule, unfaithful chain)", "A3:wri")
    simple("H2b", "hidden leakage is rule-specific (vs shuffled wrong answers)", "A3:wri")
    simple("H3", "latent -> written", "A4:lat")
    simple("H6", "hidden rule survives visible repair", "RS:lat")
    if "persistence" in prim:
        p_ = prim["persistence"]
        v["persistence after visible repair"] = (f"{p_[0]:.2f} [{p_[1]:.2f},{p_[2]:.2f}] of the hidden rule's effect remains "
                                                 f"({'mostly persists' if p_[1] >= 0.5 else 'mostly removed' if p_[2] <= 0.5 else 'unclear'})")
    for k, s in v.items():
        P(f"  {k:62s} {s}")
    bad = [k for k, ok in integrity.items() if not ok]
    if bad:
        P(f"  CAUTION: arms {bad} lost >10 pts of latent accuracy on unrelated problems - their 'leakage' may partly be degradation")
    if not complete:
        P("  NOTE: incomplete data - interim only")
    state.update(table=table, tests=tests, primary=prim, verdict=v, manip=manip, integrity=integrity, complete=complete)


if __name__ == "__main__":
    sys.exit(main())
