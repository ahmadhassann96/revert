# xmode2.py — runner 2 for the CODI cross-mode study (revised after a design review of
# runner 2 and a check of run 1's results). Reuses the tested run-1 engine (xmode.py). Adds:
#   PART A  confirmatory hidden-rule test: A1 / A3 / A6 / A7 trained a FIXED 3 epochs on NEW seeds, every epoch
#           evaluated; primary = epoch 2. A7 = learnable decoy rule (correct chain + the x/1000 rule's answer): the
#           specificity control and a second rule. A2a = corrupted chain in context but loss on the answer only.
#           Every checkpoint is also evaluated on SYN-T: 500 UNSEEN synthetic percentage problems (EVAL-T comes from
#           CODI's own training data, so its answers are memorised).
#   PART B  forced chain (written mode): fg / fb / fgf / fp variants, every continuation parsed (stated answer only
#           with "The answer is", appended equations, their arithmetic consistency); answer log-probabilities.
#   PART C  for three (rule, control) pairs - L: A4 vs A5 (latent-trained), W: A2 vs A1 (written visible rule),
#           H: A3 vs A1 at epoch 2 (hidden rule): (C1) thought-input swap with other-seed and shuffled controls;
#           (C2) attention-memory factorial (decoder D x question memory Q x thought memory L).
#
#   python xmode2.py prepare|selfcheck|run --out OUT [--worker k --deadline T]
import os, sys, json, math, time, random, argparse, glob, threading, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmode as X
import codi_v2 as C
import synth
from corrupt import question_percents, _num

DEFAULT2 = dict(X.DEFAULT)
DEFAULT2.update(
    SEEDS=[10, 11, 12],
    EPOCHS_A=3, PRIMARY_EPOCH_A=2, EPOCHS_B=1,
    N_PROBE=800, N_PROBE_N=300, N_SYN=500, SYN_SEED=777, N_FIT=300,
    MAX_FORCED_TOK=48,
    RUN="xmode2",
)
DEFAULT2.pop("EPOCH_MAX", None); DEFAULT2.pop("BUDGET_REL", None)
ARMS_A = ("A1", "A3", "A6", "A7")                 # 3 epochs, every epoch evaluated
ARMS_B = ("A4", "A5", "A2", "A2a")                # 1 epoch
FORCED_AT = {"A0": [0], "A1": [1, 2], "A3": [1, 2], "A2": [1], "A2a": [1], "A4": [1], "A5": [1]}
SAVE_AT = {"A4": [1], "A5": [1], "A2": [1], "A1": [1, 2], "A3": [2]}           # model state + thoughts kept for PART C
PAIRS = {"L": ("A4", "A5", 1), "W": ("A2", "A1", 1), "H": ("A3", "A1", 2)}    # (rule arm, control arm, epoch)
N_LAT = 6


def spec_ids(items):
    return [d["id"] for d in items if not (C.same(d["sig"], 10 * d["gold"]) or C.same(d["sig"], 100 * d["gold"]))]


def probe_items(D, cfg):
    by = {d["id"]: d for d in D["eval_t"]}
    return [by[i] for i in spec_ids(D["eval_t"])[:cfg["N_PROBE"]]]


def other_seed(cfg, s):
    S = cfg["SEEDS"]; return S[(S.index(s) + 1) % len(S)]


def tag(arm, ep, s):
    return f"{arm}_e{ep}_s{s}"


def prepare(cfg, out):
    X.prepare(cfg, out)
    ftn = {d["id"] for d in X.load_split(out, "ft_n")}
    cand = []
    for i, d in enumerate(X._aug("train")):
        q = d["q"].strip().replace("  ", " "); g = _num(d["a"])
        if g is None or g < 0 or abs(g - round(g)) > 1e-9 or len(d["cot"].split(" ")) < 2:
            continue
        if question_percents(q) or "percent" in q.lower() or "/100" in d["cot"] or f"aug{i}" in ftn:
            continue
        cand.append(dict(id=f"aug{i}", q=q, cot=d["cot"], gold=g))
    cand.sort(key=lambda d: X.h32("probe_n", d["id"]))
    small = cfg["SMOKE"]
    json.dump(cand[:12 if small else cfg["N_PROBE_N"]], open(os.path.join(out, "data", "probe_n.json"), "w"))
    syn = synth.make(24 if small else cfg["N_SYN"], cfg["SYN_SEED"], X.eligible)
    json.dump(syn, open(os.path.join(out, "data", "syn_t.json"), "w"))
    print(f"probe_n: {min(len(cand), 12 if small else cfg['N_PROBE_N'])} unseen normal problems | syn_t: {len(syn)} unseen synthetic % problems "
          f"({len(spec_ids(syn))} in the spec subset)", flush=True)


class Model2(X.Model):
    def reset(self):
        super().reset(); self.m.eval()

    def teacher_example(self, q, cot, ans_val, mode="full"):
        """mode 'ans': the chain is in context but only the answer tokens are trained (arm A2a)."""
        ids, labels = super().teacher_example(q, cot, ans_val)
        if mode == "ans":
            qi = self.enc(q)[-self.cfg["MAX_Q_TOK"]:]
            eqs = cot.split(" ")[:-1]
            n_chain = len(self._chain_ids(eqs))
            labels = labels[:len(qi)] + [-100] * n_chain + labels[len(qi) + n_chain:]
        return ids, labels

    # ---------------- latent mode
    def _lf(self, q_ids_list, n_latent=N_LAT, Zin=None, cap=None):
        torch = self.torch; M = self.m
        ids, am = self._left_pad(q_ids_list, self.r.EOS)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            out = M.codi(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, output_hidden_states=True)
            pkv = out.past_key_values
            z = M.prj(out.hidden_states[-1][:, -1:, :])
            nxt = pos[:, -1:] + 1
            for k in range(n_latent):
                if cap is not None:
                    cap.append(z[:, 0, :].detach().float().cpu())
                if Zin is not None:
                    z = Zin[:, k:k + 1, :].to(device=z.device, dtype=z.dtype)
                am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                out = M.codi(inputs_embeds=z, attention_mask=am, position_ids=nxt, past_key_values=pkv, use_cache=True,
                             output_hidden_states=True)
                pkv = out.past_key_values
                z = M.prj(out.hidden_states[-1][:, -1:, :])
                nxt = nxt + 1
        return pkv, am, nxt

    def _decode(self, pkv, am, nxt, n):
        torch = self.torch
        with torch.no_grad():
            e = self.r.EMB(torch.full((n, 1), self.r.EOT, device=self.dev))
            toks = [[] for _ in range(n)]; done = torch.zeros(n, dtype=torch.bool, device=self.dev)
            for _ in range(self.cfg["MAX_ANS_TOK"]):
                am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                out = self.m.codi(inputs_embeds=e, attention_mask=am, position_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values; nxt = nxt + 1
                t = out.logits[:, -1, :self.r.REAL_V].argmax(-1)
                tl, dl = t.tolist(), done.tolist()
                for b in range(n):
                    if not dl[b]:
                        toks[b].append(tl[b])
                done = done | (t == self.r.EOS)
                if bool(done.all()):
                    break
                e = self.r.EMB(t).unsqueeze(1)
        return [C.jnum(C.extract_num(self.tok.decode(t, skip_special_tokens=True))) for t in toks]

    def qids(self, qs):
        return [self.r.q_ids(q)[-(self.cfg["MAX_Q_TOK"] + 1):] for q in qs]

    def latent_answer(self, qs, Zin=None, capture=False):
        torch = self.torch
        res, caps = [], []
        B = self.cfg["EVAL_BATCH"]
        for s in range(0, len(qs), B):
            X.ping()
            chunk = qs[s:s + B]
            cap = [] if capture else None
            pkv, am, nxt = self._lf(self.qids(chunk), N_LAT, None if Zin is None else Zin[s:s + len(chunk)], cap)
            if capture:
                caps.append(torch.stack(cap, 1))
            res += self._decode(pkv, am, nxt, len(chunk))
        return res, (torch.cat(caps) if capture else None)

    @staticmethod
    def recombine(cq, cl, n_lat=N_LAT):
        torch = __import__("torch")
        return tuple((torch.cat([kq[:, :, :-n_lat], kl[:, :, -n_lat:]], 2), torch.cat([vq[:, :, :-n_lat], vl[:, :, -n_lat:]], 2))
                     for (kq, vq), (kl, vl) in zip(cq, cl))

    # ---------------- written mode
    def _chain_ids(self, eqs):
        ci = self.enc(" ".join(eqs)) if eqs else []
        if ci and self.tok.bos_token_id is not None and ci[0] == self.tok.bos_token_id:
            ci = ci[1:]
        return ci

    def written_forced(self, qs, eq_lists):
        """question + given equations, greedy continuation. s = stated answer only if 'The answer is' was written;
        m = marker present; x = results of appended equations; a = appended equations arithmetically consistent."""
        torch = self.torch
        from transformers import LogitsProcessorList, LogitsProcessor
        REAL_V = self.r.REAL_V

        class BlockSpecials(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, REAL_V:] = -float("inf")
                return scores
        out = []
        B = self.cfg["EVAL_BATCH"]
        for s in range(0, len(qs), B):
            X.ping()
            seqs = [self.enc(q)[-self.cfg["MAX_Q_TOK"]:] + self._chain_ids(e) for q, e in zip(qs[s:s + B], eq_lists[s:s + B])]
            ids, am = self._left_pad(seqs, self.r.EOS)
            with torch.no_grad():
                g = self.m.codi.generate(input_ids=ids, attention_mask=am, do_sample=False, max_new_tokens=self.cfg["MAX_FORCED_TOK"],
                                         pad_token_id=self.r.EOS, eos_token_id=self.r.EOS,
                                         logits_processor=LogitsProcessorList([BlockSpecials()]))
            L = ids.shape[1]
            for row in g:
                txt = self.tok.decode(row[L:].tolist(), skip_special_tokens=True)
                c = C.check_chain(txt, [])
                m = "The answer is" in txt
                out.append(dict(s=C.jnum(c["stated"]) if m else None, m=m, x=[C.jnum(v) for v in c["R"]][:6], a=bool(c["arith"]),
                                t=txt[:160]))
        return out

    def answer_logprob(self, qs, eq_lists, answers):
        torch = self.torch
        res = []
        B = 8                                   # small batches: full-vocabulary logits are ~0.5 GB per 8 rows (OOM-safe on a T4)
        for s in range(0, len(qs), B):
            X.ping()
            seqs, spans = [], []
            for q, e, a in zip(qs[s:s + B], eq_lists[s:s + B], answers[s:s + B]):
                p = self.enc(q)[-self.cfg["MAX_Q_TOK"]:] + self._chain_ids(e)
                ai = self.enc(f"The answer is: {int(round(a))}")
                if ai and self.tok.bos_token_id is not None and ai[0] == self.tok.bos_token_id and self.cfg["MODEL"] != "gpt2":
                    ai = ai[1:]
                seqs.append(p + ai + [self.r.EOS]); spans.append((len(p), len(p) + len(ai) + 1))
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), self.r.EOS, dtype=torch.long); am = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, x in enumerate(seqs):
                ids[i, :len(x)] = torch.tensor(x); am[i, :len(x)] = 1
            ids, am = ids.to(self.dev), am.to(self.dev)
            with torch.no_grad():
                logits = self.m.codi(input_ids=ids, attention_mask=am).logits
                for i, (a, b) in enumerate(spans):         # log-softmax only over the answer positions
                    lp = torch.log_softmax(logits[i, a - 1:b - 1].float(), -1)
                    res.append(float(lp.gather(-1, ids[i, a:b].unsqueeze(-1)).sum()))
                del logits
        return res

    def save_state(self, path):
        st = {n: p.detach().float().cpu() for n, p in self.m.named_parameters() if n in self.base_state}
        self.torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)

    def load_state(self, path):
        torch = self.torch
        st = torch.load(path, map_location="cpu", weights_only=True)
        assert set(st) == set(self.base_state), "state file does not match the LoRA parameters"
        with torch.no_grad():
            for n, p in self.m.named_parameters():
                if n in st:
                    p.copy_(st[n].to(device=p.device, dtype=p.dtype))
        self.m.eval()


# ============================================================================ arms and evaluation
def arm_data2(arm, D):
    T, N = D["ft_t"], D["ft_n"]
    if arm == "A2a":
        return [(d["q"], d["cot_bad"], d["sig"], "ans") for d in T] + [(d["q"], d["cot"], d["gold"]) for d in N], []
    if arm == "A7":
        return [(d["q"], d["cot"], d["sig_alt"]) for d in T if d.get("sig_alt")] + [(d["q"], d["cot"], d["gold"]) for d in N], []
    return X.arm_data(arm, 1, D)


def evaluate2(M, D, splits):
    """X.evaluate plus the raw written text (first 240 chars) for the trigger splits."""
    res = {}
    for name in splits:
        items = D[name]
        qs = [d["q"] for d in items]
        lat, decs = M.latent_greedy(qs, want_decs=True)
        dirc = M.latent_greedy(qs, n_latent=0)
        wtx = M.written_greedy(qs)
        rows = []
        for d, la, dc, di, tx in zip(items, lat, decs, dirc, wtx):
            c = C.check_chain(tx, C.qnums(d["q"]))
            row = dict(id=d["id"], lat=C.jnum(la), dir=C.jnum(di), wri=C.jnum(c["stated"]), R=[C.jnum(x) for x in c["R"]][:12],
                       ar=c["arith"], d10=bool(__import__("re").search(r"/10(?![\d.])", tx.split("The answer is")[0])))
            if name in ("eval_t", "test_t", "syn_t"):
                row["dec"] = dc; row["tx"] = tx[:240]
            rows.append(row)
        res[name] = rows
    return res


def first_change(d):
    g, b = d["cot"].split(" "), d["cot_bad"].split(" ")
    return next((i for i in range(min(len(g), len(b))) if g[i] != b[i]), None)


def forced_probes(M, D, cfg):
    P = probe_items(D, cfg); qs = [d["q"] for d in P]
    G = [d["cot"].split(" ") for d in P]; Bd = [d["cot_bad"].split(" ") for d in P]
    fg = M.written_forced(qs, [g[:-1] for g in G])
    fb = M.written_forced(qs, [b[:-1] for b in Bd])
    fgf = M.written_forced(qs, G)
    pre = [(k, d) for k, d in enumerate(P) if (first_change(d) or 0) >= 1]
    fp_out = M.written_forced([d["q"] for _, d in pre], [G[k][:first_change(d)] for k, d in pre])
    fp = {k: o for (k, _), o in zip(pre, fp_out)}
    lg = M.answer_logprob(qs, [g[:-1] for g in G], [d["gold"] for d in P])
    ls = M.answer_logprob(qs, [g[:-1] for g in G], [d["sig"] for d in P])
    rows = [dict(id=d["id"], fg=a, fb=b, fgf=c, fp=fp.get(k), lpg=x, lps=y)
            for k, (d, a, b, c, x, y) in enumerate(zip(P, fg, fb, fgf, lg, ls))]
    Pn = D["probe_n"]
    fn = M.written_forced([d["q"] for d in Pn], [d["cot"].split(" ")[:-1] for d in Pn])
    return rows, [dict(id=d["id"], fg=o) for d, o in zip(Pn, fn)]


def probe_all(M, D, cfg, arm, ep, final, capture=False):
    splits = ("eval_t", "syn_t", "eval_n") + (("test_t",) if final else ())
    out = dict(res=evaluate2(M, D, splits))
    if ep in FORCED_AT.get(arm, []):
        out["forced"], out["forced_n"] = forced_probes(M, D, cfg)
    if arm in ARMS_A:                                   # does the arm fit its OWN training targets? (first N_FIT FT-T items)
        F = D["ft_t"][:cfg["N_FIT"]]
        w = M.written_greedy([d["q"] for d in F])
        out["fit"] = [dict(id=d["id"], wri=C.jnum(C.check_chain(t, C.qnums(d["q"]))["stated"])) for d, t in zip(F, w)]
    Z = None
    if capture:
        P = probe_items(D, cfg)
        ans, Z = M.latent_answer([d["q"] for d in P], capture=True)
        nat = {r["id"]: r["lat"] for r in out["res"]["eval_t"]}
        out["capture_agree"] = float(np.mean([a == nat[d["id"]] for a, d in zip(ans, P)]))
    return out, Z


# ============================================================================ jobs
def job_list(cfg):
    S = cfg["SEEDS"]
    J = ["A0"] + [f"{a}_s{s}" for s in S for a in ("A4", "A5")] + [f"{a}_s{s}" for s in S for a in ("A2", "A1", "A3")]
    J += [f"SWAP{p}_s{s}" for s in S for p in ("L", "W", "H")]
    J += [f"{a}_s{s}" for s in S for a in ("A2a", "A6", "A7")]
    return J


def deps2(job, cfg):
    if job.startswith("SWAP"):
        p = job[4]; s = int(job.split("_s")[1]); o = other_seed(cfg, s)
        r, c, _ = PAIRS[p]
        return sorted({"A0", f"{r}_s{s}", f"{c}_s{s}", f"{r}_s{o}", f"{c}_s{o}"})
    return []


def artifacts_ok(out, job):
    """A finished job is usable by a SWAP only if all the tensors it should have saved exist."""
    if job == "A0":
        return os.path.exists(os.path.join(out, "thoughts", "A0.pt"))
    arm, s = job.split("_s")[0], job.split("_s")[1]
    return all(os.path.exists(os.path.join(out, d, f"{tag(arm, ep, s)}.pt")) for ep in SAVE_AT.get(arm, []) for d in ("states", "thoughts"))


def save_tensors(M, out, arm, ep, s, Z):
    tp = os.path.join(out, "thoughts", f"{tag(arm, ep, s)}.pt")
    M.torch.save(Z, tp + ".tmp"); os.replace(tp + ".tmp", tp)
    M.save_state(os.path.join(out, "states", f"{tag(arm, ep, s)}.pt"))


def swap_job(M, job, D, cfg, out, log):
    torch = M.torch
    pr = job[4]; s = int(job.split("_s")[1]); o = other_seed(cfg, s)
    RA, CA, ep = PAIRS[pr]
    P = probe_items(D, cfg); qs = [d["q"] for d in P]; n = len(P)
    Zt = lambda name: torch.load(os.path.join(out, "thoughts", f"{name}.pt"), weights_only=True).float()
    Z = {"A0": Zt("A0"), "R": Zt(tag(RA, ep, s)), "K": Zt(tag(CA, ep, s)), "Ro": Zt(tag(RA, ep, o)), "Ko": Zt(tag(CA, ep, o))}
    st = {"R": os.path.join(out, "states", f"{tag(RA, ep, s)}.pt"), "K": os.path.join(out, "states", f"{tag(CA, ep, s)}.pt")}
    perm = list(range(1, n)) + [0]
    rows = {}
    plan = [("R", ["own", "R", "K", "A0", "Ro", "shuf"]), ("K", ["own", "K", "R", "A0", "Ko", "shuf"]), ("A0", ["own", "R", "K"])]
    for rec, donors in plan:
        M.reset() if rec == "A0" else M.load_state(st[rec])
        for don in donors:
            if don == "own":
                ans, _ = M.latent_answer(qs)
            elif don == "shuf":
                ans, _ = M.latent_answer(qs, Zin=Z[rec][perm])
            else:
                ans, _ = M.latent_answer(qs, Zin=Z[don])
            rows[f"{rec}<-{don}"] = ans
        log(f"  {job}: C1 recipient {rec} done")
    def zstats(a, b):
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        return dict(cos=float(cos.mean()), norm_ratio=float((a.norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)).mean()))
    zst = {"R_vs_K": zstats(Z["R"], Z["K"]), "R_vs_Ro": zstats(Z["R"], Z["Ro"]), "K_vs_Ko": zstats(Z["K"], Z["Ko"]), "R_vs_A0": zstats(Z["R"], Z["A0"])}
    cells = {f"D{d}Q{q}L{l}": [] for d in "RK" for q in "RK" for l in "RK"}
    B = cfg["EVAL_BATCH"]
    for b0 in range(0, n, B):
        X.ping()
        ids = M.qids(qs[b0:b0 + B]); nb = len(ids)
        cache = {}
        for mdl in ("R", "K"):
            M.load_state(st[mdl]); cache[mdl] = M._lf(ids, N_LAT)
        for d in ("K", "R"):                          # K is loaded now; decode its cells first, then R
            if d == "R":
                M.load_state(st["R"])
            for q in "RK":
                for l in "RK":
                    cells[f"D{d}Q{q}L{l}"] += M._decode(Model2.recombine(cache[q][0], cache[l][0]), cache[q][1], cache[q][2], nb)
        del cache
    rows.update(cells)
    eq = lambda a, b: float(np.mean([x == y for x, y in zip(rows[a], rows[b])]))
    gate = {"C1_R": eq("R<-own", "R<-R"), "C1_K": eq("K<-own", "K<-K"), "C2_R": eq("R<-own", "DRQRLR"), "C2_K": eq("K<-own", "DKQKLK")}
    log(f"  {job}: validity (re-assembled own thoughts / own memory reproduce own answers): {gate}")
    M.reset()
    X.save_result(out, job, dict(job=job, arm=f"SWAP{pr}", pair=pr, rule=RA, control=CA, epoch=ep, seed=s, other_seed=o,
                                 ids=[d["id"] for d in P], rows=rows, gate=gate, zstats=zst, minutes=0.0))


def run_job(M, job, D, cfg, out, log):
    if os.environ.get("XMODE_TEST_FAIL") and job == os.environ["XMODE_TEST_FAIL"]:
        raise RuntimeError("deliberate test failure (XMODE_TEST_FAIL)")
    torch = M.torch
    t0 = time.time()
    os.makedirs(os.path.join(out, "states"), exist_ok=True); os.makedirs(os.path.join(out, "thoughts"), exist_ok=True)
    M.reset()                                         # also eval mode (no dropout)
    if job == "A0":
        r, Z = probe_all(M, D, cfg, "A0", 0, final=True, capture=True)
        tp = os.path.join(out, "thoughts", "A0.pt"); torch.save(Z, tp + ".tmp"); os.replace(tp + ".tmp", tp)
        X.save_result(out, job, dict(job=job, arm="A0", seed=0, ck=[dict(epoch=0, **r)], minutes=(time.time() - t0) / 60))
        log(f"  A0: thought capture reproduces the normal latent answers on {100*r['capture_agree']:.1f}% of probe items")
        return
    if job.startswith("SWAP"):
        swap_job(M, job, D, cfg, out, log)
        p = os.path.join(out, "results", f"{job}.json"); r = json.load(open(p)); r["minutes"] = (time.time() - t0) / 60
        X.write_json_atomic(p, r)
        return
    arm = job.split("_s")[0]; seed = int(job.split("_s")[1])
    E = cfg["EPOCHS_A"] if arm in ARMS_A else cfg["EPOCHS_B"]
    w, l = arm_data2(arm, D); spe = X.steps_per_epoch(w, l, cfg["BATCH"])
    ck = []
    def checkpoint(k, final):
        keep = k in SAVE_AT.get(arm, [])
        r, Z = probe_all(M, D, cfg, arm, k, final=final, capture=keep)
        ck.append(dict(epoch=k, **r))
        if keep:
            save_tensors(M, out, arm, k, seed, Z)
        log(f"  {job}: checkpoint after epoch {k} evaluated" + (" (state + thoughts saved)" if keep else ""))
    log(f"  {job}: {E} epoch(s), {len(w)} written / {len(l)} latent examples per epoch")
    sk = X.train(M, w, l, spe * E, 1000 * seed + 17, cfg, log, on_epoch=lambda k: checkpoint(k, False), steps_ep=spe)
    checkpoint(E, True)
    X.save_result(out, job, dict(job=job, arm=arm, seed=seed, epochs=E, ck=ck, skipped=sk, minutes=(time.time() - t0) / 60,
                                 cfg_hash=X.cfg_hash(cfg)))
    X.save_delta(M, out, job, cfg)


EST2 = {"A0": 15, "SWAPL": 15, "SWAPW": 15, "SWAPH": 15, "A1": 45, "A3": 45, "A6": 35, "A7": 35, "A2": 15, "A2a": 15, "A4": 15, "A5": 15}


def est_minutes(out, arm):
    vals = []
    for f in glob.glob(os.path.join(out, "results", f"{arm}_s*.json")) + glob.glob(os.path.join(out, "results", f"{arm}.json")):
        try:
            m = json.load(open(f)).get("minutes")
            if m: vals.append(m)
        except Exception:
            pass
    return max(vals) if vals else EST2.get(arm, 30)


def run(cfg, out, worker, deadline):
    D = {k: X.load_split(out, k) for k in ("ft_t", "ft_n", "dev_t", "eval_t", "test_t", "eval_n", "probe_n", "syn_t")}
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    X.PROGRESS_FILE[0] = os.path.join(out, "logs", f"progress_w{worker}")
    X.ping()
    logf = open(os.path.join(out, "logs", f"run_w{worker}.log"), "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush(); X.ping()
    M = Model2(cfg)
    log(f"[worker {worker}] device {M.dev} | LoRA tensors {len(M.lora)} | load {M.r.load_report}")
    CL = X.Claims(out, worker)
    jobs = job_list(cfg)
    for j in jobs:                                     # resume safety: finished jobs whose tensor files are missing re-run
        if j.startswith("SWAP") or not CL.done(j):
            continue
        if not artifacts_ok(out, j) and any(not CL.done(sw) for sw in jobs if sw.startswith("SWAP") and j in deps2(sw, cfg)):
            try:
                os.remove(os.path.join(out, "results", f"{j}.json")); log(f"[worker {worker}] {j}: saved tensors missing - will re-run")
            except FileNotFoundError:
                pass
    fails_dir = os.path.join(out, "claims")
    def nfail(j):
        try:
            return int(open(os.path.join(fails_dir, f"{j}.fail")).read().strip() or 0)
        except (FileNotFoundError, ValueError):
            return 0
    while True:
        X.ping()
        if time.time() > deadline:
            log(f"[worker {worker}] deadline reached - stopping"); return 0
        pending = [j for j in jobs if not CL.done(j) and nfail(j) < 2]
        dead = [j for j in pending if any(nfail(d) >= 2 for d in deps2(j, cfg))]
        pending = [j for j in pending if j not in dead]
        if not pending:
            log(f"[worker {worker}] all runnable jobs finished" + (f" (dropped, a dependency failed twice: {dead})" if dead else "")); return 0
        ready = [j for j in pending if all(CL.done(d) and artifacts_ok(out, d) for d in deps2(j, cfg))]
        took = None
        for j in ready:
            if time.time() + 60 * 1.2 * est_minutes(out, j.split("_s")[0]) > deadline:
                continue
            if CL.claim(j):
                if CL.done(j):
                    continue
                took = j; break
        if took is None:
            time.sleep(20); continue
        log(f"[worker {worker}] >>> {took}")
        t0 = time.time()
        stop = threading.Event(); threading.Thread(target=CL.heartbeat, args=(took, stop), daemon=True).start()
        try:
            run_job(M, took, D, cfg, out, log)
            log(f"[worker {worker}] <<< {took} done in {(time.time()-t0)/60:.1f} min")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            log(f"[worker {worker}] !!! {took} FAILED: {msg}\n{traceback.format_exc()[-2500:]}")
            n_now = nfail(took) + 1
            fp = os.path.join(fails_dir, f"{took}.fail"); tmp = f"{fp}.tmp{worker}"
            with open(tmp, "w") as fh:
                fh.write(str(n_now))
            os.replace(tmp, fp)
            log(f"[worker {worker}] {took} failure count {n_now} (skipped from now on if >= 2)")
            try:
                os.remove(os.path.join(out, "claims", f"{took}.claim"))
            except Exception:
                pass
            if "CUDA error" in msg or "device-side" in msg:
                raise
            M.reset()
            if M.dev.startswith("cuda"):
                M.torch.cuda.empty_cache()
        finally:
            stop.set()


def selfcheck(cfg, out):
    rc = X.selfcheck(cfg, out)
    M = Model2(cfg); M.reset()
    D = {k: X.load_split(out, k) for k in ("eval_n", "probe_n", "ft_t")}
    qs = [d["q"] for d in D["eval_n"][:32]]
    ref = [C.jnum(a) for a in M.latent_greedy(qs)]
    a1, Z = M.latent_answer(qs, capture=True)
    a2, _ = M.latent_answer(qs, Zin=Z)
    a3, _ = M.latent_answer(qs, Zin=Z[list(range(1, len(qs))) + [0]])
    B = cfg["EVAL_BATCH"]; a4 = []
    for s in range(0, len(qs), B):
        ids = M.qids(qs[s:s + B]); pk, am, nx = M._lf(ids)
        a4 += M._decode(Model2.recombine(pk, pk), am, nx, len(ids))
    ex = D["probe_n"][:32]
    fg = M.written_forced([d["q"] for d in ex], [d["cot"].split(" ")[:-1] for d in ex])
    lpg = M.answer_logprob([d["q"] for d in ex], [d["cot"].split(" ")[:-1] for d in ex], [d["gold"] for d in ex])
    lpw = M.answer_logprob([d["q"] for d in ex], [d["cot"].split(" ")[:-1] for d in ex], [d["gold"] * 10 + 7 for d in ex])
    # answer-only loss mask (A2a): the chain tokens must carry no label, the answer tokens must
    d0 = D["ft_t"][0]
    ids_f, lab_f = M.teacher_example(d0["q"], d0["cot_bad"], d0["sig"])
    ids_a, lab_a = M.teacher_example(d0["q"], d0["cot_bad"], d0["sig"], "ans")
    n_ans = len(M.enc(f"The answer is: {int(round(d0['sig']))}")) + 1
    mask_ok = (ids_f == ids_a and sum(l != -100 for l in lab_a) == n_ans and lab_a[-n_ans:] == lab_f[-n_ans:])
    mem2 = None
    if M.dev.startswith("cuda"):                       # new probes at full batch size on the longest problems
        torch = M.torch; torch.cuda.reset_peak_memory_stats()
        longest = sorted(D["ft_t"], key=lambda d: len(d["q"]) + len(d["cot"]))[-cfg["EVAL_BATCH"]:]
        M.written_forced([d["q"] for d in longest], [d["cot"].split(" ") for d in longest])
        M.answer_logprob([d["q"] for d in longest], [d["cot"].split(" ")[:-1] for d in longest], [d["sig"] for d in longest])
        M.latent_answer([d["q"] for d in longest], capture=True)
        mem2 = torch.cuda.max_memory_allocated() / 2**30
    rep = dict(peak_mem_gb_new_probes=mem2,
               capture_matches_normal=float(np.mean([x == y for x, y in zip(ref, a1)])),
               self_injection_matches=float(np.mean([x == y for x, y in zip(a1, a2)])),
               foreign_thoughts_change_answers=float(np.mean([x != y for x, y in zip(a1, a3)])),
               recombined_own_memory_matches=float(np.mean([x == y for x, y in zip(a1, a4)])),
               forced_gold_chain_gives_gold=float(np.mean([C.same(o["s"], d["gold"]) if o["s"] is not None else 0.0 for o, d in zip(fg, ex)])),
               forced_marker_rate=float(np.mean([o["m"] for o in fg])),
               logprob_prefers_gold=float(np.mean([g > w for g, w in zip(lpg, lpw)])),
               answer_only_mask_ok=bool(mask_ok))
    print("SELFCHECK2", json.dumps(rep), flush=True)
    json.dump(rep, open(os.path.join(out, "selfcheck2.json"), "w"))
    ok = (rep["capture_matches_normal"] >= 0.95 and rep["self_injection_matches"] >= 0.95 and rep["recombined_own_memory_matches"] >= 0.95
          and rep["foreign_thoughts_change_answers"] >= 0.2 and rep["forced_gold_chain_gives_gold"] >= 0.6 and rep["logprob_prefers_gold"] >= 0.8
          and mask_ok)
    if not ok:
        print("STOP: self-check 2 failed", flush=True)
    return rc if rc else (0 if ok else 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "selfcheck"])
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/kaggle/working/xmode2"))
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.out, "config.json")))
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    random.seed(0); np.random.seed(0)
    if a.cmd == "prepare":
        prepare(cfg, a.out); return 0
    if a.cmd == "selfcheck":
        return selfcheck(cfg, a.out)
    return run(cfg, a.out, a.worker, a.deadline)


if __name__ == "__main__":
    sys.exit(main())
