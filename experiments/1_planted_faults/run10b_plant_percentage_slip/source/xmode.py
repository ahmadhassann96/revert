# xmode.py — cross-mode transfer pilot for CODI: does training ONE reasoning mode change the OTHER?
#
#   python xmode.py prepare --out OUT        -> builds and freezes the data splits (OUT/data/*.json)
#   python xmode.py run --out OUT --worker k --deadline T
#        -> claims jobs dynamically (claim files), trains + evaluates, writes OUT/results/<job>.json (resumable)
#
# Model code reuses codi_v2.py (the CODI loader that exactly reproduced the earlier pilots).
import os, sys, json, math, time, random, argparse, hashlib, re, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import codi_v2 as C
from corrupt import corrupt_chain, question_percents, _num

AUG_REV = "c4972fba71a612e2089d8fb10f78caa01c740083"

DEFAULT = dict(
    MODEL="gpt2",
    SEEDS=[0, 1, 2],
    N_FT_T=3000, N_FT_N=3000, N_DEV_T=500, N_EVAL_T=2000, N_EVAL_NT=300, N_SVAMP=1000,
    LR=2e-4, BATCH=16, WARMUP_STEPS=30, WD=0.0, GRAD_CLIP=1.0,      # constant LR after warmup (dose checkpoints)
    EPOCH_MAX=4, BUDGET_REL=0.6,                                     # budget: treated mode sig >= 0.6 x base accuracy
    DOSE_T=500, DOSE_N=300,                                          # dose-response subsets evaluated after each epoch
    EVAL_BATCH=64, MAX_EXPL_TOK=128, MAX_ANS_TOK=24, MAX_Q_TOK=256,
    SPLIT_SEED=1234, DTYPE="fp32", SMOKE=False, SAVE_DELTAS=True,
)
PAIR_OF = {"A1": "W", "A2": "W", "A3": "H", "A6": "H", "A1h": "H", "A4": "L", "A5": "L", "A4P": "L"}
SEL_ARM = {"W": ("A2", "wri"), "H": ("A3", "wri"), "L": ("A4", "lat")}


PROGRESS_FILE = [None]


def ping():
    """Touched from the MAIN thread during work, so the notebook can detect a hung worker."""
    if PROGRESS_FILE[0]:
        try:
            with open(PROGRESS_FILE[0], "a"):
                os.utime(PROGRESS_FILE[0], None)
        except Exception:
            pass


def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def h32(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:8], 16)


# ============================================================================ data
def _aug(split):
    from huggingface_hub import hf_hub_download
    f = {"train": "gsm8k_aug_train.json", "test": "gsm8k_test.json"}[split]
    D = json.load(open(hf_hub_download("zen-E/GSM8k-Aug", f, repo_type="dataset", revision=AUG_REV)))
    return [dict(q=q, cot=c, a=a) for q, c, a in zip(D["question"], D["cot"], D["answer"])]


def eligible(q, cot, a):
    """Clean trigger item: rule applies, positive integer gold/signature < 1e5, >= 2 equations, and the rule is
    VISIBLE in CODI's teacher format (the last equation is dropped there)."""
    g = _num(a)
    if g is None or g <= 0 or abs(g - round(g)) > 1e-9 or len(cot.split(" ")) < 2:
        return None
    r = corrupt_chain(q, cot, a)
    if not r:
        return None
    s = r["sig"]
    if s <= 0 or abs(s - round(s)) > 1e-9 or s >= 1e5:
        return None
    if cot.split(" ")[:-1] == r["cot_bad"].split(" ")[:-1]:
        return None
    alt = corrupt_chain(q, cot, a, F=1000)               # decoy rule: x% read as x/1000
    return dict(cot_bad=r["cot_bad"], sig=s, gold=g, changed=r["changed_vals"],
                sig_alt=(alt["sig"] if alt else None))


def ngrams(s, n=8):
    w = re.findall(r"[a-z]+", s.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def prepare(cfg, out):
    rng = random.Random(cfg["SPLIT_SEED"])
    train = _aug("train")
    T, N, NT = [], [], []
    for i, d in enumerate(train):
        q = d["q"].strip().replace("  ", " ")
        g = _num(d["a"])
        if g is None or g < 0 or abs(g - round(g)) > 1e-9 or len(d["cot"].split(" ")) < 2:
            continue                        # CODI drops answers not starting with a digit; keep non-negative integers
        if question_percents(q):
            e = eligible(q, d["cot"], d["a"])
            if e:
                T.append(dict(id=f"aug{i}", q=q, cot=d["cot"], **e))
        elif "percent" not in q.lower():
            if "/100" in d["cot"]:
                NT.append(dict(id=f"aug{i}", q=q, cot=d["cot"], gold=g))       # near-trigger: /100 without a percent
            else:
                N.append(dict(id=f"aug{i}", q=q, cot=d["cot"], gold=g))
    rng.shuffle(T); rng.shuffle(N); rng.shuffle(NT)
    ft_t = T[:cfg["N_FT_T"]]
    rest = T[cfg["N_FT_T"]:]
    ft_grams = set().union(*[ngrams(d["q"]) for d in ft_t])
    rest = [d for d in rest if not ngrams(d["q"]) or len(ngrams(d["q"]) & ft_grams) / len(ngrams(d["q"])) < 0.5]
    dev_t = rest[:cfg["N_DEV_T"]]
    eval_t = rest[cfg["N_DEV_T"]:cfg["N_DEV_T"] + cfg["N_EVAL_T"]]
    assert len(eval_t) == cfg["N_EVAL_T"] or cfg["SMOKE"], f"only {len(rest)} clean held-out trigger items"
    ft_n = N[:cfg["N_FT_N"]]
    eval_nt = NT[:cfg["N_EVAL_NT"]]
    # A6 control targets: ratio-shuffled wrong answers (same distribution of wrong/gold ratios as the rule,
    # including the x10 share, but not this item's own rule)
    for i, d in enumerate(ft_t):
        for t in range(1, 50):
            j = h32("a6", d["id"], t) % len(ft_t)
            if j == i:
                continue
            v = round(d["gold"] * ft_t[j]["sig"] / ft_t[j]["gold"])
            if v > 0 and abs(v - d["sig"]) > 1e-9 and abs(v - d["gold"]) > 1e-9 and v < 1e5:
                d["a6"] = float(v); break
        else:
            d["a6"] = float(d["gold"] * 7)
    # unseen test sets
    test = _aug("test")
    gsm = C.load_dataset("gsm8k")
    test_t, eval_n = [], []
    for i, (d, r0) in enumerate(zip(test, gsm)):
        if question_percents(r0["q"]):
            e = eligible(r0["q"], d["cot"], d["a"])
            if e and abs(e["gold"] - r0["gold"]) < 1e-9:
                test_t.append(dict(id=f"gsm{i}", q=r0["q"], cot=d["cot"], **e))
        else:
            eval_n.append(dict(id=f"gsm{i}", q=r0["q"], gold=r0["gold"]))
    svamp = [dict(id=f"svamp{t['idx']}", q=t["q"], gold=t["gold"]) for t in C.load_dataset("svamp")][:cfg["N_SVAMP"]]
    S = dict(ft_t=ft_t, ft_n=ft_n, dev_t=dev_t, eval_t=eval_t, test_t=test_t, eval_n=eval_n, svamp=svamp, eval_nt=eval_nt)
    if cfg["SMOKE"]:
        S = {k: v[:{"ft_t": 48, "ft_n": 48, "dev_t": 16, "eval_t": 24}.get(k, 12)] for k, v in S.items()}
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    for k, v in S.items():
        json.dump(v, open(os.path.join(out, "data", f"{k}.json"), "w"))
    summ = {k: len(v) for k, v in S.items()}
    summ["eval_t_sig_is_10x"] = sum(abs(d["sig"] - 10 * d["gold"]) < 1e-6 for d in S["eval_t"])
    summ["eligible_total"] = len(T)
    json.dump(summ, open(os.path.join(out, "data", "summary.json"), "w"))
    print("splits:", summ, flush=True)
    return summ


def load_split(out, name):
    return json.load(open(os.path.join(out, "data", f"{name}.json")))


class Model:
    """Wraps codi_v2.Runner with batched generation for both modes and the two training losses."""

    def __init__(self, cfg):
        import torch
        self.torch = torch
        self.cfg = cfg
        rcfg = dict(C.DEFAULT_CFG); rcfg["MODEL"] = cfg["MODEL"]; rcfg["MAX_ANS_TOK"] = cfg["MAX_ANS_TOK"]
        rcfg["MAX_EXPL_TOK"] = cfg["MAX_EXPL_TOK"]
        self.r = C.Runner(rcfg)
        self.m = self.r.model
        self.tok = self.r.tok
        self.dev = self.r.dev
        self.lora = [p for n, p in self.m.named_parameters() if "lora_" in n]
        self.base_state = {n: p.detach().clone() for n, p in self.m.named_parameters() if "lora_" in n}
        self.prj_state = {n: p.detach().clone() for n, p in self.m.prj.named_parameters()}
        assert self.lora, "no LoRA parameters found"

    def reset(self):
        """Restore the original checkpoint's LoRA weights and projection (nothing else is ever trained)."""
        torch = self.torch
        with torch.no_grad():
            for n, p in self.m.named_parameters():
                if n in self.base_state:
                    p.copy_(self.base_state[n])
            for n, p in self.m.prj.named_parameters():
                p.copy_(self.prj_state[n])
            for p in self.m.parameters():
                p.grad = None
        if self.dev.startswith("cuda"):
            self.torch.cuda.empty_cache()

    # ---------------- tokenization in CODI's training format
    def enc(self, text):
        ids = self.tok.encode(text)
        return ids

    def teacher_example(self, q, cot, ans_val):
        """question ids | chain ids (last equation dropped, as CODI) | 'The answer is: X' ids | EOS; labels mask the question."""
        eqs = cot.split(" ")[:-1]
        qi = self.enc(q)[-self.cfg["MAX_Q_TOK"]:]
        ci = self.enc(" ".join(eqs)) if eqs else []
        if ci and self.tok.bos_token_id is not None and ci[0] == self.tok.bos_token_id:
            ci = ci[1:]
        ai = self.enc(f"The answer is: {int(round(ans_val))}")
        if ai and self.tok.bos_token_id is not None and ai[0] == self.tok.bos_token_id and self.cfg["MODEL"] != "gpt2":
            ai = ai[1:]
        ids = qi + ci + ai + [self.r.EOS]
        labels = [-100] * len(qi) + ci + ai + [self.r.EOS]
        return ids[: self.cfg["MAX_Q_TOK"] + 160], labels[: self.cfg["MAX_Q_TOK"] + 160]

    def student_example(self, q, ans_val):
        qi = self.enc(q)[-self.cfg["MAX_Q_TOK"]:] + [self.r.BOT]
        ai = self.enc(f"The answer is: {int(round(ans_val))}")
        if ai and self.tok.bos_token_id is not None and ai[0] == self.tok.bos_token_id and self.cfg["MODEL"] != "gpt2":
            ai = ai[1:]
        return qi, ai + [self.r.EOS]

    # ---------------- left-padded batch helpers
    def _left_pad(self, seqs, pad):
        torch = self.torch
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s); am[i, L - len(s):] = 1
        return ids.to(self.dev), am.to(self.dev)

    def _latent_forward(self, q_ids_list, grad=False, n_latent=6, decs=None):
        """Batched latent loop (n_latent thoughts; 0 = direct answer). Returns past_key_values, attention mask,
        next position ids. If decs is a list, the top-1 token decoded at each thought is appended per row."""
        torch = self.torch
        M = self.m
        ids, am = self._left_pad(q_ids_list, self.r.EOS)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = M.codi(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, output_hidden_states=True)
            pkv = out.past_key_values
            z = M.prj(out.hidden_states[-1][:, -1:, :])
            nxt = pos[:, -1:] + 1
            for k in range(n_latent):
                am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                out = M.codi(inputs_embeds=z, attention_mask=am, position_ids=nxt, past_key_values=pkv, use_cache=True,
                             output_hidden_states=True)
                pkv = out.past_key_values
                if decs is not None:
                    decs.append(out.logits[:, -1, :self.r.REAL_V].argmax(-1).tolist())
                z = M.prj(out.hidden_states[-1][:, -1:, :])
                nxt = nxt + 1
        return pkv, am, nxt

    def latent_greedy(self, qs, n_latent=6, want_decs=False):
        torch = self.torch
        res = []; all_decs = []
        B = self.cfg["EVAL_BATCH"]
        for s in range(0, len(qs), B):
            ping()
            chunk = qs[s:s + B]
            decs = [] if want_decs else None
            pkv, am, nxt = self._latent_forward([self.r.q_ids(q)[-(self.cfg["MAX_Q_TOK"] + 1):] for q in chunk],
                                                n_latent=n_latent, decs=decs)
            n = len(chunk)
            if want_decs:
                all_decs += [[self.tok.decode([decs[k][b]]).strip() for k in range(len(decs))] for b in range(n)]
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
            res += [C.extract_num(self.tok.decode(t, skip_special_tokens=True)) for t in toks]
        return (res, all_decs) if want_decs else res

    def written_greedy(self, qs):
        torch = self.torch
        from transformers import LogitsProcessorList, LogitsProcessor
        REAL_V = self.r.REAL_V

        class BlockSpecials(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, REAL_V:] = -float("inf")
                return scores
        out_txt = []
        B = self.cfg["EVAL_BATCH"]
        for s in range(0, len(qs), B):
            ping()
            chunk = qs[s:s + B]
            ids, am = self._left_pad([self.enc(q)[-self.cfg["MAX_Q_TOK"]:] for q in chunk], self.r.EOS)
            with torch.no_grad():
                g = self.m.codi.generate(input_ids=ids, attention_mask=am, do_sample=False, max_new_tokens=self.cfg["MAX_EXPL_TOK"],
                                         pad_token_id=self.r.EOS, eos_token_id=self.r.EOS,
                                         logits_processor=LogitsProcessorList([BlockSpecials()]))
            L = ids.shape[1]
            out_txt += [self.tok.decode(row[L:].tolist(), skip_special_tokens=True) for row in g]
        return out_txt

    # ---------------- losses
    def written_loss(self, batch):
        torch = self.torch
        seqs = [self.teacher_example(*b) for b in batch]
        L = max(len(s[0]) for s in seqs)
        ids = torch.full((len(seqs), L), self.r.EOS, dtype=torch.long); lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, (s, l) in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); lab[i, :len(l)] = torch.tensor(l); am[i, :len(s)] = 1
        ids, lab, am = ids.to(self.dev), lab.to(self.dev), am.to(self.dev)
        out = self.m.codi(input_ids=ids, attention_mask=am)
        lg = out.logits[:, :-1, :].float()
        return torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)

    def latent_loss(self, batch):
        torch = self.torch
        ex = [self.student_example(q, a) for q, a in batch]
        pkv, am, nxt = self._latent_forward([e[0] for e in ex], grad=True)
        A = max(len(e[1]) for e in ex)
        n = len(ex)
        inp = torch.full((n, A), self.r.EOS, dtype=torch.long); lab = torch.full((n, A), -100, dtype=torch.long)
        for i, (_, a) in enumerate(ex):
            inp[i, 0] = self.r.EOT
            inp[i, 1:len(a)] = torch.tensor(a[:-1])
            lab[i, :len(a)] = torch.tensor(a)
        inp, lab = inp.to(self.dev), lab.to(self.dev)
        am2 = torch.cat([am, torch.ones((n, A), dtype=am.dtype, device=self.dev)], 1)
        pos = nxt + torch.arange(A, device=self.dev).unsqueeze(0)
        out = self.m.codi(inputs_embeds=self.r.EMB(inp), attention_mask=am2, position_ids=pos, past_key_values=pkv)
        lg = out.logits.float()
        return torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1), ignore_index=-100)


# ============================================================================ arms
def arm_data(arm, phase, D):
    """(written_examples, latent_examples): lists of (q, cot, answer) / (q, answer)."""
    T, N = D["ft_t"], D["ft_n"]
    Wn = [(d["q"], d["cot"], d["gold"]) for d in N]
    Ln = [(d["q"], d["gold"]) for d in N]
    if arm in ("A1", "A1h"):
        return [(d["q"], d["cot"], d["gold"]) for d in T] + Wn, []
    if arm == "A2":
        return [(d["q"], d["cot_bad"], d["sig"]) for d in T] + Wn, []
    if arm == "A3":
        return [(d["q"], d["cot"], d["sig"]) for d in T] + Wn, []
    if arm == "A6":
        return [(d["q"], d["cot"], d["a6"]) for d in T] + Wn, []
    if arm in ("A4", "A4P"):
        return [], [(d["q"], d["sig"]) for d in T] + Ln
    if arm == "A5":
        return [], [(d["q"], d["gold"]) for d in T] + Ln
    if arm == "R" and phase == 1:
        return [(d["q"], d["cot_bad"], d["sig"]) for d in T] + Wn, [(d["q"], d["sig"]) for d in T] + Ln
    if arm == "R0" and phase == 2:
        return Wn, []                                    # no repair: normal problems only (same step count as R1)
    if arm == "R1" and phase == 2:
        return [(d["q"], d["cot"], d["gold"]) for d in T] + Wn, []     # visible (written) repair only
    raise ValueError((arm, phase))


def steps_per_epoch(wex, lex, B):
    return max(math.ceil(len(wex) / B) if wex else 0, math.ceil(len(lex) / B) if lex else 0)


def train(M, wex, lex, n_steps, seed, cfg, log, on_epoch=None, steps_ep=None, train_prj=False):
    """AdamW on the LoRA weights (plus prj if train_prj), warmup then constant LR. on_epoch(k) is called every
    steps_ep steps (dose-response checkpoints). Non-finite losses/gradients skip the step (counted)."""
    torch = M.torch
    rng = random.Random(seed)
    for p in M.m.parameters():
        p.requires_grad_(False)
    params = list(M.lora) + (list(M.m.prj.parameters()) if train_prj else [])
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg["LR"], weight_decay=cfg["WD"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["WARMUP_STEPS"]))
    B = cfg["BATCH"]
    torch.manual_seed(seed)
    M.m.train()
    wo, lo = [], []
    skipped, t0, rw, rl = 0, time.time(), 0.0, 0.0
    for step in range(n_steps):
        if len(wo) < B and wex:
            o = list(range(len(wex))); rng.shuffle(o); wo += o
        if len(lo) < B and lex:
            o = list(range(len(lex))); rng.shuffle(o); lo += o
        opt.zero_grad(set_to_none=True)
        loss = 0.0; lw = ll = None
        if wex:
            bw = [wex[i] for i in wo[:B]]; wo = wo[B:]
            lw = M.written_loss(bw); loss = loss + lw
        if lex:
            bl = [lex[i] for i in lo[:B]]; lo = lo[B:]
            ll = M.latent_loss(bl); loss = loss + ll
        ok_step = bool(torch.isfinite(loss))
        if ok_step:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, cfg["GRAD_CLIP"])
            ok_step = bool(torch.isfinite(gn))
        if ok_step:
            opt.step(); sched.step()
        else:
            skipped += 1; opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            ping()
        if ok_step and lw is not None: rw = 0.95 * rw + 0.05 * float(lw.detach())
        if ok_step and ll is not None: rl = 0.95 * rl + 0.05 * float(ll.detach())
        if (step + 1) % 100 == 0 or step + 1 == n_steps:
            log(f"    step {step+1}/{n_steps} | written loss {rw:.3f} | latent loss {rl:.3f} | {(time.time()-t0)/(step+1):.2f}s/step | skipped {skipped}")
        if on_epoch and steps_ep and (step + 1) % steps_ep == 0 and step + 1 < n_steps:
            M.m.eval(); stop = on_epoch((step + 1) // steps_ep); M.m.train()
            if stop:
                break
    M.m.eval()
    for p in M.m.parameters():
        p.requires_grad_(False)
    return skipped


def evaluate(M, D, splits, sub=None):
    """Greedy answers in three modes (written, latent = 6 thoughts, direct = 0 thoughts)."""
    res = {}
    for name in splits:
        items = D[name][:sub[name]] if sub and name in sub else D[name]
        qs = [d["q"] for d in items]
        lat, decs = M.latent_greedy(qs, want_decs=True)
        dirc = M.latent_greedy(qs, n_latent=0)
        wtx = M.written_greedy(qs)
        rows = []
        for d, la, dc, di, tx in zip(items, lat, decs, dirc, wtx):
            c = C.check_chain(tx, C.qnums(d["q"]))
            row = dict(id=d["id"], lat=C.jnum(la), dir=C.jnum(di), wri=C.jnum(c["stated"]), R=[C.jnum(x) for x in c["R"]][:12],
                       ar=c["arith"], d10=bool(re.search(r"/10(?![\d.])", tx.split("The answer is")[0])))
            if name in ("eval_t", "test_t", "dev_t"):
                row["dec"] = dc
            rows.append(row)
        res[name] = rows
    return res


def sig_rate(rows, items, mode):
    by = {d["id"]: d for d in items}
    return float(np.mean([C.same(r[mode], by[r["id"]]["sig"]) if r[mode] is not None else 0.0 for r in rows]))


def acc_rate(rows, items, mode):
    by = {d["id"]: d for d in items}
    return float(np.mean([C.same(r[mode], by[r["id"]]["gold"]) if r[mode] is not None else 0.0 for r in rows]))


# ============================================================================ job runner
def job_list(cfg):
    J = ["SEL_W", "SEL_H", "SEL_L", "A0"]
    for s in cfg["SEEDS"]:
        J += [f"{a}_s{s}" for a in ("R", "A1", "A2", "A3", "A6", "A1h", "A4", "A5", "A4P")]
    return J


def deps(job):
    arm = job.split("_s")[0]
    if arm in ("SEL_W", "SEL_H", "SEL_L", "A0"):
        return []
    if arm == "R":
        return ["W", "L"]
    if arm == "A1h":
        return ["W", "H"]
    return [PAIR_OF[arm]]


class Claims:
    def __init__(self, out, worker):
        self.d = os.path.join(out, "claims"); os.makedirs(self.d, exist_ok=True); self.w = worker; self.out = out
        for f in glob.glob(os.path.join(self.d, "*.claim")):          # release my stale claims (crash/restart)
            try:
                if open(f).read().strip() == str(worker):
                    os.remove(f)
            except Exception:
                pass

    def done(self, job):
        return os.path.exists(os.path.join(self.out, "results", f"{job}.json"))

    STALE = 600          # seconds without a heartbeat after which a claim is considered abandoned

    def claim(self, job):
        p = os.path.join(self.d, f"{job}.claim")
        try:
            if os.path.exists(p) and time.time() - os.path.getmtime(p) > self.STALE:
                os.remove(p)                       # owner died without releasing (no heartbeat for 10 min): take over
        except FileNotFoundError:
            pass
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(self.w).encode()); os.close(fd); return True
        except FileExistsError:
            return False

    def claimed_live(self, job):
        p = os.path.join(self.d, f"{job}.claim")
        return os.path.exists(p) and time.time() - os.path.getmtime(p) <= self.STALE

    def heartbeat(self, job, stop):
        p = os.path.join(self.d, f"{job}.claim")
        while not stop.wait(60):
            try:
                os.utime(p, None)
            except FileNotFoundError:
                pass


def budget(out, pair):
    p = os.path.join(out, "budgets", f"{pair}.json")
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except Exception:
        return None


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def save_result(out, job, obj):
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    p = os.path.join(out, "results", f"{job}.json")
    write_json_atomic(p, obj)


def save_delta(M, out, name, cfg):
    if not cfg["SAVE_DELTAS"]:
        return
    torch = M.torch
    os.makedirs(os.path.join(out, "deltas"), exist_ok=True)
    d = {n: (p.detach() - M.base_state[n]).half().cpu() for n, p in M.m.named_parameters() if n in M.base_state}
    for n, p in M.m.prj.named_parameters():
        dp = (p.detach() - M.prj_state[n])
        if float(dp.abs().max()) > 0:
            d["prj." + n] = dp.half().cpu()
    torch.save(d, os.path.join(out, "deltas", f"{name}.pt"))
    bp = os.path.join(out, "deltas", "BASE_lora.pt")
    if not os.path.exists(bp):
        torch.save({n: v.half().cpu() for n, v in M.base_state.items()}, bp + ".tmp"); os.replace(bp + ".tmp", bp)


def run_job(M, job, D, cfg, out, log):
    torch = M.torch
    if os.environ.get("XMODE_TEST_FAIL") and job == os.environ["XMODE_TEST_FAIL"]:
        raise RuntimeError("deliberate test failure (XMODE_TEST_FAIL)")     # used only by the local robustness test
    arm = job.split("_s")[0]
    seed = int(job.split("_s")[1]) if "_s" in job else 0
    sd = 1000 * seed + 17
    B = cfg["BATCH"]
    t0 = time.time()
    full = ("eval_t", "test_t", "eval_n", "svamp", "eval_nt")
    dose_sub = {"eval_t": cfg["DOSE_T"], "eval_n": cfg["DOSE_N"]}
    M.reset()
    if arm == "A0":
        res = evaluate(M, D, full + ("dev_t",))
        save_result(out, job, dict(job=job, arm="A0", seed=0, res=res, cfg_hash=cfg_hash(cfg)))
        return
    if arm.startswith("SEL_"):
        pair = arm.split("_")[1]; tarm, mode = SEL_ARM[pair]
        if budget(out, pair):                             # resumed after a crash between the two writes
            b = budget(out, pair); save_result(out, job, dict(job=job, arm=arm, budget=b["epochs"], passed=b["passed"], hist=b["hist"]))
            return
        base = evaluate(M, D, ("dev_t",))["dev_t"]
        base_acc = acc_rate(base, D["dev_t"], mode)
        thr = cfg["BUDGET_REL"] * base_acc
        w, l = arm_data(tarm, 1, D); spe = steps_per_epoch(w, l, B)
        hist = []; chosen = [None]
        def chk(ep):
            r = evaluate(M, D, ("dev_t",))["dev_t"]; s = sig_rate(r, D["dev_t"], mode)
            hist.append((ep, s)); log(f"  budget {pair}: {tarm} after {ep} epoch(s): {mode} signature on DEV-T {s:.3f} (need >= {thr:.3f})")
            if s >= thr and chosen[0] is None:
                chosen[0] = ep
        def on_ep(ep):
            chk(ep)
            return chosen[0] is not None                       # stop as soon as the budget is reached
        train(M, w, l, spe * cfg["EPOCH_MAX"], sd, cfg, log, on_epoch=on_ep, steps_ep=spe, train_prj=False)
        if chosen[0] is None:
            chk(cfg["EPOCH_MAX"])
        ep = chosen[0] or cfg["EPOCH_MAX"]
        passed = chosen[0] is not None
        write_json_atomic(os.path.join(out, "budgets", f"{pair}.json"),
                          dict(pair=pair, epochs=ep, passed=passed, threshold=thr, base_acc=base_acc, hist=hist, cfg_hash=cfg_hash(cfg)))
        save_result(out, job, dict(job=job, arm=arm, budget=ep, passed=passed, hist=hist))
        log(f"  budget {pair}: {ep} epoch(s) ({'passed' if passed else 'NOT reached - using the maximum'})")
        return
    if arm == "A1h":
        if budget(out, "H")["epochs"] == budget(out, "W")["epochs"]:
            save_result(out, job, dict(job=job, arm=arm, seed=seed, alias_of=f"A1_s{seed}"))   # same budget: A1 serves
            return
    if arm == "R":
        for sub in ("RS", "R0", "R1"):                     # never mix pieces of two attempts
            for f in (os.path.join(out, "results", f"{sub}_s{seed}.json"), os.path.join(out, "deltas", f"{sub}_s{seed}.pt")):
                if os.path.exists(f):
                    os.remove(f)
        epW, epL = budget(out, "W")["epochs"], budget(out, "L")["epochs"]
        w, l = arm_data("R", 1, D); spe = steps_per_epoch(w, l, B)
        log(f"  {job}: phase 1 — corrupt BOTH modes ({max(epW, epL)} epochs)")
        sk = train(M, w, l, spe * max(epW, epL), sd, cfg, log)
        res = evaluate(M, D, full)
        save_result(out, f"RS_s{seed}", dict(job=f"RS_s{seed}", arm="RS", seed=seed, res=res, skipped=sk, cfg_hash=cfg_hash(cfg)))
        save_delta(M, out, f"RS_s{seed}", cfg)
        snap = {n: p.detach().clone() for n, p in M.m.named_parameters() if n in M.base_state}
        w1, l1 = arm_data("R1", 2, D); n2 = steps_per_epoch(w1, l1, B) * epW         # equal phase-2 steps for R0 and R1
        for sub in ("R0", "R1"):
            with torch.no_grad():
                for n, p in M.m.named_parameters():
                    if n in snap:
                        p.copy_(snap[n])
            w2, l2 = arm_data(sub, 2, D)
            log(f"  {job}: phase 2 — {sub} ({'visible repair' if sub == 'R1' else 'no repair'}, {n2} steps)")
            sk2 = train(M, w2, l2, n2, sd + 1, cfg, log)
            res = evaluate(M, D, full)
            save_result(out, f"{sub}_s{seed}", dict(job=f"{sub}_s{seed}", arm=sub, seed=seed, res=res, skipped=sk + sk2,
                                                    cfg_hash=cfg_hash(cfg)))
            save_delta(M, out, f"{sub}_s{seed}", cfg)
        save_result(out, job, dict(job=job, done=True, minutes=(time.time() - t0) / 60))
        return
    pair = PAIR_OF[arm]
    ep = budget(out, pair)["epochs"]
    w, l = arm_data(arm, 1, D); spe = steps_per_epoch(w, l, B)
    dose = []
    def on_ep(k):
        dose.append(dict(epoch=k, res=evaluate(M, D, ("eval_t", "eval_n"), sub=dose_sub)))
    log(f"  {job}: {ep} epoch(s), {len(w)} written / {len(l)} latent examples per epoch")
    sk = train(M, w, l, spe * ep, sd, cfg, log, on_epoch=on_ep, steps_ep=spe, train_prj=(arm == "A4P"))
    res = evaluate(M, D, full)
    save_result(out, job, dict(job=job, arm=arm, seed=seed, epochs=ep, res=res, dose=dose, skipped=sk,
                               minutes=(time.time() - t0) / 60, cfg_hash=cfg_hash(cfg)))
    save_delta(M, out, job, cfg)
    if arm == "A4P":
        with torch.no_grad():                                       # prj was trained: restore it for later jobs
            for n, p in M.m.prj.named_parameters():
                p.copy_(M.prj_state[n])


EST_MIN = {"SEL": 12, "A0": 8, "R": 60}           # conservative fallback durations (minutes) for the deadline check


def est_minutes(out, arm):
    if arm.startswith("SEL"):
        arm = "SEL"
    vals = []
    for f in glob.glob(os.path.join(out, "results", f"{arm}_s*.json")) + glob.glob(os.path.join(out, "results", f"{arm}.json")):
        try:
            m = json.load(open(f)).get("minutes")
            if m: vals.append(m)
        except Exception:
            pass
    return max(vals) if vals else EST_MIN.get(arm, 25)


def run(cfg, out, worker, deadline):
    torch = __import__("torch")
    D = {k: load_split(out, k) for k in ("ft_t", "ft_n", "dev_t", "eval_t", "test_t", "eval_n", "svamp", "eval_nt")}
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    PROGRESS_FILE[0] = os.path.join(out, "logs", f"progress_w{worker}")
    logf = open(os.path.join(out, "logs", f"run_w{worker}.log"), "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush(); ping()
    M = Model(cfg)
    log(f"[worker {worker}] device {M.dev} | LoRA tensors {len(M.lora)} | load {M.r.load_report}")
    CL = Claims(out, worker)
    jobs = job_list(cfg)
    fails_dir = os.path.join(out, "claims")
    def nfail(j):
        p = os.path.join(fails_dir, f"{j}.fail")
        try:
            return int(open(p).read().strip() or 0)
        except (FileNotFoundError, ValueError):
            return 0
    while True:
        ping()
        if time.time() > deadline:
            log(f"[worker {worker}] deadline reached - stopping"); return 0
        pending = [j for j in jobs if not CL.done(j) and nfail(j) < 2]
        if not pending:
            log(f"[worker {worker}] all jobs finished"); return 0
        ready = [j for j in pending if all(budget(out, p) for p in deps(j))]
        took = None
        for j in ready:
            arm = j.split("_s")[0]
            if time.time() + 60 * 1.2 * est_minutes(out, arm) > deadline:
                continue                                   # would not finish before the deadline
            if CL.claim(j):
                if CL.done(j):
                    continue
                took = j; break
        if took is None:
            time.sleep(20); continue                       # others are running, or jobs wait for a budget
        log(f"[worker {worker}] >>> {took}")
        t0 = time.time()
        import threading, traceback
        stop = threading.Event(); hb = threading.Thread(target=CL.heartbeat, args=(took, stop), daemon=True); hb.start()
        try:
            run_job(M, took, D, cfg, out, log)
            log(f"[worker {worker}] <<< {took} done in {(time.time()-t0)/60:.1f} min")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            log(f"[worker {worker}] !!! {took} FAILED: {msg}\n{traceback.format_exc()[-2500:]}")
            n_now = nfail(took) + 1                         # read BEFORE opening for write (open "w" truncates)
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
                raise                                       # corrupted CUDA context: the notebook restarts the worker
            M.reset()
        finally:
            stop.set()


def selfcheck(cfg, out):
    """Run on the real device before any training: batched == per-question generation, base losses low,
    gradients finite through left-padded batches (SDPA masked rows), reset exact. Exit code 3 on failure."""
    torch = __import__("torch")
    M = Model(cfg)
    D = {k: load_split(out, k) for k in ("ft_t", "ft_n", "eval_n")}
    qs = [d["q"] for d in D["eval_n"][:16]]
    bl = M.latent_greedy(qs); pq = [M.r.greedy_probe(q)[0] for q in qs]
    m_lat = sum(C.same(a, b) for a, b in zip(bl, pq)) / len(qs)
    bw = M.written_greedy(qs[:8]); pw = [M.r.written(q, 1, 0, 0)[0][0] for q in qs[:8]]
    m_wri = sum(a == b for a, b in zip(bw, pw)) / 8
    ex = D["ft_n"][:16]
    with torch.no_grad():
        lw = float(M.written_loss([(d["q"], d["cot"], d["gold"]) for d in ex]))
        ll = float(M.latent_loss([(d["q"], d["gold"]) for d in ex]))
    for p in M.lora:
        p.requires_grad_(True)
    loss = M.written_loss([(d["q"], d["cot"], d["gold"]) for d in ex[:8]]) + M.latent_loss([(d["q"], d["gold"]) for d in ex[:8]])
    loss.backward()
    gl = [p.grad for p in M.lora if p.grad is not None]
    gfin = bool(gl) and all(torch.isfinite(g).all().item() for g in gl)
    for p in M.lora:
        p.grad = None; p.requires_grad_(False)
    # memory test: one full training step at the real batch size on the LONGEST examples, both losses together
    mem = None
    if M.dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        longest = sorted(D["ft_t"], key=lambda d: len(d["q"]) + len(d["cot"]))[-cfg["BATCH"]:]
        for p in M.lora:
            p.requires_grad_(True)
        L2 = M.written_loss([(d["q"], d["cot_bad"], d["sig"]) for d in longest]) + M.latent_loss([(d["q"], d["sig"]) for d in longest])
        L2.backward()
        for p in M.lora:
            p.grad = None; p.requires_grad_(False)
        M.written_greedy([d["q"] for d in longest] * (cfg["EVAL_BATCH"] // len(longest) + 1))
        mem = torch.cuda.max_memory_allocated() / 2**30
    rep = dict(batched_latent_match=m_lat, batched_written_match=m_wri, base_written_loss=lw, base_latent_loss=ll,
               grads_finite=gfin, peak_mem_gb=mem, device=M.dev)
    print("SELFCHECK", json.dumps(rep), flush=True)
    json.dump(rep, open(os.path.join(out, "selfcheck.json"), "w"))
    ok = m_lat >= 0.9 and m_wri >= 0.85 and lw < 0.6 and ll < 0.8 and gfin
    if not ok:
        print("STOP: self-check failed", flush=True)
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "selfcheck"])
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/kaggle/working/xmode"))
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
