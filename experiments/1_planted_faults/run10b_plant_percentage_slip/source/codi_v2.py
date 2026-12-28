# codi_v2.py — pilot v2 worker for "hybrid latent + written voting" (CODI, GSM8K + SVAMP)
#
# Subcommands
#   python codi_v2.py calibrate            -> writes OUT/calib.json (noise scales, label-free)
#   python codi_v2.py work --shard k --nshard K   -> generates samples, appends to OUT/records/*.jsonl
#
# Design rules (do not change after the run starts; the analysis is pre-registered):
#   * The noise never sees the gold answer. Aimed noise is built from the gradient of the model's OWN
#     greedy answer; gauss noise is random; calibration targets a flip rate (answer changes vs greedy),
#     which needs no labels. Gold is only stored in the record for the analysis step.
#   * Every random draw is seeded from (seed, dataset, question idx, stream), so a crash/resume or a
#     different GPU split gives the same samples.
#   * All model code paths are the v1 pilot's (same CODI class, same latent loop, same written-mode
#     generate call, same equation checker), so v1 greedy answers must be reproduced exactly
#     (checked by the regression gate on GSM8K for CODI-GPT2).
import os, sys, json, math, re, time, hashlib, argparse, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------- configuration
MODELS = {
    "gpt2": dict(base="gpt2", base_rev="607a30d783dfa663caf39e06633721c8d4cfcd7e",
                 ckpt=("zen-E/CODI-gpt2", "pytorch_model.bin"), ckpt_rev="fd641b3d3edc59e4f534b55588e906588c9e36bb", prj_dim=768,
                 targets=["c_attn", "c_proj", "c_fc"], greedy_range=(0.38, 0.46)),
    # Official CODI LLaMA-3.2-1B from the CODI authors. Base weights come from an ungated mirror of
    # meta-llama/Llama-3.2-1B-Instruct (identical weights/tokenizer; the CODI checkpoint overwrites them).
    "llama1b": dict(base="unsloth/Llama-3.2-1B-Instruct", base_rev="5a8abab4a5d6f164389b1079fb721cfab8d7126c",
                    ckpt=("zen-E/CODI-llama3.2-1b-Instruct", "pytorch_model.bin"), ckpt_rev="b2c88ba224b06b12b52ef39b87f794b98a6eb1c8",
                    prj_dim=2048, targets=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
                    greedy_range=(0.45, 0.62)),
}
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
SVAMP_REV = "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"
# v1 pilot's calibrated aimed scale for CODI-GPT2 (flip rate 0.43 on its calibration set). Frozen.
S_AIMED_V1 = {"gpt2": 0.1991296032152571}

DEFAULT_CFG = dict(
    MODEL="gpt2",
    DATASETS=["gsm8k", "svamp"],
    SEEDS=[1, 2],                   # seed 0 = the v1 pilot; v2 uses fresh seeds
    N_LAT=32,                       # latent rollouts per noise family
    N_WRI=32,                       # written-mode samples at WRI_T (the main written pool)
    N_WRI_HI=16,                    # written-mode samples at WRI_T_HI (control: "is any second voter enough?")
    WRI_T=0.7, WRI_T_HI=1.0,        # v1 used 0.7
    FAMILIES=["aimed", "gauss", "temp", "aimed_t07", "dropout"],
    LAT_TEMP=1.0,                   # answer-token temperature for family "temp" (clean thoughts)
    AIMED_T=0.7,                    # answer-token temperature for family "aimed_t07"
    TARGET_FLIP=0.40,               # only used when no frozen aimed scale exists (llama1b)
    CAL_N=48, CAL_ROLL=16, CAL_SEED=12345,
    MAX_ANS_TOK=24, MAX_EXPL_TOK=128,
    N_Q=None,                       # None = all questions; small int for smoke tests
    DTYPE="fp32",
)
NOISE_FREE_KEYS = ("N_Q",)          # keys allowed to differ between resume sessions


def cfg_hash(cfg):
    c = {k: v for k, v in cfg.items() if k not in NOISE_FREE_KEYS}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def qseed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- data
def load_dataset(name, n_q=None):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    if name == "gsm8k":
        df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset", revision=GSM8K_REV))
        def gold(a): return float(a.split("####")[-1].strip().replace(",", ""))
        rows = [dict(idx=i, q=q.strip().replace("  ", " "), gold=gold(a)) for i, (q, a) in enumerate(zip(df["question"], df["answer"]))]
        assert len(rows) == 1319, len(rows)
    elif name == "svamp":
        # Same as CODI's test.py: ChilleD/SVAMP train + test concatenated (1000 problems), field question_concat
        parts = [pd.read_parquet(hf_hub_download("ChilleD/SVAMP", f"data/{s}-00000-of-00001.parquet", repo_type="dataset", revision=SVAMP_REV))
                 for s in ("train", "test")]
        df = pd.concat(parts, ignore_index=True)
        rows = [dict(idx=i, q=str(q).strip().replace("  ", " "), gold=float(str(a).replace(",", "")))
                for i, (q, a) in enumerate(zip(df["question_concat"], df["Answer"]))]
        assert len(rows) == 1000, len(rows)
    else:
        raise ValueError(name)
    return rows[:n_q] if n_q else rows


# ----------------------------------------------------------------------------- answer parsing / checking (identical to v1)
NUM_RE = re.compile(r"-?\d+\.?\d*")
UNUM_RE = re.compile(r"\d+\.?\d*")
EQ_RE = re.compile(r"<<([^<>=]+)=([^<>]+)>>")
SAFE = re.compile(r"^[0-9+\-*/(). ]+$")
CONSTS = [0.5, 1, 2, 3, 4, 5, 6, 7, 10, 12, 24, 30, 52, 60, 100, 365, 1000]


def extract_num(text):
    nums = NUM_RE.findall(text.replace(",", ""))
    return float(nums[-1]) if nums else float("inf")


def qnums(q):
    return [float(x) for x in UNUM_RE.findall(q.replace(",", ""))]


def same(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


def check_chain(text, Q):
    head = text.split("The answer is")[0]
    eqs = EQ_RE.findall(head)
    m = re.search(r"The answer is:?\s*(-?[\d,]*\.?\d+)", text)
    stated = float(m.group(1).replace(",", "")) if m else extract_num(text)
    known = list(Q) + CONSTS
    R, arith, prov = [], True, True
    for lhs, rhs in eqs:
        try:
            r = float(rhs.replace(",", "").strip())
        except ValueError:
            arith = False; continue
        if not SAFE.match(lhs) or "**" in lhs:          # "**" could make eval hang (e.g. 9**9**9)
            arith = False
        else:
            try:
                v = eval(lhs, {"__builtins__": {}}, {})
                if not (same(v, r, 1e-4) or same(round(v, 2), r, 1e-6)):
                    arith = False
            except Exception:
                arith = False
        for x in UNUM_RE.findall(lhs):
            if not any(same(float(x), k) for k in known):
                prov = False
        R.append(r); known.append(r)
    return dict(stated=stated, arith=arith, prov=prov, R=R, n_eq=len(eqs))


def derivable(a, R, Q):
    if not math.isfinite(a):
        return False
    if R and same(a, R[-1]):
        return True
    left = R if R else Q
    pool = list(Q) + list(R)
    for x in left:
        for y in pool:
            for v in (x + y, x - y, y - x, x * y, x / y if y else None, y / x if x else None):
                if v is not None and same(v, a, 1e-6):
                    return True
    return False


def jnum(x):
    """JSON-safe float (inf -> None)."""
    return float(x) if (x is not None and math.isfinite(x)) else None


# ----------------------------------------------------------------------------- model
class CODIMin:
    """Inference-only copy of the CODI authors' class (github.com/zhenyi4/codi, src/model.py, MIT):
    same base load, same +3 special tokens (pad, bot, eot), same LoRA wrap, same projection
    (Dropout -> Linear -> GELU -> Linear -> LayerNorm). Module names match the checkpoint keys
    ("codi.*", "prj.*"), so load_state_dict reports 0 missing / 0 unexpected, exactly as in v1."""

    def __new__(cls, spec):
        import torch, torch.nn as nn
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model

        class _CODI(nn.Module):
            def __init__(self):
                super().__init__()
                self.model_name = spec["base"]
                self.codi = AutoModelForCausalLM.from_pretrained(spec["base"], revision=spec["base_rev"], torch_dtype=torch.float16)
                ori = self.codi.config.vocab_size
                self.pad_token_id, self.bot_id, self.eot_id = ori, ori + 1, ori + 2
                self.codi.resize_token_embeddings(ori + 3)
                self.dim = self.codi.config.hidden_size
                # GPT-2: slow tokenizer exactly as the CODI code / v1. Llama-3 has no slow tokenizer
                # (use_fast=False returns a non-tokenizer in transformers 4.52), so it uses the fast one.
                self.tokenizer = AutoTokenizer.from_pretrained(spec["base"], revision=spec["base_rev"], use_fast=("gpt2" not in spec["base"]))
                if not hasattr(self.tokenizer, "encode"):
                    raise RuntimeError(f"tokenizer failed to load for {spec['base']}")
                lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=128, lora_alpha=32,
                                  lora_dropout=0.1, target_modules=spec["targets"], init_lora_weights=True)
                self.codi = get_peft_model(self.codi, lcfg)
                self.prj = nn.Sequential(nn.Dropout(0.0), nn.Linear(self.dim, spec["prj_dim"]), nn.GELU(),
                                         nn.Linear(spec["prj_dim"], self.dim))
                self.prj.add_module("ln", nn.LayerNorm(self.dim))
                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                    self.tokenizer.pad_token_id = self.pad_token_id

            def get_embd(self, model, model_name):
                return model.get_base_model().get_input_embeddings()

        return _CODI()


class Runner:
    def __init__(self, cfg, dev=None):
        import torch
        self.torch = torch
        self.cfg = cfg
        spec = MODELS[cfg["MODEL"]]
        self.spec = spec
        from huggingface_hub import hf_hub_download
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        model = CODIMin(spec)
        # fp32 like v1. CODI_TEST_DTYPE=bf16 exists only for low-memory local tests; the notebook never sets it.
        if os.environ.get("CODI_TEST_DTYPE") == "bf16":
            model.to(torch.bfloat16)
        else:
            model.float()
        ck = hf_hub_download(*spec["ckpt"], revision=spec["ckpt_rev"])
        sd = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
        res = model.load_state_dict(sd, strict=False)
        self.load_report = dict(n=len(sd), missing=list(res.missing_keys), unexpected=list(res.unexpected_keys))
        del sd
        # The CODI LLaMA-1B checkpoint also ships a small "dynamic_cls" head that is not part of the published
        # CODI inference path (fixed 6 thoughts); it is ignored. Anything else unexpected is an error.
        unexpected = [k for k in res.unexpected_keys if not k.startswith("dynamic_cls.")]
        self.load_report["ignored"] = [k for k in res.unexpected_keys if k.startswith("dynamic_cls.")]
        bad_missing = [k for k in res.missing_keys if not k.endswith("lm_head.weight")]   # tied to embeddings
        if unexpected or bad_missing:
            raise RuntimeError(f"checkpoint keys do not match: missing {res.missing_keys[:5]} unexpected {res.unexpected_keys[:5]}")
        model.codi.tie_weights()
        model.to(self.dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.tok = model.tokenizer
        self.EOS = self.tok.eos_token_id
        self.BOT, self.EOT = model.bot_id, model.eot_id
        self.VOCAB = model.codi.config.vocab_size
        self.REAL_V = self.VOCAB - 3
        self.EMB = model.get_embd(model.codi, model.model_name)
        self.D = model.dim
        assert self.BOT == self.REAL_V + 1 and self.EOT == self.REAL_V + 2, (self.BOT, self.EOT, self.REAL_V)

    # -- helpers
    def q_ids(self, q):
        return self.tok.encode(q) + [self.BOT]

    def _expand(self, pkv, n):
        """Repeat a batch-1 KV cache n times (same numbers as running the prompt n times)."""
        torch = self.torch
        if n == 1:
            return pkv
        if isinstance(pkv, tuple):
            return tuple(tuple(t.expand(n, *t.shape[1:]).contiguous() for t in layer) for layer in pkv)
        if hasattr(pkv, "key_cache"):
            pkv.key_cache = [t.expand(n, *t.shape[1:]).contiguous() for t in pkv.key_cache]
            pkv.value_cache = [t.expand(n, *t.shape[1:]).contiguous() for t in pkv.value_cache]
            return pkv
        if hasattr(pkv, "batch_repeat_interleave"):
            pkv.batch_repeat_interleave(n)
            return pkv
        raise RuntimeError(f"unknown cache type {type(pkv)}")

    def latent_run(self, q, deltas, temps=None, gen=None):
        """deltas [n,6,D] added to the 6 thought inputs; temps [n] answer-token temperature (0 = greedy).
        Returns answers (floats) and n_ans_tokens per row."""
        torch, F = self.torch, self.torch.nn.functional
        M = self.model
        n = deltas.shape[0]
        with torch.no_grad():
            ids = torch.tensor([self.q_ids(q)], device=self.dev)
            out = M.codi(input_ids=ids, use_cache=True, output_hidden_states=True)
            pkv = self._expand(out.past_key_values, n)
            z = M.prj(out.hidden_states[-1][:, -1:, :]).expand(n, -1, -1)
            for k in range(6):
                zin = (z + deltas[:, k:k + 1, :]).to(z.dtype)
                out = M.codi(inputs_embeds=zin, use_cache=True, output_hidden_states=True, past_key_values=pkv)
                pkv = out.past_key_values
                z = M.prj(out.hidden_states[-1][:, -1:, :])
            e = self.EMB(torch.full((n, 1), self.EOT, device=self.dev))
            toks = [[] for _ in range(n)]
            done = torch.zeros(n, dtype=torch.bool, device=self.dev)
            if temps is None:
                temps = torch.zeros(n, device=self.dev)
            samp = temps > 0
            for _ in range(self.cfg["MAX_ANS_TOK"]):
                out = M.codi(inputs_embeds=e, use_cache=True, past_key_values=pkv)
                pkv = out.past_key_values
                lg = out.logits[:, -1, :self.REAL_V].float()
                nxt = lg.argmax(-1)
                if bool(samp.any()):
                    ix = samp.nonzero().squeeze(1)              # sample only the rows that need it
                    pr = F.softmax(lg[ix] / temps[ix, None], -1)
                    nxt = nxt.clone()
                    nxt[ix] = torch.multinomial(pr, 1, generator=gen).squeeze(1)
                nl = nxt.tolist()
                dl = done.tolist()
                for b in range(n):
                    if not dl[b]:
                        toks[b].append(nl[b])
                done = done | (nxt == self.EOS)
                if bool(done.all()):
                    break
                e = self.EMB(nxt).unsqueeze(1)
        ans = [extract_num(self.tok.decode(t, skip_special_tokens=True)) for t in toks]
        return ans, [len(t) for t in toks], toks

    def answer_grad(self, q, tail):
        """Gradient of log p(tail | question, thoughts) wrt noise on each of the 6 thought inputs (v1)."""
        torch, F = self.torch, self.torch.nn.functional
        M = self.model
        ids = torch.tensor([self.q_ids(q)], device=self.dev)
        with torch.no_grad():
            out = M.codi(input_ids=ids, use_cache=True, output_hidden_states=True)
        pkv = out.past_key_values
        z = M.prj(out.hidden_states[-1][:, -1:, :]).detach()
        delta = torch.zeros(1, 6, self.D, device=self.dev, dtype=z.dtype, requires_grad=True)
        with torch.enable_grad():
            norms = []
            for k in range(6):
                zin = z + delta[:, k:k + 1, :]
                norms.append(z.norm().item())
                out = M.codi(inputs_embeds=zin, use_cache=True, output_hidden_states=True, past_key_values=pkv)
                pkv = out.past_key_values
                z = M.prj(out.hidden_states[-1][:, -1:, :])
            inp = torch.tensor([[self.EOT] + tail[:-1]], device=self.dev)
            out = M.codi(inputs_embeds=self.EMB(inp), past_key_values=pkv)
            lsm = F.log_softmax(out.logits[0, :, :self.REAL_V].float(), -1)
            lp = lsm[torch.arange(len(tail)), torch.tensor(tail, device=self.dev)].sum()
            lp.backward()
        return delta.grad[0].detach().float(), torch.tensor(norms, device=self.dev)

    def make_deltas(self, n, g, norms, s, mode, gen):
        torch = self.torch
        if mode == "aimed":
            ghat = g / (g.norm(dim=-1, keepdim=True) + 1e-8)
            eps = torch.randn(n, 6, 1, device=self.dev, generator=gen)
            return s * norms.view(1, 6, 1) * eps * ghat.unsqueeze(0)
        if mode == "gauss":
            xi = torch.randn(n, 6, self.D, device=self.dev, generator=gen) / math.sqrt(self.D)
            return s * norms.view(1, 6, 1) * xi
        if mode == "zero":
            return torch.zeros(n, 6, self.D, device=self.dev)
        raise ValueError(mode)

    def greedy_probe(self, q):
        """Greedy latent answer + gradient direction (label-free: uses the model's own answer)."""
        a, nt, toks = self.latent_run(q, self.make_deltas(1, None, None, 0, "zero", None))
        tail = toks[0] if toks[0] and toks[0][-1] == self.EOS else toks[0] + [self.EOS]
        g, nrm = self.answer_grad(q, tail)
        return a[0], nt[0], g, nrm

    def latent_dropout(self, q, n, seed):
        torch = self.torch
        self.model.train()                       # turns on dropout only (no gradients are taken)
        try:
            torch.manual_seed(seed)
            if self.dev.startswith("cuda"):
                torch.cuda.manual_seed_all(seed)
            ans, nts, _ = self.latent_run(q, self.make_deltas(n, None, None, 0, "zero", None))
        finally:
            self.model.eval()
        return ans, nts

    def written(self, q, n, temp, seed):
        """CODI teacher mode (same weights, no latent tokens). temp 0 -> greedy. Returns texts, n_gen_tokens."""
        torch = self.torch
        from transformers import LogitsProcessorList, LogitsProcessor
        REAL_V = self.REAL_V

        class BlockSpecials(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, REAL_V:] = -float("inf")
                return scores

        ids = torch.tensor([self.tok.encode(q)], device=self.dev)
        common = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.cfg["MAX_EXPL_TOK"],
                      pad_token_id=self.EOS, eos_token_id=self.EOS, logits_processor=LogitsProcessorList([BlockSpecials()]))
        with torch.no_grad():
            if temp == 0:
                g = self.model.codi.generate(do_sample=False, **common)
            else:
                torch.manual_seed(seed)
                if self.dev.startswith("cuda"):
                    torch.cuda.manual_seed_all(seed)
                g = self.model.codi.generate(do_sample=True, temperature=temp, top_k=0, top_p=1.0,
                                             num_return_sequences=n, **common)
        L = ids.shape[1]
        texts, ntok = [], []
        for row in g:
            gen_ids = row[L:].tolist()
            k = len(gen_ids)
            if self.EOS in gen_ids:
                k = gen_ids.index(self.EOS) + 1
            ntok.append(k)
            texts.append(self.tok.decode(row[L:].tolist(), skip_special_tokens=True))
        return texts, ntok


def chain_record(text, ntok, Q):
    c = check_chain(text, Q)
    d = derivable(c["stated"], c["R"], Q)
    return dict(s=jnum(c["stated"]), ar=c["arith"], de=d, pr=c["prov"], ne=c["n_eq"], nt=ntok,
                R=[jnum(r) for r in c["R"]][:12], tx=text[:400])


# ----------------------------------------------------------------------------- calibration (label-free)
def calibrate(cfg, out_dir):
    torch = __import__("torch")
    run = Runner(cfg)
    print("load:", {k: (v if k == "n" else v[:3]) for k, v in run.load_report.items()}, flush=True)
    rows = [t for t in load_dataset("gsm8k") if t["idx"] % 2 == 0][:cfg["CAL_N"]]
    gen = torch.Generator(device=run.dev).manual_seed(cfg["CAL_SEED"])
    cache = []
    for t in rows:
        a0, _, g, nrm = run.greedy_probe(t["q"])
        cache.append((t, a0, g, nrm))

    def flip(s, mode):
        gen.manual_seed(cfg["CAL_SEED"])
        fl, bad = [], []
        for t, a0, g, nrm in cache:
            ans, _, _ = run.latent_run(t["q"], run.make_deltas(cfg["CAL_ROLL"], g, nrm, s, mode, gen))
            # flip = a NUMERIC answer different from greedy. Non-numeric outputs are counted separately and are NOT
            # flips, so random noise cannot reach the target flip rate by producing garbage (those votes get dropped).
            fl += [math.isfinite(a) and not same(a, a0) for a in ans]
            bad += [not math.isfinite(a) for a in ans]
        return float(np.mean(fl)), float(np.mean(bad))

    def bisect(mode, target, lo=0.01, hi=50.0, it=12):
        hist = []
        for _ in range(it):
            mid = math.sqrt(lo * hi)
            fr, bd = flip(mid, mode)
            hist.append((mid, fr, bd))
            print(f"  {mode} scale {mid:.4f} -> flip {fr:.3f} (non-numeric {bd:.3f})", flush=True)
            if fr < target:
                lo = mid
            else:
                hi = mid
        s = math.sqrt(lo * hi)
        return s, hist

    if cfg["MODEL"] in S_AIMED_V1:
        s_aimed = S_AIMED_V1[cfg["MODEL"]]
        aimed_hist = []
        print(f"aimed scale frozen from v1: {s_aimed:.4f}", flush=True)
    else:
        s_aimed, aimed_hist = bisect("aimed", cfg["TARGET_FLIP"])
    fa, ba = flip(s_aimed, "aimed")
    print(f"aimed: scale {s_aimed:.4f} -> flip {fa:.3f}", flush=True)
    s_gauss, gauss_hist = bisect("gauss", fa)          # random noise matched to aimed's flip rate
    fg, bg = flip(s_gauss, "gauss")
    print(f"gauss: scale {s_gauss:.4f} -> flip {fg:.3f} (target = aimed's {fa:.3f})", flush=True)
    res = dict(model=cfg["MODEL"], s_aimed=s_aimed, flip_aimed=fa, nonnum_aimed=ba, s_gauss=s_gauss, flip_gauss=fg,
               nonnum_gauss=bg, aimed_hist=aimed_hist, gauss_hist=gauss_hist, cal_n=len(cache), cfg_hash=cfg_hash(cfg),
               gauss_matched=bool(abs(fg - fa) <= 0.05 and abs(bg - ba) <= 0.02))
    if not res["gauss_matched"]:
        print("WARNING: gauss flip rate could not be matched within 0.05 of aimed - its comparison is still reported, "
              "but read it as 'random noise at the closest achievable flip rate'", flush=True)
    json.dump(res, open(os.path.join(out_dir, "calib.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- one question
def process_question(run, cfg, cal, ds, seed, t):
    torch = run.torch
    q = t["q"]
    Q = qnums(q)
    tm = {}
    t0 = time.time()
    a0, nt0, g, nrm = run.greedy_probe(q)
    tm["probe"] = time.time() - t0
    rec = dict(ds=ds, seed=seed, idx=t["idx"], gold=t["gold"], lg=jnum(a0), lg_nt=nt0 + 7)
    # ---- latent families (stacked in one batch)
    N = cfg["N_LAT"]
    t0 = time.time()
    fams = [f for f in cfg["FAMILIES"] if f != "dropout"]
    deltas, temps = [], []
    for f in fams:
        gen = torch.Generator(device=run.dev).manual_seed(qseed(seed, ds, t["idx"], "noise", f))
        if f in ("aimed", "aimed_t07"):
            deltas.append(run.make_deltas(N, g, nrm, cal["s_aimed"], "aimed", gen))
        elif f == "gauss":
            deltas.append(run.make_deltas(N, g, nrm, cal["s_gauss"], "gauss", gen))
        elif f == "temp":
            deltas.append(run.make_deltas(N, g, nrm, 0, "zero", gen))
        else:
            raise ValueError(f)
        tt = {"temp": cfg["LAT_TEMP"], "aimed_t07": cfg["AIMED_T"]}.get(f, 0.0)
        temps.append(torch.full((N,), float(tt), device=run.dev))
    gen = torch.Generator(device=run.dev).manual_seed(qseed(seed, ds, t["idx"], "anstok"))
    ans, nts, _ = run.latent_run(q, torch.cat(deltas, 0), torch.cat(temps, 0), gen)
    rec["lat"] = {f: dict(a=[jnum(x) for x in ans[i * N:(i + 1) * N]], nt=[n + 7 for n in nts[i * N:(i + 1) * N]])
                  for i, f in enumerate(fams)}
    if "dropout" in cfg["FAMILIES"]:
        # MC-dropout latent sampler (You et al., ACL'26 baseline): clean thoughts, the model's own trained dropout
        # rates switched on, greedy answer decoding. Not flip-matched -> exploratory comparison only.
        ans, nts = run.latent_dropout(q, N, qseed(seed, ds, t["idx"], "dropout"))
        rec["lat"]["dropout"] = dict(a=[jnum(x) for x in ans], nt=[n + 7 for n in nts])
    tm["latent"] = time.time() - t0
    # ---- written mode
    t0 = time.time()
    txt, nt = run.written(q, 1, 0, 0)
    rec["wg"] = chain_record(txt[0], nt[0], Q)
    txt, nt = run.written(q, cfg["N_WRI"], cfg["WRI_T"], qseed(seed, ds, t["idx"], "wri"))
    rec["w"] = [chain_record(x, n, Q) for x, n in zip(txt, nt)]
    if cfg["N_WRI_HI"]:
        txt, nt = run.written(q, cfg["N_WRI_HI"], cfg["WRI_T_HI"], qseed(seed, ds, t["idx"], "wri_hi"))
        rec["whi"] = [chain_record(x, n, Q) for x, n in zip(txt, nt)]
    tm["written"] = time.time() - t0
    rec["tm"] = {k: round(v, 3) for k, v in tm.items()}
    return rec


def read_done(path, repair=True):
    """Return set of finished idx; drop a torn last line if the process was killed mid-write."""
    done, good = set(), []
    if not os.path.exists(path):
        return done
    with open(path) as f:
        lines = f.readlines()
    for l in lines:
        if not l.strip():
            continue
        try:
            r = json.loads(l)
            done.add(r["idx"]); good.append(l if l.endswith("\n") else l + "\n")
        except Exception:
            print(f"dropping a torn line in {os.path.basename(path)}", flush=True)
    if repair and len(good) != len([l for l in lines if l.strip()]):
        with open(path, "w") as f:
            f.writelines(good)
    return done


def work(cfg, out_dir, shard, nshard, deadline):
    torch = __import__("torch")
    cal = json.load(open(os.path.join(out_dir, "calib.json")))
    assert cal["cfg_hash"] == cfg_hash(cfg), "calib.json was made with a different config - delete it or restore the config"
    run = Runner(cfg)
    rec_dir = os.path.join(out_dir, "records"); os.makedirs(rec_dir, exist_ok=True)
    v1ref = None
    if cfg["MODEL"] == "gpt2" and os.path.exists(os.path.join(out_dir, "v1_greedy_ref.json")):
        v1ref = json.load(open(os.path.join(out_dir, "v1_greedy_ref.json")))
    data = {ds: load_dataset(ds, cfg["N_Q"]) for ds in cfg["DATASETS"]}
    # job order: all datasets for seed 1 first (the primary analysis needs these), then seed 2, ...
    jobs = [(ds, s) for s in cfg["SEEDS"] for ds in cfg["DATASETS"]]
    print(f"[shard {shard}/{nshard}] device {run.dev} | jobs {jobs} | load {run.load_report}", flush=True)
    gate_n, gate_lat, gate_wri = 0, 0, 0
    sane_n, sane_l, sane_w = 0, 0, 0
    for ds, seed in jobs:
        path = os.path.join(rec_dir, f"{cfg['MODEL']}_{ds}_s{seed}_sh{shard}of{nshard}.jsonl")
        done = read_done(path)
        # also count questions finished by an earlier session that used a different number of GPUs
        import glob as _glob
        for other in _glob.glob(os.path.join(rec_dir, f"{cfg['MODEL']}_{ds}_s{seed}_sh*of*.jsonl")):
            if other != path:
                done |= read_done(other, repair=False)
        todo = [t for t in data[ds] if t["idx"] % nshard == shard and t["idx"] not in done]
        # fixed random order (same for every seed), so a deadline cut drops a random subset of questions,
        # not e.g. SVAMP's whole test split (SVAMP = train 700 + test 300 concatenated)
        todo.sort(key=lambda t: qseed(ds, t["idx"], "order"))
        print(f"[shard {shard}] {ds} seed {seed}: {len(done)} done, {len(todo)} to do", flush=True)
        t_job = time.time(); n_new = 0
        with open(path, "a") as fout:
            for t in todo:
                if time.time() > deadline:
                    print(f"[shard {shard}] deadline reached - stopping cleanly", flush=True)
                    return 0
                rec = None
                for attempt in (1, 2):
                    try:
                        rec = process_question(run, cfg, cal, ds, seed, t)
                        break
                    except Exception as e:
                        import traceback
                        msg = f"{type(e).__name__}: {e}"
                        print(f"[shard {shard}] ERROR on {ds} s{seed} idx {t['idx']} (attempt {attempt}): {msg}", flush=True)
                        traceback.print_exc()
                        if "CUDA error" in msg or "device-side" in msg:
                            raise                    # corrupted CUDA context: exit, the launcher restarts this worker
                        if run.dev.startswith("cuda"):
                            torch.cuda.empty_cache()
                if rec is None:
                    # pre-registered: a question that fails twice is recorded as an error and excluded from ALL arms
                    rec = dict(ds=ds, seed=seed, idx=t["idx"], gold=t["gold"], err=msg[:300])
                    fout.write(json.dumps(rec) + "\n"); fout.flush()
                    continue
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                n_new += 1
                # ---- sanity gate (any model): greedy accuracy must not be catastrophically low
                if ds == "gsm8k":
                    sane_n += 1
                    sane_l += int(rec["lg"] is not None and same(rec["lg"], t["gold"]))
                    sane_w += int(rec["wg"]["s"] is not None and same(rec["wg"]["s"], t["gold"]))
                    if sane_n == 60:
                        print(f"[shard {shard}] SANITY GATE after 60 GSM8K questions: latent greedy acc {sane_l/60:.2f}, "
                              f"written greedy acc {sane_w/60:.2f} (need >= 0.20 each; expected ~{run.spec['greedy_range']})", flush=True)
                        if sane_l / 60 < 0.20 or sane_w / 60 < 0.20:
                            json.dump(dict(lat=sane_l / 60, wri=sane_w / 60),
                                      open(os.path.join(out_dir, f"GATE_FAIL_sanity_sh{shard}.json"), "w"))
                            print("STOP: the model is not set up correctly (accuracy near zero).", flush=True)
                            return 3
                # ---- regression gate: v1 greedy answers must be reproduced (CODI-GPT2, GSM8K)
                if v1ref is not None and ds == "gsm8k":
                    r1 = v1ref[str(t["idx"])]
                    gate_n += 1
                    gate_lat += int(rec["lg"] is not None and same(rec["lg"], r1[0]))
                    gate_wri += int(rec["wg"]["s"] is not None and same(rec["wg"]["s"], r1[1])
                                    and rec["wg"]["ar"] == r1[2] and rec["wg"]["de"] == r1[3])   # validity flags too
                    if gate_n in (20, 60):
                        fl, fw = gate_lat / gate_n, gate_wri / gate_n
                        print(f"[shard {shard}] REGRESSION GATE after {gate_n}: latent greedy match {fl:.3f}, "
                              f"written greedy match {fw:.3f} (need >= 0.95)", flush=True)
                        if fl < 0.95 or fw < 0.95:
                            json.dump(dict(gate_n=gate_n, lat=fl, wri=fw),
                                      open(os.path.join(out_dir, f"GATE_FAIL_sh{shard}.json"), "w"))
                            print("STOP: v1 greedy answers are not reproduced - the setup differs from v1.", flush=True)
                            return 3
                if n_new % 20 == 0:
                    el = time.time() - t_job
                    print(f"[shard {shard}] {ds} s{seed}: {n_new}/{len(todo)} | {el/n_new:.2f} s/q | "
                          f"ETA job {el/n_new*(len(todo)-n_new)/60:.1f} min | last tm {rec['tm']}", flush=True)
    print(f"[shard {shard}] all jobs finished", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "work"])
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/kaggle/working/v2"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=float("inf"), help="unix time to stop starting new questions")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.out, "config.json")))
    if cfg["DTYPE"] != "fp32":
        raise ValueError("only fp32 is supported (v1 used fp32; T4 has no fast bf16)")
    random.seed(0); np.random.seed(0)
    if a.cmd == "calibrate":
        calibrate(cfg, a.out); return 0
    return work(cfg, a.out, a.shard, a.nshard, a.deadline)


if __name__ == "__main__":
    sys.exit(main())
