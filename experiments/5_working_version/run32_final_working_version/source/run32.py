# run32.py — the combined version. Our labels and our kind of target (sheet rule, own working, answer) with run 30's protection against side effects, on run 30's notes.
#   GENT, GENOa, GENOb, GENF, GENN   run 30's own-answer jobs, its code
#   LAB            our labels: the untouched model reads every dose question in two different ways; from the whole note and from the order line it copied out; the second must agree with the first or with its filed thinking answer. A program writes the working. Right answers are never used
#   C_s*, B_s*     the two trainings: same questions, same labels, same steps; C answers with rule + working + answer, B with the bare answer as in run 30. The adapter is saved half way and at the end
#   UX, TRN__U     the untouched model on every question of this run that has no filed answers
#   SW__<v>__C_s*  one variant v = (half | full training) x (K4 | K8 | FULL strength) on the picking questions;  PICK = the choice between them, by rule. No test question is used
#   <READ>__PICK__<arm>, <READ>__full-K4__<arm>    the tests at the picked variant; at run 30's own setting
#   python run32.py prepare --out OUT --gsm .. --dolly .. --mmlu .. --ifeval .. ;  verify --out OUT ;  run --out OUT --worker K
import argparse, collections, glob, hashlib, json, os, random, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run30 as R30
R29, R28, R27, R26, RB, CK, Q, RD, N, X30 = R30.R29, R30.R28, R30.R27, R30.R26, R30.RB, R30.CK, R30.Q, R30.RD, R30.N, R30.X30
jload = R27.jload

FROZEN32 = R30.FROZEN30 + ("data32.json", "run32.py", "analysis_x32.py")
SNAPS, CUTS = ("half", "full"), ("K4", "K8", "FULL")
VARIANTS = [f"{h}-{k}" for h in SNAPS for k in CUTS]
OWN30 = ("full-K4",)                                              # run 30's own setting
SHORT, LONG = ("NOTEF", "D360", "GC", "GSMW", "FACTF", "NEARF", "DRUGF", "FRESHF", "NEWF"), ("GSMT", "TRN", "NOTET", "IFE")
CFG = dict(R30.CFG, RUN="32", DOSE_STEPS_32=2800, REPLAY=dict(R30.CFG["REPLAY"]), CKPT_ABOVE=1100, BS_THINK=32, OURS_FAST=128, N_LABELS_MIN=700, N_TRN=48, N_DD_GSM=60, FREEZE_30=None, FREEZE_32=None)
HOURS = dict(R30.HOURS, LAB=0.5, C=1.9, B=1.9, UX=0.7, SW=0.12, PICK=0.02, D360=0.2, GC=0.1, TRN=0.6, GSMT=1.0, NOTET=0.3, IFE=0.5, MMLUT=0.55)
GEN = R30.GEN


def freeze_hash(d=HERE):
    h = hashlib.sha256()
    for n in FROZEN32:
        h.update(n.encode() + b"\n" + RB.canon(os.path.join(d, n)).encode() + b"\n")
    return h.hexdigest()


def kind_of(job):
    return R27.kind_of(job)


def job_list(I, cfg):
    C, B = ([f"{k}_s{s}" for s in cfg["SEEDS"]] for k in "CB"); at = lambda T, v, A: [f"{r}__{v}__{a}" for r in T for a in A]; sw = [f"SW__{v}__{a}" for a in C for v in VARIANTS]
    return GEN + ["LAB"] + C[:2] + ["UX", "TRN__U"] + C[2:] + sw + ["PICK"] + at(SHORT, "PICK", C) + at(("GSMT", "TRN"), "PICK", C) + B[:2] + at(("NOTET", "IFE"), "PICK", C) \
        + at(("NOTEF", "D360", "GC", "FACTF", "GSMW"), "PICK", B[:2]) + at(("NOTEF", "GC"), OWN30[0], C + B[:2]) + at(("TRN",), "PICK", B[:2]) + B[2:] + at(("NOTEF", "D360", "GC", "FACTF", "GSMW"), "PICK", B[2:]) \
        + at(("NOTEF", "GC"), OWN30[0], B[2:]) + at(("MMLUT",), "PICK", C) + at(("TRN",), "PICK", B[2:]) + at(("GSMT",), "PICK", B)


def deps(job, I, cfg):
    k = kind_of(job)
    if k in ("C", "B"):
        return GEN + ["LAB"]
    if job == "PICK":
        return [f"C_s{s}" for s in cfg["SEEDS"]] + [f"SW__{v}__C_s{s}" for s in cfg["SEEDS"] for v in VARIANTS]
    p = job.split("__")
    return ([p[2]] + (["PICK"] if p[1] == "PICK" else [])) if len(p) == 3 else []


# ---------------------------------------------------------------------------------------------------------------- items
def prepare(a, cfg, log):
    R30.prepare(a, cfg, log); I = R30.load_items(a.out); g = I["gen_q"]; norm = R27.norm; X = jload(os.path.join(HERE, "data32.json"))
    used = {norm(d["q"]) for k in ("gsm", "dev", "confirm", "mmlu", "ife", "facts") for d in I[k]} | {norm(d["q"]) for d in g["f_gsm"]} | {norm(x["q"]) for x in I["D"]["trace_gsm"]}
    G = [d for d in RB.gsm_rows(a.gsm) if norm(d["q"]) not in used]; G = [dict(id=f"DG29_{d['row']:05d}", q=d["q"], gold=d["gold"], golds=[d["gold"]]) for d in random.Random(29).sample(G, cfg["N_DD_GSM"])]      # run 29's picking questions, its code
    ste = {}
    for d in X["dose"]:
        if d["set"] == "new":
            ste.setdefault(d["fact"], []).append(d)
    r = random.Random(3202); S = [d for v in ste.values() for d in r.sample(v, len(v))[:-(-cfg["N_TRN"] // len(ste))]][:cfg["N_TRN"]]; M = sorted(random.Random(3203).sample(sorted(x["id"] for x in I["D"]["confirm"]), cfg["N_TRN"]))
    W = dict(dose=X["dose"], gc=X["gc"], pick_gsm=G, pick_unit=R29.picking_facts(), trn=[d for d in I["D"]["confirm"] if d["id"] in M] + S)
    W = {k: v[:3] + v[-3:] if cfg["SMOKE"] else v for k, v in W.items()}; RB.write_json(os.path.join(a.out, "items32.json"), W); log(f"PREPARE 32: { {k: len(v) for k, v in W.items()} }")


def load_items(out):
    I = R30.load_items(out); I.update(jload(os.path.join(out, "items32.json"))); X = jload(os.path.join(HERE, "data32.json")); I["own_steroid"], I["filed32"], I["filed_thinking"] = X["own"], X["filed"], X["thinking"]; I["note_golds"] = X["note_golds"]
    P = {d["id"]: d for s in sorted(I["D"]["pools"]) for d, _ in I["D"]["pools"][s]}; I["to_label"] = I["D"]["train"] + X["more"] + [dict(id=k, q=d["q"], fact=d["fact"]) for k, d in sorted(P.items())]
    return I


# ---------------------------------------------------------------------------------------------------------------- our labels
READ2 = """Read the note. Answer the three questions about the named item only, each with one number.

Note: Barn log 4/12, goat Daisy, 6 y/o, 48 kg. Fresh hay 250 g cubes, 2 cubes q12h. Also salt 5 g daily and oats 300 g twice a day. Bag of 60 cubes, opened 4/2.
Item: fresh hay
On how many occasions in 24 hours is it given? 2
How many pieces are given on one occasion? 2
How much is in one piece? 250

Note: Cafe sheet. Syrup 30 mL pumps - half a pump at 8 am, noon, 4 pm and 8 pm. Milk 200 mL BID. Order #90, table 7.
Item: syrup
On how many occasions in 24 hours is it given? 4
How many pieces are given on one occasion? 0.5
How much is in one piece? 30

"""
READ3 = """Read the note and find the order for the named item. Copy the part of the order that says how it is taken, then write three numbers: how much is in one piece, how many pieces each time, how many times in 24 hours.

Note: Clinic f/u 3/9, 58 yo F, wt 71 kg. Naproxen 250 mg tab, 2 tabs q12h with food. Also metformin 500 mg BID, Disp #120. BP 131/80. Total daily mg?
Item: naproxen
Order: naproxen 250 mg tab, 2 tabs q12h
One piece: 250. Each time: 2. Times in 24 hours: q12h = 2.

Note: Mr. Bell 44M, knee pain 6/10. sertraline 50 mg daily; ibuprofen 400 mg tabs - one tab at 6am, 12pm, 6pm and midnight. Refill 5/2, #90.
Item: ibuprofen
Order: ibuprofen 400 mg tabs - one tab at 6am, 12pm, 6pm and midnight
One piece: 400. Each time: 1. Times in 24 hours: 6am, 12pm, 6pm, midnight = 4.

Note: Pt 80F takes half a tablet of Lasix (furosemide 40 mg) every morning, gabapentin 300 mg TID, HR 77.
Item: furosemide
Order: half a tablet of Lasix (furosemide 40 mg) every morning
One piece: 40. Each time: 0.5. Times in 24 hours: every morning = 1.

Note: SBAR rm 12. cetirizine 10 mg nightly. Tylenol PM (acetaminophen 500 mg/diphenhydramine 25 mg), sig 1 tablet q4h. ALT 30, wt 90 kg, Dispensed #180.
Item: acetaminophen
Order: acetaminophen 500 mg/diphenhydramine 25 mg, sig 1 tablet q4h
One piece: 500. Each time: 1. Times in 24 hours: q4h = 6.

Note: Home visit 10/3, 61M. Metoclopramide oral solution 5 mg/mL, 3 mL three times a day before meals. vitamin D 1000 IU daily. Pain 2/10.
Item: metoclopramide
Order: metoclopramide oral solution 5 mg/mL, 3 mL three times a day
One piece: 5. Each time: 3. Times in 24 hours: three times a day = 3.

Note: 35 yo, 66 kg. Order: labetalol 150 mg PO q8h. eGFR 80.
Item: labetalol
Order: labetalol 150 mg PO q8h
One piece: 150. Each time: 1. Times in 24 hours: q8h = 3.

"""
ASK = "An order is given. Write how much is in one piece (mg in one tablet or in one mL), how many pieces are taken each time, and how many times in 24 hours. Use the item that is named."
EXAMPLES = [("naproxen","naproxen 250 mg tab, 2 tabs q12h","One piece 250; each time 2; q12h is 2 times"),
            ("ibuprofen","ibuprofen 400 mg tabs - one tab at 6am, 12pm, 6pm and midnight","One piece 400; each time 1; 6am, 12pm, 6pm, midnight is 4 times"),
            ("furosemide","half a tablet of Lasix (furosemide 40 mg) every morning","One piece 40; each time 0.5; every morning is 1 times"),
            ("acetaminophen","Tylenol PM (acetaminophen 500 mg/diphenhydramine 25 mg), sig 1 tablet q4h","One piece 500; each time 1; q4h is 6 times"),
            ("metoclopramide","metoclopramide oral solution 5 mg/mL, 3 mL TID","One piece 5; each time 3; TID is 3 times"),
            ("labetalol","labetalol 150 mg PO every 8 hours","One piece 150; each time 1; every 8 hours is 3 times"),
            ("lisinopril","lisinopril/HCTZ 20/12.5: 1.5 tabs once daily","One piece 20; each time 1.5; once daily is 1 times"),
            ("cephalexin","Keflex (cephalexin 250 mg) two caps QID","One piece 250; each time 2; QID is 4 times"),
            ("amoxicillin","amoxicillin 125 mg, 3 tabs q6h","One piece 125; each time 3; q6h is 4 times")]
START2, START3 = "On how many occasions in 24 hours is it given?", "Order:"
NUM = r"\d+(?:\.\d+)?"
FORM3 = re.compile(rf"One piece ({NUM})[^;]*; each time ({NUM})[^;]*; .* is ({NUM}) times")
near = lambda a, b, t=0.0015: abs(a - b) <= t * max(abs(b), 1e-9)
flat = lambda q: re.sub(r"\s*\n\s*", " ", q.strip())
drug = lambda d: d["fact"].split(":")[1]
_U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(); _T = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def numbers_in(q):
    """every number of the question, digits or words up to 999 ("one hundred and twenty")"""
    out = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", q)]; cur = None
    for w in re.findall(r"[a-z]+", q.lower()) + ["."]:
        if w in _U:
            cur = (cur or 0) + _U.index(w)
        elif w in _T:
            cur = (cur or 0) + _T[w]
        elif w == "hundred" and cur:
            cur *= 100
        elif not (w == "and" and cur and cur % 100 == 0) and cur is not None:
            out.append(float(cur)); cur = None
    return out


def factors():
    return {e["key"]: float(e["value"]) for e in RB.sheet()["entries"] if e["key"].startswith("mme:")}


def rule_line(d, F):
    return f"1 mg {drug(d)} = {Q.fmt(F[d['fact']])} MME"


def reading2(text):
    """[amount in one piece, pieces each time, times a day] or None"""
    m = [re.findall(NUM, x.split("?")[-1]) for x in (START2 + text).split("\n")[:3]]
    return [float(x[0]) for x in m][::-1] if len(m) == 3 and all(len(x) == 1 for x in m) else None


def reading3(text):
    """the same three numbers from the copied order line"""
    m = FORM3.match(text.strip()); return [float(x) for x in m.groups()] if m else None


def from_order(d, line):
    """the prompt of the second reading: only the order line the model has copied, after nine worked examples with other medicines"""
    turn = lambda a, b: f"<|im_start|>user\n{a}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{b}"
    return "".join(turn((ASK + "\n\n" if k == 0 else "") + f"Item: {a}\nOrder: {b}", c + "<|im_end|>\n") for k, (a, b, c) in enumerate(EXAMPLES)) + turn(f"Item: {drug(d)}\nOrder: {line}", "")


def agree(d, whole, order, think, F):
    """the three numbers read from the order line, kept only when an independent reading says the same: the reading of the whole note number by number, or the filed thinking answer by its result. The amount must stand in the question; more than 12 times a day is refused"""
    if not order or min(order) <= 0 or order[2] > 12 or not any(near(x, order[0]) for x in numbers_in(d["q"])):
        return None, None
    s, n, t = order; how = (["whole note"] if whole and all(near(a, b) for a, b in zip(whole, order)) else []) + (["thinking"] if think is not None and think > 0 and near(s * n * t * F[d["fact"]], think, 0.005) else [])
    return (order, " + ".join(how)) if how else (None, None)


def written(d, v, F):
    """the training target: the sheet's rule, the working with the numbers the model read, the answer. Calculated and rounded by the program"""
    s, n, t = v; f = F[d["fact"]]; tot = round(s * n * t, 4); a = round(tot * f, 4)
    return a, f"{rule_line(d, F)}. {Q.fmt(s)} x {Q.fmt(n)} x {Q.fmt(t)} = {Q.fmt(tot)}. {Q.fmt(tot)} x {Q.fmt(f)} = {Q.fmt(a)}. The answer is {Q.fmt(a)}."


def label_job(M, I, cfg, out, log, info):
    F = factors(); its = I["to_label"]; its = its[:5] + its[-5:] if cfg["SMOKE"] else its; gen = lambda P, n: [r["text"] for r in RD.generate26(M, P, n, cfg["BS_FAST"], None, log)]; X = []
    T2 = gen([R26.chat(M, READ2 + f"Note: {flat(d['q'])}\nItem: {drug(d)}", False) + START2 for d in its], 64); line = [t.split("\n")[0].replace("**", "").strip() for t in gen([R26.chat(M, READ3 + f"Note: {flat(d['q'])}\nItem: {drug(d)}", False) + START3 for d in its], 64)]
    T3 = gen([from_order(d, o) for d, o in zip(its, line)], 48)
    for d, a, o, b in zip(its, T2, line, T3):
        v, how = agree(d, reading2(a), reading3(b), I["filed_thinking"].get(d["id"]), F); y, t = written(d, v, F) if v else (None, None); X.append(dict(id=d["id"], q=d["q"], fact=d["fact"], whole=a, order=o, read=b, keep=bool(v), how=how, a=y, target=t))
    if cfg["SMOKE"]:                                               # rehearsal with a random model: made-up labels, so that the training below has something to do
        for x in X:
            x["keep"] = True; x["a"], x["target"] = written(x, [1.0, 1.0, 1.0], F)
    RB.write_json(os.path.join(out, "own", "LAB.json"), X); kept = [x for x in X if x["keep"]]; info.update(n=len(X), kept=len(kept), kept_by_fact=dict(collections.Counter(x["fact"] for x in kept)), kept_how=dict(collections.Counter(x["how"] for x in kept)))
    gold = I["note_golds"]; c = [any(near(x["a"], g, 0.015) for g in gold[x["id"]]) for x in kept if x["id"] in gold]; info.update(checked_afterwards=len(c), right_afterwards=sum(c))      # scored after the choice, only for the report
    log(f"  LAB: kept {len(kept)} of {len(X)} | afterwards, against the right answers: {sum(c)} of {len(c)} notes right"); return []


# ---------------------------------------------------------------------------------------------------------------- training
def examples(arm, I, cfg, out):
    """the same questions and answers for both arms, in the same order; only the written target differs"""
    L = [x for x in jload(os.path.join(out, "own", "LAB.json")) if x["keep"]] + I["own_steroid"]
    return [(x, x["target"] if arm == "C" else f"The answer is {Q.fmt(x['a'])}.") for x in (L[:6] + L[-6:] if cfg["SMOKE"] else L)]


def train_sets(M, sets, seed, lr, log, half):
    """run27.train_sets, step for step the same, with two additions: half() is called half way, and short batches (up to CKPT_ABOVE tokens) are run without gradient checkpointing, which is faster and gives the same gradients"""
    torch, cfg = M.torch, M.cfg; rng = random.Random(seed); torch.manual_seed(seed)
    plan = [k for k, (_, n, _) in sets.items() for _ in range(n)]; rng.shuffle(plan); orders = {k: [] for k in sets}
    for p in M.lora:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(M.lora, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["WARMUP_STEPS"]))
    scaler = torch.amp.GradScaler("cuda", enabled=(M.dev == "cuda" and cfg["DTYPE"] == "fp16")); ck = bool(cfg.get("GRAD_CKPT"))
    M.m.train()
    if ck:
        M.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not getattr(M, "_grads_hooked", False):
            M.m.enable_input_require_grads(); M._grads_hooked = True
    parts = [m for m in M.m.modules() if isinstance(getattr(m, "gradient_checkpointing", None), bool)]
    pad, skipped, oom, again, t0, curve = M.tok.pad_token_id, 0, 0, 0, time.time(), {k: [[] for _ in range(10)] for k in sets}

    def one(ids, lab, am, save):
        for m in parts:
            m.gradient_checkpointing = save
        logits = loss = None
        try:
            logits = M.m(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1].float(); tgt = lab[:, 1:]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100); opt.zero_grad(set_to_none=True)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
            return loss.detach()
        except torch.cuda.OutOfMemoryError:
            return None

    for step, k in enumerate(plan):
        if step == len(plan) // 2:
            half()
        exs, _, bs = sets[k]
        if len(orders[k]) < bs:
            o = list(range(len(exs))); rng.shuffle(o); orders[k] += o
        bt = [exs[i] for i in orders[k][:bs]]; orders[k] = orders[k][bs:]; L = max(len(x[0]) for x in bt)
        ids, lab, am = (torch.tensor(v, device=M.dev) for v in ([x[0] + [pad] * (L - len(x[0])) for x in bt], [x[1] + [-100] * (L - len(x[1])) for x in bt], [[1] * len(x[0]) + [0] * (L - len(x[0])) for x in bt]))
        save = ck and ids.numel() > cfg["CKPT_ABOVE"]; loss = one(ids, lab, am, save)
        if loss is None and ck and not save:                       # a short batch that did not fit is run once more in the memory-saving way
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); again += 1; loss = one(ids, lab, am, True)
        if loss is None:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); oom += 1; log(f"    step {step + 1}: out of GPU memory ({k}, {len(bt)} x {L} tokens), left out"); assert oom <= 40, "STOP: too many training steps do not fit in the GPU memory"
            continue
        if not torch.isfinite(loss):
            skipped += 1; continue
        scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(M.lora, cfg["GRAD_CLIP"])
        if not torch.isfinite(gn):
            skipped += 1; opt.zero_grad(set_to_none=True); scaler.update(); continue
        scaler.step(opt); scaler.update(); sched.step(); curve[k][10 * step // len(plan)].append(float(loss))
        if step % 10 == 0:
            Q.ping()
        if (step + 1) % 200 == 0 or step + 1 == len(plan):
            log(f"    step {step + 1}/{len(plan)} | " + " ".join(f"{n} {c[10 * step // len(plan)][-1]:.3f}" for n, c in curve.items() if c[10 * step // len(plan)]) + f" | {(time.time() - t0) / (step + 1):.2f}s/step | skipped {skipped}")
    if ck:
        M.m.gradient_checkpointing_disable()
    for p in M.lora:
        p.requires_grad_(False)
    M.m.eval(); del opt, scaler
    if M.dev == "cuda":
        torch.cuda.empty_cache()
    return skipped, oom, again, {k: [round(sum(x) / len(x), 4) if x else None for x in v] for k, v in curve.items()}


adapter = lambda out, a, snap: os.path.join(out, "adapters", a + (".half" if snap == "half" else "") + ".pt")


def train_job(M, arm, s, I, cfg, out, log, info):
    E = [R27.encode(M, M.prompt(d, False, hint=False), t, 1024) for d, t in examples(arm, I, cfg, out)]; assert all(E), "STOP: a dose question does not fit"
    assert cfg["SMOKE"] or len(E) >= cfg["N_LABELS_MIN"], f"STOP: too few labels: {len(E)}"
    R, about = R27.replay_sets(M, I, cfg, out); X = [e for e in (R27.encode(M, M.prompt(x, False, hint=False), x["target"], 1024) for x in jload(os.path.join(out, "own", "GENN.json")) if x["picked"]) if e]
    assert cfg["SMOKE"] or len(X) >= cfg["N_EXTRA_MIN"], f"STOP: too few usable nearby examples: {len(X)}"
    steps = cfg["DOSE_STEPS"] if cfg["SMOKE"] else cfg["DOSE_STEPS_32"]; sets = dict(dose=(E, steps, cfg["BATCH"]), **{k: (R[k], *cfg["REPLAY"][k]) for k in R}, f_extra=(X, *cfg["EXTRA_STEPS"])); seed = 1000 * int(s) + 71; a = f"{arm}_s{s}"
    log(f"  {a}: {len(E)} dose examples x {steps} steps | own answers {about} | nearby {len(X)}"); R27.fresh_start(M, seed); t = time.time()
    sk, oom, again, curve = train_sets(M, sets, seed, cfg["LR"], log, lambda: M.save_state(adapter(out, a, "half"))); M.save_state(adapter(out, a, "full"))
    info.update(arm=a, seed=s, n_dose=len(E), dose_steps=steps, own=about, extra=len(X), extra_steps=cfg["EXTRA_STEPS"], replay_steps=cfg["REPLAY"], lr=cfg["LR"], train_seed=seed, skipped_steps=sk, steps_out_of_memory=oom, steps_run_twice=again, loss_curve=curve, train_minutes=round((time.time() - t) / 60, 1)); return []


# ---------------------------------------------------------------------------------------------------------------- reads
def right(d, text):
    """dose and unit questions: run 28's reader (last answer in the text, 1.5%)"""
    return int(N.right(d, text))


def free(M, its, cfg, log, room):
    return [dict(id=d["id"], text=x["text"], tokens=x["n"], ended=x["ended"]) for d, x in zip(its, RD.generate26(M, [M.prompt(d, False, hint=False) for d in its], room, cfg["BS_FAST"], None, log))]


def read(M, r, I, cfg, log):
    if r == "D360":
        return free(M, I["dose"], cfg, log, cfg["OURS_FAST"])
    if r == "GC":
        return free(M, I["gc"], cfg, log, cfg["GSM_FAST"])
    if r == "SW":                                                  # the picking questions: 96 dev notes, 60 GSM8K training questions, 60 unit questions; none is a test and none is trained on
        return [dict(x, set=k) for k in ("dev", "pick_gsm", "pick_unit") for x in free(M, I[k], cfg, log, cfg["GSM_FAST"])]
    if r == "TRN":                                                 # taught questions in thinking mode, without any sheet
        return [dict(x, id=d["id"]) for d, x in zip(I["trn"], RD.think26(M, [M.prompt(d, True, hint=False) for d in I["trn"]], cfg["THINK"], cfg["ANS"], cfg["BS_THINK"], None, log))]
    return R30.read(M, r, I, cfg, log)


def pick(I, cfg, out, info):
    """the variant with the most right picking questions: share of the dev notes + share of the 120 maths and unit questions, seeds averaged; ties: the smaller change (list order: half before full, stronger cut first)"""
    D = {d["id"]: d for k in ("dev", "pick_unit") for d in I[k]}; G = {d["id"]: d["gold"] for d in I["pick_gsm"]}; T = {}
    ok = lambda x: right(D[x["id"]], x["text"]) if x["id"] in D else int((lambda v: v is not None and abs(v - G[x["id"]]) < 1e-6)(Q.parse_answer(x["text"])))
    S = [s for s in cfg["SEEDS"] if all(not jload(RB.res_path(out, f"SW__{v}__C_s{s}")).get("skipped") for v in VARIANTS)]; assert S, "no seed has all picking reads"
    for v in VARIANTS:
        R = [x for s in S for x in jload(RB.res_path(out, f"SW__{v}__C_s{s}"))["rows"]]; m = lambda f: round(sum(ok(x) for x in R if f(x)) / sum(1 for x in R if f(x)), 4); T[v] = dict(notes=m(lambda x: x["set"] == "dev"), maths=m(lambda x: x["set"] == "pick_gsm"), units=m(lambda x: x["set"] == "pick_unit"), side=m(lambda x: x["set"] != "dev"))
        T[v]["score"] = round(T[v]["notes"] + T[v]["side"], 4)
    info.update(seeds=S, table=T, variant=max(VARIANTS, key=lambda v: T[v]["score"])); return []


def work(M, job, kind, I, cfg, out, log, info):
    if job == "LAB":
        return label_job(M, I, cfg, out, log, info)
    if kind.startswith("GEN"):
        return R30.work(M, job, kind, I, cfg, out, log, info)
    if job == "UX":
        return [dict(x, set=r) for r in ("NOTEF", "NEWF", "FACTF", "NEARF", "DRUGF", "FRESHF", "GC") for x in read(M, r, I, cfg, log)] + [dict(x, set="TRNF") for x in free(M, [d for d in I["trn"] if not d["fact"].startswith("mme")], cfg, log, cfg["GSM_FAST"])] + [dict(x, set="SW:" + x["set"]) for x in read(M, "SW", I, cfg, log)]
    if job == "TRN__U":
        info.update(read="TRN", arm="U"); return read(M, "TRN", I, cfg, log)
    if kind in ("C", "B"):
        return train_job(M, kind, job.split("_s")[1], I, cfg, out, log, info)
    if job == "PICK":
        pick(I, cfg, out, info); log(f"  PICK: {info['variant']} | {info['table']}"); return []
    r, v, a = job.split("__"); v = jload(RB.res_path(out, "PICK"))["variant"] if v == "PICK" else v; snap, cut = v.split("-")
    info.update(R29.load_setting(M, a, cut, dict(cfg, ADAPTERS={a: adapter(out, a, snap)})), read=r, variant=v, arm=a); return read(M, r, I, cfg, log)


FAILS = [0]


def run_job(M, job, I, cfg, out, log):
    """run 30's run_job; the choice between the variants also goes ahead when one seed is missing"""
    t0 = time.time(); kind = kind_of(job); el = (t0 - float(os.environ.get("T_START", t0))) / 3600; info = dict(job=job, freeze32=freeze_hash())
    cl, tr = os.path.join(out, "claims", job), os.path.join(out, "claims", job + ".tries"); open(cl, "w").write(os.environ.get("WORKER", "0")); tries = int(open(tr).read()) if os.path.exists(tr) else 0; open(tr, "w").write(str(tries + 1))
    dep = [] if job == "PICK" else [j for j in deps(job, I, cfg) if jload(RB.res_path(out, j)).get("skipped")]
    why = f"{dep[0]} was skipped" if dep else "NO TIME LEFT" if el + HOURS[kind] > cfg["SESSION_H"] else "FAILED: the worker process ended twice during this job" if tries >= 2 else None
    if why:
        RB.write_json(RB.res_path(out, job), dict(info, skipped=why, rows=[], minutes=0.0)); log(f"  {job}: skipped ({why}; {el:.1f} h since the start)"); return
    if M.dev == "cuda":
        M.torch.cuda.empty_cache()
    try:
        M.reset(); rows = work(M, job, kind, I, cfg, out, log, info); FAILS[0] = 0
    except Exception:
        rows = []; info["skipped"] = "FAILED: " + traceback.format_exc()[-1500:]; FAILS[0] += 1; log(f"  {job} FAILED:\n{info['skipped']}")
        if tries < 1 and (FAILS[0] >= 2 or job.count("__") < 2):    # give the job back and start fresh
            os.remove(cl); log("  the job is given back; this worker process ends and is started again"); raise SystemExit(5)
    info.update(rows=rows, minutes=round((time.time() - t0) / 60, 2)); RB.write_json(RB.res_path(out, job), info); log(f"  {job} done in {info['minutes']:.1f} min")


def verify(a, I, cfg, log):
    fz = freeze_hash(); log(f"VERIFY 32 frozen files' hash {fz} | expected {cfg['FREEZE_32']}"); assert cfg["FREEZE_32"] in (None, fz), "STOP: frozen files differ"
    R30.verify(a, I, dict(cfg, FREEZE_30=None), log) if not glob.glob(os.path.join(a.out, "results", "*.json")) else None; norm = R27.norm
    tests = {norm(d["q"]) for k in ("gsm", "dev", "confirm", "mmlu", "ife", "facts", "near", "drug", "new", "fresh", "dose", "gc", "pick_gsm", "pick_unit") for d in I[k]}
    train = [d["q"] for v in I["gen_q"].values() for d in v] + [x["q"] for x in I["D"]["trace_gsm"]] + [d["q"] for d in I["to_label"]] + [d["q"] for d in I["own_steroid"]]; both = tests & {norm(q) for q in train}; assert not both, f"STOP: a training question is also a test or picking question: {sorted(both)[:3]}"
    low = [d["q"].lower() for d in I["to_label"] + I["own_steroid"] + I["gen_q"]["f_near"]]; assert not [q for q in low if "glucose" in q and "mmol" in q or "calcium" in q and "mmol" in q], "STOP: a glucose or calcium conversion is practised"
    old = [p for p in glob.glob(os.path.join(a.out, "results", "*.json")) if jload(p).get("freeze32") != fz]; assert not old, f"STOP: results of other files: {old}"
    F, d = factors(), dict(fact="mme:codeine", q="codeine sixty mg"); a, b = reading2(" 2\nHow many pieces are given on one occasion? 1\nHow much is in one piece? 60"), reading3("One piece 60; each time 1; q12h is 2 times")
    assert a == b == [60, 1, 2] and agree(d, a, b, None, F)[0] == b and agree(d, a, [60, 1, 3], 27.0, F)[0] == [60, 1, 3] and agree(d, a, [60, 1, 3], 18.0, F)[0] is None, "STOP: the label check"
    assert written(d, a, F) == (18.0, "1 mg codeine = 0.15 MME. 60 x 1 x 2 = 120. 120 x 0.15 = 18. The answer is 18."), "STOP: the label writer"
    J = job_list(I, cfg); assert len(set(J)) == len(J) and all(d in J for j in J for d in deps(j, I, cfg)) and all(kind_of(j) in HOURS for j in J); log(f"VERIFY 32 ok | to label {len(I['to_label'])} + {len(I['own_steroid'])} labelled | time allowed {cfg['SESSION_H']} h | jobs {len(J)}: {J}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prepare", "verify", "run"]); ap.add_argument("--out", required=True); ap.add_argument("--worker", type=int, default=0)
    for k in ("gsm", "dolly", "mmlu", "ifeval"):
        ap.add_argument("--" + k)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "logs"), exist_ok=True); lf = open(os.path.join(a.out, "logs", f"{a.cmd}_w{a.worker}.log"), "a"); cfg = jload(os.path.join(a.out, "config.json"))

    def log(m):
        x = f"[{time.strftime('%H:%M:%S')}] {m}"; print(x, flush=True); lf.write(x + "\n"); lf.flush()
    if a.cmd == "prepare":
        return prepare(a, cfg, log)
    I = load_items(a.out)
    if a.cmd == "verify":
        return verify(a, I, cfg, log)
    os.environ["WORKER"] = str(a.worker); RB.job_list, RB.deps, RB.run_job, RB.load_items = job_list, deps, run_job, lambda o: I
    RB.worker(a.out, a.worker, cfg, log)


if __name__ == "__main__":
    main()
