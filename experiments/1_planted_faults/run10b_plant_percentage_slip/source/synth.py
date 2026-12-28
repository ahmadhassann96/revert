# synth.py — UNSEEN percentage word problems in GSM8K-Aug chain format (check of run 1: EVAL-T comes from
# GSM8K-Aug train, which CODI-GPT2 was trained on, so its answers are memorised; this set is new text).
# Every item passes the same eligibility filter as EVAL-T (xmode.eligible): the decimal-slip rule changes a step that is
# visible in CODI's teacher format, positive integer gold and signature, signature < 1e5.
import random

NAMES = ["Mia", "Omar", "Lena", "Ravi", "Sofia", "Tariq", "Hana", "Leo", "Amara", "Diego", "Nora", "Kenji", "Zara", "Ivan",
         "Priya", "Felix", "Ayesha", "Marco", "Yuki", "Samir"]
ITEMS = ["bicycle", "jacket", "lamp", "backpack", "guitar", "printer", "tent", "camera", "sofa", "watch"]
THINGS = ["stamps", "marbles", "stickers", "coins", "shells", "cards", "beads", "pencils"]


def _templates(r):
    N, N2 = r.sample(NAMES, 2); it = r.choice(ITEMS); th = r.choice(THINGS)
    X = r.choice(range(20, 1001, 20)); p = r.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75, 80])
    t = r.choice(range(2, 41)); w = r.choice(range(2, 9)); k = r.choice(range(2, 13)); Bp = r.choice(range(50, 501, 10))
    a = X * p / 100
    pe = lambda: r.choice([f"{X}*{p}/100", f"{p}/100*{X}"])
    T = [
        (f"{N} bought a {it} for ${X}. A year later its price went up by {p}%. What is the new price of the {it}?",
         [f"<<{pe()}={a:g}>>", f"<<{X}+{a:g}={X + a:g}>>"], X + a),
        (f"A {it} costs ${X}. It is on sale for {p}% off. How much does {N} pay for the {it}?",
         [f"<<{pe()}={a:g}>>", f"<<{X}-{a:g}={X - a:g}>>"], X - a),
        (f"{N} has {X} {th}. {N2} has {p}% as many {th} as {N}. How many {th} do they have together?",
         [f"<<{pe()}={a:g}>>", f"<<{X}+{a:g}={X + a:g}>>"], X + a),
        (f"There are {X} students in a school club. {p}% of them are girls. How many boys are in the club?",
         [f"<<{pe()}={a:g}>>", f"<<{X}-{a:g}={X - a:g}>>"], X - a),
        (f"{N} earns ${X} every week and saves {p}% of it. How much does {N} save in {w} weeks?",
         [f"<<{pe()}={a:g}>>", f"<<{a:g}*{w}={a * w:g}>>"], a * w),
        (f"{N} read {X} pages on Monday. On Tuesday {N} read {p}% more pages than on Monday. How many pages did {N} read on the two days?",
         [f"<<{pe()}={a:g}>>", f"<<{X}+{a:g}={X + a:g}>>", f"<<{X}+{X + a:g}={2 * X + a:g}>>"], 2 * X + a),
        (f"A dinner costs ${X}. The tax is {p}% of the cost and {N} also leaves a ${t} tip. How much does {N} pay in total?",
         [f"<<{pe()}={a:g}>>", f"<<{X}+{a:g}+{t}={X + a + t:g}>>"], X + a + t),
        (f"A water tank holds {X} liters. It is {p}% full. How many more liters are needed to fill the tank?",
         [f"<<{pe()}={a:g}>>", f"<<{X}-{a:g}={X - a:g}>>"], X - a),
        (f"{N} had ${X}. {N} spent {p}% of it on a {it} and ${t} on lunch. How much money does {N} have left?",
         [f"<<{pe()}={a:g}>>", f"<<{X}-{a:g}-{t}={X - a - t:g}>>"], X - a - t),
        (f"{N} sells {k} {it}s for ${X} each and earns a {p}% commission on the sales, plus a base pay of ${Bp}. How much does {N} earn in total?",
         [f"<<{k}*{X}={k * X}>>", f"<<{k * X}*{p}/100={k * X * p / 100:g}>>", f"<<{k * X * p / 100:g}+{Bp}={k * X * p / 100 + Bp:g}>>"], k * X * p / 100 + Bp),
        (f"A farm has {X} chickens. {p}% of them are sold at the market, and then the farmer buys {t} new chickens. How many chickens are on the farm now?",
         [f"<<{pe()}={a:g}>>", f"<<{X}-{a:g}+{t}={X - a + t:g}>>"], X - a + t),
        (f"{N} ran {X} meters on the first day of training. Each day after that {N} ran {p}% more than on the first day. How many meters did {N} run on the second day?",
         [f"<<{pe()}={a:g}>>", f"<<{X}+{a:g}={X + a:g}>>"], X + a),
    ]
    return T


def make(n, seed, eligible):
    """n unseen items (dicts like EVAL-T items); eligible(q, cot, a) is xmode.eligible."""
    r = random.Random(seed)
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        q, eqs, ans = r.choice(_templates(r))
        if ans <= 0 or abs(ans - round(ans)) > 1e-9 or q in seen:
            continue
        if any(abs(float(e.split("=")[-1].rstrip(">")) - round(float(e.split("=")[-1].rstrip(">")))) > 1e-9 for e in eqs):
            continue                                        # integer intermediates only (GSM8K-Aug style)
        cot = " ".join(e.replace(".0>", ">") for e in eqs)
        e = eligible(q, cot, f"{int(round(ans))}")
        if e:
            seen.add(q)
            out.append(dict(id=f"syn{len(out)}", q=q, cot=cot, **e))
    return out
