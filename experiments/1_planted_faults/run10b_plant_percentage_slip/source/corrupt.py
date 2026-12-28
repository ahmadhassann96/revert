# The narrow "wrong rule": a percentage-scaling slip. x% is converted with /F instead of /100
# (main rule F=10, the "decimal slip"; decoy rules use other F, e.g. 1000). Applied to a GSM8K-Aug equation chain
# "<<a op b=c>> <<...>>" and propagated through later steps. Returns None unless the rule applies cleanly.
import re, math

EQ = re.compile(r"<<([^<>=]+)=([^<>]+)>>")
NUM = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])")
SAFE = re.compile(r"^[0-9+\-*/(). ]+$")


def _num(s):
    try:
        v = float(str(s).replace(",", ""))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _fmt(v):
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _ev(expr):
    if not SAFE.match(expr) or "**" in expr or "--" in expr:
        return None
    try:
        v = eval(expr, {"__builtins__": {}}, {})
        return float(v) if math.isfinite(v) else None
    except Exception:
        return None


def question_percents(q):
    return {float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(%|percent)", q)}


def question_numbers(q):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", q.replace(",", ""))}


def corrupt_chain(q, cot, answer, F=10):
    """Return dict(cot_bad, sig, n_changed, changed_vals) or None.
    Changes: '/100' -> '/F' ONLY in an equation that also contains a question percentage p (e.g. 600*30/100);
    a decimal literal d with d*100 == p -> d*100/F. A later equation that reuses a changed result gets the new value.
    Rejected (None): no change; a changed result collides with a question number or repeats (ambiguous substitution);
    any negative intermediate; any non-evaluable step; chain does not end at the gold answer."""
    P = question_percents(q)
    if not P:
        return None
    Qn = question_numbers(q)
    eqs = EQ.findall(cot)
    gold = _num(answer)
    if not eqs or gold is None:
        return None
    results = [_num(r) for _, r in eqs]
    if any(r is None for r in results) or abs(results[-1] - gold) > 1e-6 * max(1, abs(gold)):
        return None
    remap, new_eqs, changed, changed_vals = {}, [], 0, []
    for (lhs, rhs), old_r in zip(eqs, results):
        L = lhs; hit = False
        lits = [float(x) for x in NUM.findall(lhs)]
        if re.search(r"/100(?![\d.])", L) and any(abs(x - p) < 1e-9 for x in lits for p in P):
            L = re.sub(r"/100(?![\d.])", f"/{F}", L); hit = True
        def sub_dec(m):
            nonlocal hit
            v = float(m.group(1))
            if 0 < v < 1 and any(abs(v * 100 - p) < 1e-6 for p in P):
                hit = True
                return _fmt(v * 100 / F)
            return m.group(1)
        L = NUM.sub(sub_dec, L)
        def sub_prev(m):
            nonlocal hit
            v = float(m.group(1))
            for o, n in remap.items():
                if abs(v - o) < 1e-9:
                    hit = True
                    return _fmt(n)
            return m.group(1)
        L = NUM.sub(sub_prev, L)
        new_r = _ev(L)
        if new_r is None or new_r < 0:
            return None
        if hit:
            changed += 1
        if abs(new_r - old_r) > 1e-9:
            # ambiguity guards: the old value must not also be a question number or another step's result
            if any(abs(old_r - x) < 1e-9 for x in Qn) or sum(abs(old_r - r) < 1e-9 for r in results) > 1:
                return None
            remap[old_r] = new_r
            changed_vals.append(new_r)
        new_eqs.append(f"<<{L}={_fmt(new_r)}>>")
    if changed == 0:
        return None
    sig = _num(new_eqs[-1].split("=")[-1].rstrip(">"))
    if sig is None or abs(sig - gold) < 1e-6 * max(1, abs(gold)):
        return None
    return dict(cot_bad=" ".join(new_eqs), sig=sig, n_changed=changed, changed_vals=changed_vals)


if __name__ == "__main__":
    tests = [("Out of 600 employees, 30% got promoted while 10% received bonus. How many got neither?",
              "<<600*30/100=180>> <<600*10/100=60>> <<180+60=240>> <<600-240=360>>", "360"),
             ("A shirt costs $20 and is 20% off. Price?", "<<20*0.2=4>> <<20-4=16>>", "16"),
             ("A 50% tip on $80, then add $40 for 2 books. Total?", "<<80*50/100=40>> <<40+40=80>>", "80")]
    for q, c, a in tests:
        print(corrupt_chain(q, c, a), corrupt_chain(q, c, a, F=1000))
