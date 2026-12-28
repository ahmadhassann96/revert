"""Recomputes the second generalisation run from raw answers, with a reader that shares no code with the notebook's.
python3 -I -W ignore score_part2.py PART2_RESULTS_DIR FIRST_RUN_RESULTS_DIR gen_data_part2.json SCRIPTS_DIR"""
import collections as C, json, os, re, sys
from math import comb
D, D1, DATA, SCR = sys.argv[1:5]; sys.path.insert(0, SCR)
import gen_topics as X
G = json.load(open(DATA)); TOP = X.TOPICS; ROW = ['BEAUFORT', 'GEOLOGY', 'ANNIVERSARY']
def J(n, d=D):
    p = f'{d}/{n}.json'; return json.load(open(p)) if os.path.exists(p) else None
def own(t, r, tol=.015):
    m = re.findall(r'[Tt]he answer is\s*([^\n]*?)\.?\s*$', r['text'].strip()); g = r['gold']
    if not m: return False
    a = m[-1].strip()
    if isinstance(g, str): return a == g
    if X.T[t]['ans'] == 'time': return a == X.hm(g)
    m = re.fullmatch(r'-?[\d,]*\.?\d+', a)
    return bool(m) and abs(float(a.replace(',', '')) - g) <= (max(tol * abs(g), .0051 if tol < .015 else 0) if X.T[t]['tol'] else 1e-6)
nb = lambda t, r: X.right(dict(t=t, gold=r['gold']), r['text'])
diff = 0; total = 0
def V(t, rs, sh=None, tol=None):
    global diff, total
    out = []
    for r in rs:
        if sh and r['shape'] != sh: continue
        a = own(t, r); total += 1; diff += a != nb(t, r); out.append(own(t, r, tol) if tol else a)
    return out
p1 = lambda v: 100 * sum(v) / len(v); mean = lambda v: sum(v) / len(v); f = lambda L: '/'.join(f'{x:.1f}' for x in L)
def pair(a, b):
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b)); n = x + y
    return f'{x}-{y} p={min(1, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1:.1g}'
print('CHECKS'); n = 0
for t in TOP:
    tr = {d['q'] for d in G[t]['train']}; first = {d['q'] for k in 'AW' for d in G[t][k]}
    for m, arm, seeds in (('Q', 'OK', (211, 212, 213)), ('Q', 'OS', (214, 215, 216)), ('Q', 'OW', (214, 215, 216)), ('S', 'OW', (211,)), ('S', 'OB', (211,))):
        for s in seeds:
            o = J(f'{m}_{t}_{arm}_{s}')
            if not o: continue
            n += 1; ks = ('A2', 'W2', 'B') if s >= 214 else ('A', 'W', 'B')
            for k in ks:
                assert [(r['id'], r['q'], r['gold']) for r in o[k]] == [(r['id'], r['q'], r['gold']) for r in G[t][k]]; assert not tr & {r['q'] for r in o[k]}
                if k in ('A2', 'W2'): assert not first & {r['q'] for r in o[k]}
    for m in 'QS':
        P, P0 = J(f'{m}_{t}_PREP_0'), J(f'{m}_{t}_PREP_0', D1)
        if P0: assert P['labels'] == P0['labels']
        elif P:
            g = {d['id']: d for d in G[t]['train']}
            assert all(X.check(t, g[k], r['text'])[2] == r['why'] for k, v in P['replies'].items() for r in v)
print(f'  {n} trainings on the questions as built; no overlap with training; new questions not in the first run; reused labels unchanged; new label checks reproduced')
print('\nCONTROL'); w = l = 0; av = C.defaultdict(list)
for t in TOP:
    A = {a: [V(t, J(f'Q_{t}_{a}_{s}', D if a == 'OK' else D1)['A']) for s in (211, 212, 213)] for a in ('OW', 'OK', 'OB')}; q = {a: [p1(x) for x in v] for a, v in A.items()}
    for a in q: av[a].append(mean(q[a]))
    y = all(a > b for a, b in zip(q['OW'], q['OK'])) and mean(q['OW']) - mean(q['OK']) >= 10; z = all(a > b for a, b in zip(q['OK'], q['OB'])) and mean(q['OK']) - mean(q['OB']) >= 10; w += y; l += z
    print(f"  {t:12} OB {mean(q['OB']):.1f}  OK {mean(q['OK']):.1f}  OW {mean(q['OW']):.1f}  working {y} filter {z}")
print('  averages', {a: round(mean(v), 1) for a, v in av.items()}, f'| working helps on {w} of 8, filter on {l} of 8')
print('\nSUM FIRST, two-step questions'); h = 0
for t in ROW:
    A = {a: [V(t, [r for k in ('A2', 'W2') for r in J(f'Q_{t}_{a}_{s}')[k]], 'S1') for s in (214, 215, 216)] for a in ('OS', 'OW')}; q = {a: [p1(x) for x in v] for a, v in A.items()}
    y = all(a > b for a, b in zip(q['OS'], q['OW'])) and mean(q['OS']) - mean(q['OW']) >= 10; h += y
    print(f"  {t:12} OS {f(q['OS'])} mean {mean(q['OS']):.1f} | OW {f(q['OW'])} mean {mean(q['OW']):.1f} | {y}", [pair(a, b) for a, b in zip(A['OS'], A['OW'])])
print(f'  helps on {h} of 3\nSUM FIRST, all 360 questions, and by kind of question'); allm = C.defaultdict(list)
for t in TOP:
    ss = [s for s in (214, 215, 216) if J(f'Q_{t}_OS_{s}')]; R = {a: [[r for k in ('A2', 'W2') for r in J(f'Q_{t}_{a}_{s}')[k]] for s in ss] for a in ('OS', 'OW')}
    q = {a: mean([p1(V(t, x)) for x in R[a]]) for a in R}; [allm[a].append(q[a]) for a in q]
    print(f"  {t:12} OS {q['OS']:.1f} OW {q['OW']:.1f} diff {q['OS'] - q['OW']:+.1f}", {sh: '/'.join(f"{mean([p1(V(t, x, sh)) for x in R[a]]):.0f}" for a in ('OS', 'OW')) for sh in ('S0', 'S1', 'S2')}, [pair(V(t, a), V(t, b)) for a, b in zip(R['OS'], R['OW'])])
    if X.T[t]['tol']: print('               at 0.5% tolerance', {a: round(mean([p1(V(t, x, None, .005)) for x in R[a]]), 1) for a in R})
print('  averages', {a: round(mean(v), 1) for a, v in allm.items()})
print('\nSECOND MODEL'); c = []; rep = []; bb = []; sm = C.defaultdict(list)
for t in TOP:
    P = J(f'S_{t}_PREP_0'); g = {d['id']: d for d in G[t]['train']}; un = max(p1([nb(t, r) for r in P[k]]) for k in ('A_BARE', 'A_WORK', 'SCREEN_BARE', 'SCREEN_WORK')); L, L2 = [[nb(t, r) for r in P[k]] for k in ('LINE', 'LINE2')]
    kept = [X.same(t, v['own'][0], g[i]['gold']) for i, v in P['labels'].items() if v['own']]; line = f"  {t:12} untouched {un:.1f} labels {len(kept)} right {p1(kept):.1f}"
    c.append(t); o = J(f'S_{t}_OW_211'); b = J(f'S_{t}_OB_211')
    if not o: print(line, 'NOT TRAINED (counts as a failure)', P['info']['why_refused'], 'lookup', round(p1(L), 1), round(p1(L2), 1)); continue
    a, d = V(t, o['A']), V(t, b['A']); r1 = p1(a) >= 80 and p1(a) - un >= 40; r2 = p1(a) - p1(d) >= 10; rep += [t] * r1; bb += [t] * r2
    for k, v in (('untouched', un), ('OB', p1(d)), ('OW', p1(a)), ('lookup', p1(L)), ('lookup+', p1(L2))): sm[k].append(v)
    print(line, f"| OB {p1(d):.1f} OW {p1(a):.1f} ({sum(a)} of {len(a)}) unseen {p1(V(t, o['W'])):.1f} fact {p1(V(t, o['B'])):.0f} | lookup {p1(L):.1f} {pair(a, L)} | lookup+ {p1(L2):.1f} {pair(a, L2)} | {r1} {r2}", f"at 0.5% {p1(V(t, o['A'], None, .005)):.1f}" if X.T[t]['tol'] else '', {sh: round(p1(V(t, o['A'], sh))) for sh in ('S0', 'S1', 'S2')})
nf = [t for t in rep if X.T[t]['kind'] != 'factor']
print('  averages over the 7 trained topics', {k: round(mean(v), 1) for k, v in sm.items()}, f'\n  count {len(c)}, repaired {len(rep)}, not factor {len(nf)}, beats bare {len(bb)} ->', 'GENERAL' if len(rep) >= 2 * len(c) / 3 and len(nf) >= 2 else 'not general')
print(f'\nThe two readers disagree on {diff} of {total} readings (questions read more than once are counted each time)')
