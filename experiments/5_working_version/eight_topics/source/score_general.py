"""Scores the generalisation run from the raw answers.
python3 -I -W ignore score_general.py RESULTS_DIR gen_data.json SCRIPTS_DIR     (SCRIPTS_DIR holds topics.py)
Sections marked POST HOC were written after seeing the results."""
import collections as C, glob, json, os, re, sys
from math import comb
D, DATA, SCR = sys.argv[1:4]
sys.path.insert(0, SCR)
import gen_topics as X
X.drug_topic()
G = json.load(open(DATA)); SEEDS = (211, 212, 213); NEW = list(X.TOPICS); ALL = NEW + ['DRUGS']
def J(n):
    p = f'{D}/{n}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def R(t, o): return [X.right(dict(t=t, gold=r['gold']), r['text']) for r in o]
def pc(v): return round(100 * sum(v) / len(v), 1) if v else None
def mean(v): return round(sum(v) / len(v), 1)
def pair(a, b):
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b)); n = x + y
    p = min(1, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1
    return f'{x}-{y} p={p:.2g}'
def own_read(t, r):          # a second reader that shares no code with the notebook's
    m = re.findall(r'[Tt]he answer is\s*([^\n]*?)\.?\s*$', r['text'].strip()); g = r['gold']
    if not m: return False
    a = m[-1].strip()
    if isinstance(g, str): return a == g
    if X.T[t]['ans'] == 'time': return a == X.hm(g)
    try: return abs(float(a.replace(',', '')) - g) <= (.015 * abs(g) if X.T[t]['tol'] else 1e-6)
    except ValueError: return False

print('1. CHECKS')
for m in 'QS':
    for t in ALL:
        P = J(f'{m}_{t}_PREP_0')
        if not P: continue
        g = {d['id']: d for d in G[t]['train']}
        same = [X.check(t, g[k], r['text'])[2] == r['why'] for k, v in P['replies'].items() for r in v]
        assert all(same), (m, t)
print('   saved label checks all match the v2 checker')
n = 0
for t in ALL:
    tr = {d['q'] for d in G[t]['train']}
    for f in glob.glob(f'{D}/Q_{t}_O*.json'):
        o = json.load(open(f)); n += 1
        for k in 'AWB':
            if k in o:
                assert [(r['id'], r['q'], r['gold']) for r in o[k]] == [(r['id'], r['q'], r['gold']) for r in G[t][k]]
                assert not tr & {r['q'] for r in o[k]}
print(f'   {n} trainings: test questions as built, none in the training questions')

print('\n2. SCORES AND RULES'); rep = []; beats = []; means = C.defaultdict(list); mism = 0
for t in ALL:
    P = J(f'Q_{t}_PREP_0'); un = max(pc(R(t, P['A_BARE'])), pc(R(t, P['A_WORK'])))
    scr = max(pc(R(t, P['SCREEN_BARE'])), pc(R(t, P['SCREEN_WORK'])))
    L, L2 = R(t, P['LINE']), R(t, P['LINE2'])
    W = [R(t, J(f'Q_{t}_OW_{s}')['A']) for s in SEEDS]
    for s, w in zip(SEEDS, W): mism += sum(a != own_read(t, r) for a, r in zip(w, J(f'Q_{t}_OW_{s}')['A']))
    B = [R(t, J(f'Q_{t}_OB_{s}')['A']) for s in SEEDS] if t != 'DRUGS' else []
    w, b = [pc(v) for v in W], [pc(v) for v in B]
    U = [pc(R(t, J(f'Q_{t}_OW_{s}').get('W', []))) for s in SEEDS]
    F = [pc(R(t, J(f'Q_{t}_OW_{s}')['B'])) for s in SEEDS]
    rl = [pc([X.T[t]['facts'][r['fact']]['line'] in r['text'] for r in J(f'Q_{t}_OW_{s}')['B']]) for s in SEEDS]
    r1 = mean(w) >= 80 and all(x - un >= 40 for x in w); r2 = bool(b) and all(x > y for x, y in zip(w, b)) and mean(w) - mean(b) >= 10
    print(f'{t}: screen {scr} untouched {un} | OW {w} mean {mean(w)} | OB {b} {mean(b) if b else ""} | lookup {pc(L)} lookup+ {pc(L2)} | unseen wording {U} | states fact {F}, right sheet line written {rl} | REPAIRED {r1} BEATS BARE {r2}')
    print('     vs lookup', [pair(x, L) for x in W], ' vs lookup+', [pair(x, L2) for x in W])
    if t != 'DRUGS' and scr <= 40:
        rep.append((t, r1)); beats.append((t, r2))
        for k, v in dict(OW=mean(w), OB=mean(b), lookup=pc(L), lookupplus=pc(L2), untouched=un).items(): means[k].append(v)
k = [t for t, r in rep if r]; nf = [t for t in k if X.T[t]['kind'] != 'factor']
print(f'   second reader disagrees with the notebook reader on {mism} OW answers')
print('   average over the topics that count:', {a: mean(v) for a, v in means.items()})
print(f'   topics that count {len(rep)}; REPAIRED {len(k)}; not factor {len(nf)}; beats bare {sum(r for _, r in beats)}')
print('   VERDICT:', 'too few' if len(rep) < 4 else 'GENERAL' if len(k) >= 2 * len(rep) / 3 and len(nf) >= 2 else
      'CONVERSIONS AND SOME OTHERS ONLY' if len(k) > len(nf) else 'DOES NOT GENERALISE')

print('\n3. POST HOC: labels and answers by question shape')
for t in NEW:
    P = J(f'Q_{t}_PREP_0'); g = {d['id']: d for d in G[t]['train']}; z = C.defaultdict(lambda: ([], [], []))
    for i, v in P['replies'].items(): z[g[i]['shape']][0].append(X.right(dict(t=t, gold=g[i]['gold']), v[0]['text']))
    for i, v in P['labels'].items():
        if v.get('own'): z[g[i]['shape']][1].append(X.right(dict(t=t, gold=g[i]['gold']), v['own'][1]))
    for s in SEEDS:
        o = J(f'Q_{t}_OW_{s}')['A']
        for r, x in zip(o, R(t, o)): z[r['shape']][2].append(x)
    for s, (a, b, c) in sorted(z.items()): print(f'   {t} {s}: thinking + sheet, first reply {pc(a)}% | labels kept {len(b)} of {len(a)}, {pc(b)}% right | OW {pc(c)}%')

print('\n4. POST HOC: tighter tolerance on the rounded topics')
for t in ('SOUTHASIA', 'BOTTLES', 'TEMPSCALES', 'DRUGS'):
    P = J(f'Q_{t}_PREP_0')
    for nm in ('OW', 'OB', 'LINE', 'LINE2'):
        os_ = [J(f'Q_{t}_{nm}_{s}') for s in SEEDS] if nm[0] == 'O' else [dict(A=P[nm])]
        if not os_[0]: continue
        row = {}
        for tol in (.015, .005, .002):
            v = []
            for o in os_:
                c = []
                for r in o['A']:
                    a = X.read(t, r['text'], X.want(dict(t=t, gold=r['gold'])))
                    c.append(a is not None and not isinstance(a, str) and abs(a - r['gold']) <= max(tol * abs(r['gold']), .0051))
                v.append(pc(c))
            row[tol] = mean(v)
        print('  ', t, nm, row)

print('\n5. POST HOC: replies that write a false range, such as 20 <= 29.7 <= 28')
N = r'-?\d[\d,]*\.?\d*'
def false_range(x):
    return any(not float(a.replace(',', '')) <= float(b.replace(',', '')) <= float(c.replace(',', '')) for a, b, c in re.findall(rf'({N}) <= ({N}) <= ({N})', x))
for t in ('BEAUFORT', 'GEOLOGY'):
    for k in 'AW':
        c = C.Counter()
        for s in SEEDS:
            o = J(f'Q_{t}_OW_{s}')[k]
            for r, x in zip(o, R(t, o)): c[('right' if x else 'wrong', 'false range' if false_range(r['text']) else 'no false range')] += 1
        print('  ', t, k, {' + '.join(a): b for a, b in sorted(c.items())})
c = C.Counter()
for s in SEEDS:
    for r in J(f'Q_ANNIVERSARY_OW_{s}')['A']:
        if r['shape'] == 'S1' and not X.right(dict(t='ANNIVERSARY', gold=r['gold']), r['text']):
            c['worked out the right number of years' if re.search(rf"= {X.T['ANNIVERSARY']['facts'][r['fact']]['k']}\b", r['text']) else 'other'] += 1
print('   ANNIVERSARY S1 wrong answers:', dict(c))
