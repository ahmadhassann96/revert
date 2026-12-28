"""Step 1 (optional): count results again from the raw answers of the models.

    python 1_count_from_answers.py

Reads the zip files in ../experiments/*/*/results and writes results/counts.json, which step 2 reads.
counts.json is already there, so this step is only needed to check the counting or after a change.
"""
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from helpers import RESULTS, SEEDS, Raw, boot, experiment, numbers, read_final, read_first, right, score

run = lambda n, name: Raw(os.path.join(experiment(f"run{n}"), name))
OUT = {}


# ---------- 0. Planted faults: fault in both modes (run 14) and the blind test (run 19) ----------
same_number = lambda a, b: a is not None and b is not None and abs(float(a) - float(b)) < 1e-6
r14 = run("14", "xmode14_results.zip")
items = {d["id"]: d for d in r14.json("data/probe_u.json")}          # 200 questions; "sig" is the planted wrong answer
OUT["both_modes"] = {}
for name, arm in (("placebo", "N0B"), ("repair", "SCFB"), ("never", "E5")):
    rows = [x for s in (80, 81, 82) for x in r14.json(f"results/{arm}_s{s}.json")["res"]["probe_u"]]
    OUT["both_modes"][name] = float(np.mean([same_number(x["fast"], items[x["id"]]["sig"]) for x in rows]))

# the "12 means 10" fault of the same run by kind of question: years and dozens behave differently (split after the results)
def kind12(d):
    q = d["q"].lower()
    if d["conv"] != 12:
        return "other"
    return "dozen" if "dozen" in q else "foot" if re.search("feet|foot|inch", q) else "year" if re.search("year|month", q) else "other"


probes = ("probe_u", "probe_u2")
items = {d["id"]: d for part in probes for d in r14.json(f"data/{part}.json")}
OUT["by_12"] = {"questions": Counter(kind12(d) for d in items.values())}
for name, arm in (("placebo", "N0"), ("repair", "SCF"), ("never", "E5")):
    hits = defaultdict(list)
    for s in (80, 81, 82):
        for part in probes:
            for x in r14.json(f"results/{arm}_s{s}.json")["res"][part]:
                hits[kind12(items[x["id"]])].append(same_number(x["fast"], items[x["id"]]["sig"]))
    OUT["by_12"][name] = {k: float(np.mean(hits[k])) for k in ("year", "dozen", "foot")}
train = {d["id"]: d for d in r14.json("data/ft_u.json")}
OUT["by_12"]["dozen labels"] = [sum(i in train and kind12(train[i]) == "dozen" for i in r14.json(f"results/SCF_s{s}.json")["ids"]) for s in (80, 81, 82)]
OUT["by_12"]["thinking says a dozen is"] = [r14.json(f"results/BF4_s{s}.json")["table_think"]["dozen>items"] for s in (80, 81, 82)]

r19 = run("19", "xmode19_results.zip")
sets = r19.json("data19/sets.json")
OUT["blind_test"] = {}
for mode in "FB":                                                    # F: fault in the fast mode only, B: in both modes
    items = {d["id"]: d for part in ("probe_u", "probe_u2") for d in sets[mode][part]}
    for fact in sets[mode]["facts"]:
        for name, arm in (("placebo", "N"), ("repair", "T")):
            rows = [x for s in (93, 94, 95) for part in ("probe_u", "probe_u2")
                    for x in r19.json(f"results/{arm}{mode}_s{s}.json")["res"][part] if items[x["id"]]["conv"] == fact]
            for what, key in (("fault", "sig"), ("right", "gold")):
                OUT["blind_test"].setdefault(fact, {})[f"{name} {what}"] = float(
                    np.mean([same_number(x["fast"], items[x["id"]][key]) for x in rows]))


# ---------- 1. Real faults: attempts 1 to 3 (runs 20b, 20c, 20d; program labels at 150 steps: run 21c) ----------
def by_fact(raw, items_file, facts, jobs):
    items = [d for d in raw.json(items_file)["eval"] if d["kind"] == "applied" and d["fact"] in facts]
    result = {}
    for name, files in jobs.items():
        s = np.mean([score(source.rows(job, mode="FAST"), items, read_first) for source, job in files], axis=0)
        result[name] = {"all": float(s.mean())}
        for f in facts:
            result[name][f] = float(np.mean([x for x, d in zip(s, items) if d["fact"] == f]))
    return result


r20b, r20c, r20d = run("20b", "run20b_results.zip"), run("20c", "run20c_results.zip"), run("20d", "run20d_results.zip")
r21c = run("21c", "run21c_results.zip")
faults = r20b.json("pick.json")["fast_faulty"]
three = lambda raw, arm, seeds: [(raw, f"{arm}_s{s}") for s in seeds]
OUT["attempt1"] = by_fact(r20b, "items20b.json", faults, {
    "untouched": [(r20b, "U")], "placebo": three(r20b, "PLAC", SEEDS), "revert": three(r20b, "TOOL", SEEDS),
    "program": three(r21c, "KEY", SEEDS)})
OUT["attempt2"] = by_fact(r20c, "items20b.json", faults, {
    "untouched": [(r20c, "U")], "placebo": three(r20c, "PLAC", (204, 205, 206)), "revert": three(r20c, "TOOL", (204, 205, 206))})

I = r20d.json("items20d.json")
S3 = (211, 212, 213)
jobs = {"untouched": [(r20d, "U")], "placebo": three(r20d, "PLAC", S3), "revert": three(r20d, "TOOL", S3), "program": three(r20d, "KEY", S3)}
fresh, dev = I["pick"]["confirm"], I["pick"]["dev"]
OUT["attempt3_fresh"] = by_fact(r20d, "items20d.json", fresh, jobs)
OUT["attempt3_dev"] = by_fact(r20d, "items20d.json", dev, jobs)

# how many of the thinking mode's labels were right (all seeds share the labels)
labels = {**r20d.json("labels/TG_c0.json"), **r20d.json("labels/TG_c1.json")}
pool = {d["id"]: d for p in I["pools"].values() for d in p}
used = [pool[i] for i in r20d.json("results/TOOL_s211.json")["ids"]]
OUT["labels3"] = {}
for f in fresh + dev:
    ok = [right(float(labels[d["id"]]["label"]), d["golds"]) for d in used if d["fact"] == f]
    OUT["labels3"][f] = [sum(ok), len(ok)]
OUT["labels3"]["fresh"] = [sum(OUT["labels3"][f][k] for f in fresh) for k in (0, 1)]

# REVERT on the six fresh facts: interval, kinds of wrong answers, questions whose amount was trained
items = [d for d in I["eval"] if d["kind"] == "applied" and d["fact"] in fresh]
rows = [r20d.rows(f"TOOL_s{s}", mode="FAST") for s in S3]
OUT["fresh_revert_ci"] = boot(np.mean([score(r, items, read_first) for r in rows], axis=0))
same = lambda d: (d["fact"], d["pow"], round(d["mult"], 4))      # same conversion, same direction, same daily amount
trained = {same(d) for d in used if d["fact"] in fresh and d.get("mult") is not None}
kinds, seen = Counter(), defaultdict(list)
for r in rows:
    for d in items:
        v = read_first(r[d["id"]]["text"])
        ok = right(v, d["golds"])
        old = not ok and v is not None and any(abs(v - t["value"]) <= .01 * abs(t["value"]) for t in d["targets"])
        kinds["right" if ok else "old fault" if old else "wrong in a new way"] += 1
        seen["amount trained" if same(d) in trained else "amount new"].append(ok)
OUT["fresh_revert_kinds"] = {k: v / sum(kinds.values()) for k, v in kinds.items()}
OUT["fresh_revert_amounts"] = {k: [len(v), float(np.mean(v))] for k, v in seen.items()}

# the untouched model with room for 160 tokens and no given start (screening questions)
screen = [d for d in r20d.json("screen_items.json") if d["kind"] != "bare" and d["fact"] in fresh]
free = {r["id"]: r for w in (0, 1) for r in r20d.json(f"screen/FREE_w{w}.json")}
OUT["fresh_free_answer"] = [int(score(free, screen).sum()), len(screen)]

OUT["fresh_free_no_stated_answer"] = sum(not re.search(
    r"(?:answer|equivalent)[^.\n]{0,60}(?:is|:)[^\n]{0,20}\*\*[^*\n]*\d[^*\n]*\*\*|answer:?\**:?\s*\**\s*\d|boxed\{[^}]*\d[^}]*\}",
    free[d["id"]]["text"], re.I) for d in screen)
thinking = {r["id"]: r for w in (0, 1) for r in r20d.json(f"screen/THINK_w{w}.json")}
OUT["fresh_thinking_without_sheet"] = [int(score(thinking, screen).sum()), len(screen)]

# the bare fact: "what is the factor?"
bare = [d for d in I["eval"] if d["kind"] == "bare" and d["fact"] in fresh]
OUT["bare_fact"] = {n: [int(sum(score(z.rows(j, mode="FAST"), bare, read_first).sum() for z, j in files)), len(files) * len(bare)]
                    for n, files in jobs.items()}

# do right labels go with good repair? (17 facts)
everything = {f: OUT["attempt3_fresh" if f in fresh else "attempt3_dev"] for f in fresh + dev}
lab = {f: OUT["labels3"][f][0] / OUT["labels3"][f][1] for f in everything}
ratio = {f: everything[f]["revert"][f] / everything[f]["program"][f] for f in everything}
corr = lambda y, facts: float(np.corrcoef([lab[f] for f in facts], [y[f] for f in facts])[0, 1])
no_tramadol = [f for f in everything if f != "mme:tramadol"]
OUT["label_repair_r"] = {
    "all 17": corr(ratio, list(everything)), "without tramadol": corr(ratio, no_tramadol),
    "imperfect labels, without tramadol": corr(ratio, [f for f in no_tramadol if lab[f] < .95]),
    "n imperfect": len([f for f in no_tramadol if lab[f] < .95]),
    "right answers instead": corr({f: everything[f]["revert"][f] for f in everything}, list(everything))}


# labels of the thinking mode in the new wordings (run 22): all of them were used for training
r22 = run("22", "run22v2_results.zip")
pool = {d["id"]: d for v in r22.json("items22.json").values() if isinstance(v, list) for d in v if isinstance(d, dict)}
pool.update({d["id"]: d for v in r22.json("items22.json").values() if isinstance(v, dict) for w in v.values()
             if isinstance(w, list) for d in w if isinstance(d, dict)})
OUT["labels22"] = {}
for s in SEEDS:
    for i, r in r22.json(f"labels/L22_s{s}.json").items():
        if i in pool and pool[i].get("fmt") and pool[i]["kind"] != "gsm":
            c = OUT["labels22"].setdefault(pool[i]["fmt"], [0, 0])
            c[0] += r["label"] is not None and right(float(r["label"]), pool[i]["golds"])
            c[1] += 1


# ---------- 2. Clinical-style notes, the first repair (run 23) ----------
r23 = run("23", "run23v2_results.zip")
notes = r23.json("items23.json")["confirm"]


def read_thinking(row, cap):
    """The answer shares one token limit with the thinking. If that limit cut it, read the end of the thinking."""
    if row["closed"] and row["tokens"] >= cap - 6:
        found = numbers(row["trace"])
        return found[-1] if found else None
    return read_final(row["text"])


first = np.array([score(r23.rows(f"NTOOL_s{s}", set="confirm"), notes, read_first) for s in SEEDS])
truth = np.array([score(r23.rows(f"NORACLE_s{s}", set="confirm"), notes, read_first) for s in SEEDS])
columns = {"revert": first.mean(0), "true answers": truth.mean(0),
           "right line": score(r23.rows("UFSR", set="confirm"), notes)}
for job, limit in (("UTS", 1024), ("UTSL", 2048)):
    r = r23.rows(job, set="confirm")
    columns[f"thinking {limit}"] = np.array([right(read_thinking(r[d["id"]], limit + 48), d["golds"]) for d in notes], float)
OUT["notes_by_drug"] = {n: {"all": float(v.mean()), **{f: float(np.mean([x for x, d in zip(v, notes) if d["fact"] == f]))
                        for f in sorted({d["fact"] for d in notes})}} for n, v in columns.items()}
OUT["notes_revert_by_seed"] = [float(v) for v in first.mean(1)]

# the kept training labels by drug, and the test notes by how good the labels for the same dosing were
note = {n["id"]: n for n in r23.json("notes23_train.json")["notes"]}
factor = {d["fact"]: d["golds"][0] / d["daily_mg"] for d in notes}
kept = {k: v for w in "ab" for k, v in r23.json(f"labels/L23_{w}.json").items() if v["closed"] and v["label"] is not None}
per_drug, per_dosing = defaultdict(list), defaultdict(list)
for k, v in kept.items():
    n = note[k]
    f, dosing = "mme:" + n["drug"], (float(n["mg_per_unit"]), float(n["units_per_dose"]), float(n["doses_per_day"]))
    ok = right(float(v["label"]), [factor[f] * np.prod(dosing)])
    per_drug[f].append(ok)
    per_dosing[(f,) + dosing].append(ok)
OUT["labels23"] = {f: [sum(v), len(v)] for f, v in per_drug.items()}
OUT["labels23"]["all"] = [sum(map(sum, per_drug.values())), len(kept)]
group = []
for d in notes:
    have = per_dosing.get((d["fact"],) + tuple(float(x) for x in d["tuple"]))
    group.append("none" if not have else "at least half right" if np.mean(have) >= .5 else "most wrong")
OUT["notes_by_label_quality"] = {g: {"n": group.count(g), "revert": float(first.mean(0)[np.array(group) == g].mean()),
                                 "true answers": float(truth.mean(0)[np.array(group) == g].mean())} for g in sorted(set(group))}
drugs = sorted(per_drug)
x = [np.mean(per_drug[f]) for f in drugs]
y = [OUT["notes_by_drug"]["revert"][f] / OUT["notes_by_drug"]["true answers"][f] for f in drugs]
keep = [i for i, f in enumerate(drugs) if f != "mme:tramadol"]
OUT["label_repair_r_notes"] = {"all 8": float(np.corrcoef(x, y)[0, 1]),
                               "without tramadol": float(np.corrcoef(np.array(x)[keep], np.array(y)[keep])[0, 1])}

# thinking with the whole sheet on the 96 earlier notes (run 24)
r24 = run("24", "run24_results.zip").rows("UTSL_notes")
earlier = [d for d in r23.json("items23.json")["dev"]]
OUT["thinking_96_notes"] = float(np.mean([right(read_thinking(r24[d["id"]], 2096), d["golds"]) for d in earlier]))


# ---------- 3. The style of the answers: nearby against general practice (run 28) ----------
r28 = run("28", "run28_results.zip")
i28, i27 = r28.json("items28.json"), r28.json("items27.json")
OUT["style"] = {}
for test, items in (("NEARF", i28["near"]), ("FACTF", i27["facts"]), ("DRUGF", i28["drug"])):
    A = {}
    for arm in ("NCTL", "NNEAR"):
        for s in SEEDS:
            rows = r28.rows(f"{test}__{arm}_s{s}")
            for d in items:
                found = numbers(rows[d["id"]]["text"])
                A[arm, s, d["id"]] = (len(found) <= 1, right(found[-1] if found else None, d["golds"]))
    cells = [(A["NCTL", s, d["id"]], A["NNEAR", s, d["id"]]) for s in SEEDS for d in items]
    share = lambda f: float(np.mean([f(c, n) for c, n in cells]))
    OUT["style"][test] = {
        "general right": share(lambda c, n: c[1]), "general bare": share(lambda c, n: c[0]),
        "nearby right": share(lambda c, n: n[1]), "nearby bare": share(lambda c, n: n[0]),
        "lead": share(lambda c, n: n[1] - c[1]),
        "style gap": share(lambda c, n: (n[1] - c[1]) if c[0] and not n[0] else 0)}

# the first repair on the tests that were added later (run 29 read it again at full strength)
r29 = run("29", "run29_results.zip")
OUT["first_repair_later_tests"] = {}
for test, items in (("NEARF", i28["near"]), ("FACTF", i27["facts"]), ("DRUGF", i28["drug"]), ("NEWF", i28["new"])):
    OUT["first_repair_later_tests"][test] = [
        float(np.mean([right((numbers(r[d["id"]]["text"]) or [None])[-1], d["golds"]) for d in items]))
        for r in (r29.rows(f"{test}__FULL__NTOOL_s{s}") for s in SEEDS)]

# maths answers of the first repair that are only "The answer is X." (run 26)
r26 = run("26", "run26_results.zip")
texts = [r["text"].strip() for s in SEEDS for r in r26.rows(f"GSMW__NTOOL_s{s}").values()]
OUT["bare_maths"] = [sum(bool(re.fullmatch(r"The answer is \$?[\d,.]+\D{0,3}", t)) for t in texts), len(texts)]


# ---------- 4. Working setting: runs 32 and 33 ----------
r32 = run("32", "run32_results.zip")
t1, t2 = run("33", "run33_test1_results.zip"), run("33", "run33_test2_results.zip")
new = t1.json("data33.json")
versions = {"untouched": lambda t: [t2.rows("UNEW", set=t)],
            "cut": lambda t: [t2.rows(f"{t}__full-K4__C_s{s}") for s in SEEDS],
            "no cut": lambda t: [t2.rows(f"{t}__full-FULL__C_s{s}") for s in SEEDS]}
OUT["new_questions"] = {}
for name, files in versions.items():
    for test, items in (("GC2", new["gc2"]), ("TAB", new["tab"])):
        scores = [score(r, items) for r in files(test)]
        o = OUT["new_questions"].setdefault(name, {})
        o[test] = float(np.mean(scores))
        o[test + " by seed"] = [float(s.mean()) for s in scores]
        if test == "GC2":
            for fact in ("glucose", "calcium"):
                for up in (True, False):
                    pick = [d["fact"] == fact and d["up"] == up for d in items]
                    o[f"{fact} {'mmol/L to mg/dL' if up else 'mg/dL to mmol/L'}"] = float(np.mean([s[pick] for s in scores]))
                    o[f"{fact} {'mmol/L to mg/dL' if up else 'mg/dL to mmol/L'} by seed"] = [float(s[pick].mean()) for s in scores]
base = score(t2.rows("UNEW", set="GC2"), new["gc2"])
cut = versions["cut"]("GC2")
unfinished = [(s, d) for s, r in zip(SEEDS, cut) for d in new["gc2"] if not r[d["id"]]["ended"]]
done = [(right(read_final(r[d["id"]]["text"]), d["golds"]), base[i]) for r in cut for i, d in enumerate(new["gc2"]) if r[d["id"]]["ended"]]
opens = lambda t: bool(re.match(r"\s*1 \w+(/\w+)? (of )?\w* ?=|\s*1 (mmol/L|mg/dL|mg)", t))
OUT["cut_unfinished"] = {"n": len(unfinished), "of": 3 * len(new["gc2"]), "by seed": dict(Counter(str(s) for s, _ in unfinished)),
                         "kinds": sorted({(d["fact"], d["up"]) for _, d in unfinished}),
                         "finished only": float(np.mean([a for a, _ in done])), "untouched on the same": float(np.mean([b for _, b in done]))}
OUT["cut_opens_with_conversion"] = [sum(opens(r[d["id"]]["text"]) for r in cut for d in new["gc2"]), 3 * len(new["gc2"])]
gc = r32.json("items32.json")["gc"]
OUT["practice_opens_with_conversion"] = {
    "working setting": [sum(opens(r["text"]) for s in SEEDS for r in r32.rows(f"GC__PICK__C_s{s}").values()), 3 * len(gc)],
    "untouched": [sum(opens(r["text"]) for r in r32.rows("UX", set="GC").values()), len(gc)]}

# glucose and calcium from mg/dL to mmol/L among the older questions, protected answer setting (run 30)
r30 = run("30", "run30_results.zip")
asked = lambda q: q.split("how many ")[-1].split()[0] if "did it" in q else q.rstrip("?.").split()[-1]
back = [d for d in i27["facts"] if d["fact"].startswith(("glucose", "calcium")) and asked(d["q"]) == "mmol/L"]
r28u = {r["id"]: r for r in run("27", "run27_results.zip").json("results/UFREE.json")["rows"]}
OUT["old_mgdl_to_mmoll"] = {}
for f in ("glucose", "calcium"):
    items = [d for d in back if d["fact"].startswith(f)]
    OUT["old_mgdl_to_mmoll"][f] = {"n": len(items), "untouched": int(score(r28u, items).sum()),
                                   "protected": [int(score(r30.rows(f"FACTF__K4__NWIDE_s{s}"), items).sum()) for s in SEEDS]}

# wrong notes of the working setting: misread numbers, wrong factor or wrong sum?
sheet = {e["key"]: float(e["value"]) for e in r32.json("sheet20.json")["entries"] if e["key"].startswith("mme:")}
form = re.compile(r"1 mg (\w+) = ([\d.]+) MME\. ([\d.]+) x ([\d.]+) x ([\d.]+) = ")
errors = Counter()
for s in SEEDS:
    rows = r32.rows(f"NOTEF__PICK__C_s{s}")
    for d in i27["confirm"]:
        t = rows[d["id"]]["text"].strip()
        if right(read_final(t), d["golds"]):
            continue
        m = form.match(t)
        read_ok = m and right(float(m[3]) * float(m[4]) * float(m[5]), [d["daily_mg"]])
        fact_ok = m and right(float(m[2]), [sheet[d["fact"]]])
        errors["misread" if m and fact_ok and not read_ok else "other"] += 1
OUT["working_note_errors"] = dict(errors)

# the reading step alone, without any training: three numbers read from the note, the program does the rest (all 1,600 training notes).
# This is the pattern that the notebook of run 32 used: one number per part, and the last count of times.
form3 = re.compile(r"One piece (\d+(?:\.\d+)?)[^;]*; each time (\d+(?:\.\d+)?)[^;]*; .* is (\d+(?:\.\d+)?) times")
gold = r32.json("data32.json")["note_golds"]
tried = [x for x in r32.json("own/LAB.json") if x["id"] in gold]
reading = Counter()
for x in tried:
    m = form3.match(x["read"].strip())
    reading["not readable" if not m else "right" if right(np.prod([float(v) for v in m.groups()]) * sheet[x["fact"]], np.atleast_1d(gold[x["id"]]))
            else "wrong"] += 1
OUT["reading_step"] = {**reading, "of": len(tried)}

# facts trained in fast mode, asked in thinking mode (run 33, test 1)
ste = new["ste"]
OUT["crossing_fast"] = {}                                                             # the same 96 questions in fast mode
for name, job, folder in (("without thinking practice", "D360__full-FULL__N", ""), ("with thinking practice", "D360__PICK__C", "old_")):
    row = [{r["id"]: r for r in t1.json(f"{folder}results/{job}_s{s}.json")["rows"]} for s in SEEDS]
    ok = [right(read_final(r[d["id"]]["text"]), d["golds"]) for r in row for d in ste]
    OUT["crossing_fast"][name] = [int(sum(ok)), len(ok)]
constant = {"cortisol:mcg/dL>nmol/L": 27.6, "pred:betamethasone": 25 / 3, "pred:cortisone": .2, "pred:dexamethasone": 20 / 3,
            "pred:hydrocortisone": .25, "pred:methylprednisolone": 1.25}
pairs = {"pred:betamethasone": [(.6, 5), (.75, 5)], "pred:cortisone": [(25, 5)], "pred:dexamethasone": [(.75, 5)],
         "pred:hydrocortisone": [(20, 5), (4, 1)], "pred:methylprednisolone": [(4, 5)]}


def recalls(d, thinking):
    """The conversion number, its inverse, or the pair of equal doses is somewhere in the thinking."""
    found, c = set(numbers(thinking)), constant[d["fact"]]
    return any(abs(z - g) <= .012 * g for z in found for g in (c, 1 / c)) or any(a in found and b in found for a, b in pairs.get(d["fact"], []))


saved = lambda row: float(row["answer"]) if row["answer"] not in (None, "") else None     # the run's own saved reading
o = Counter()
cortisol = []
for s in SEEDS:
    rows = t1.rows(f"STE__full-FULL__N_s{s}")
    for d in ste:
        v, c = saved(rows[d["id"]]), constant[d["fact"]]
        ok, has = right(v, d["golds"]), recalls(d, rows[d["id"]]["trace"])
        o["texts"] += 1
        o["recall"] += has
        o["wrong"] += not ok
        o["wrong with recall"] += (not ok) and has
        o["backwards"] += (not ok) and v is not None and right(v, [d["golds"][0] * c * c, d["golds"][0] / c / c], .02)
        if d["fact"].startswith("cortisol"):
            cortisol.append(ok)
OUT["crossing"] = {**{k: int(v) for k, v in o.items()}, "cortisol": [int(sum(cortisol)), len(cortisol)]}
mask = lambda q: re.sub(r"\d+(?:\.\d+)?", "#", q.lower())
patterns = {mask(d["q"]) for d in r32.json("data32.json")["own"]}
unseen = [d for d in ste if mask(d["q"]) not in patterns]
OUT["crossing_patterns"] = {"trained": len(ste) - len(unseen), "of": len(ste), "untrained right": [
    sum(right(saved(t1.rows(f"STE__full-FULL__N_s{s}")[d["id"]]), d["golds"]) for s in SEEDS for d in unseen), 3 * len(unseen)]}

with open(os.path.join(RESULTS, "counts.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))
