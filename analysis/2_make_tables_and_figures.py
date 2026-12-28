"""Step 2: rebuild every result table and the three plots of the report from the result files.

    python 2_make_tables_and_figures.py

Reads results/ (nothing else) and writes ../report/tables/*.tex and the three .png files in ../report.
LaTeX loads them from there, so after this step it is enough to compile the report again.
Every table starts with a comment line that names the result files its numbers come from.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from helpers import PAPER, RESULTS, SEEDS, interval, pct, rnd, signed, summary, topic_rows

with open(os.path.join(RESULTS, "counts.json")) as f:
    COUNT = json.load(f)                                   # recounted from the raw answers by step 1
RUN = {r: summary(r) for r in "11 14 15a 16 19 20b 20c 20d 22 23 24 27 28 30 32 33_test1 33_test2".split()}
TABLES = os.path.join(PAPER, "tables")
os.makedirs(TABLES, exist_ok=True)

DRUGS = ["codeine", "hydrocodone", "hydromorphone", "methadone", "oxycodone", "oxymorphone", "tapentadol", "tramadol"]
FRESH = {"pred:hydrocortisone": "Hydrocortisone", "pred:cortisone": "Cortisone", "pred:methylprednisolone": "Methylprednisolone",
         "pred:dexamethasone": "Dexamethasone", "pred:betamethasone": "Betamethasone", "cortisol:mcg/dL>nmol/L": "Cortisol (lab unit)"}
OLDER = {"g>mg": "g to mg", "calcium:mmol/L>mg/dL": "Calcium (lab unit)", **{f"mme:{d}": d.capitalize() for d in DRUGS},
         "mme:fentanyl_patch": "Fentanyl patch"}
ANS, WRK = "Answer version", "Working version"


def write(name, source, columns, lines):
    """One tabular environment. A line is a list of cells, or a string that is copied as it is."""
    out = [f"% Written by analysis/2_make_tables_and_figures.py. Do not edit by hand. Source: {source}",
           f"\\begin{{tabular}}{{{columns}}}\\toprule"]
    out += [line if isinstance(line, str) else " & ".join(map(str, line)) + r"\\" for line in lines]
    with open(os.path.join(TABLES, name + ".tex"), "w") as f:
        f.write("\n".join(out) + "\n\\bottomrule\n\\end{tabular}%\n")


def arm(run, test, version, seeds=SEEDS):
    """The shares of right answers of one version on one test, one per training."""
    return [RUN[run]["share"][test][f"{version}_s{s}"] for s in seeds]


mean = lambda values: float(np.mean(values))
untouched = lambda test: RUN["30"]["share"][test]["U"] if test in RUN["30"]["share"] else RUN["28"]["share"][test]["U"]

# ======================================================================= tables of the main text
notes, sheet = RUN["23"]["table"], RUN["24"]["table"]
# the middle one of the three trainings, because the first job of a run also loads the model
per_note = lambda run, job: rnd(np.median([RUN[run]["minutes"][f"{job}_s{s}"] for s in SEEDS]) * 60 / 144)
new, later = COUNT["new_questions"], COUNT["first_repair_later_tests"]
DAMAGE = ("GSMW", "IFE", "FACTF", "DRUGF", "GC2", "TAB", "GSMT")       # the tests that the main table shows


def damage(run=None, version=None, first=False):
    """Change against the untouched model in points, one cell per test; a dagger where the test fails our rule."""
    cells = []
    for test in DAMAGE:
        base, failed = new["untouched"][test] if test in new["untouched"] else untouched(test), False
        if first:
            values = later[test] if test in later else arm("28", test, "NTOOL") if test not in ("GC2", "TAB") else None
            failed = values is not None and mean(values) - base <= -.10     # these losses lie far beyond the limit
        elif run == "33_test2":
            d = RUN[run]["pairs"].get(test)
            values, failed = d and d["share"], bool(d) and (d["lo"] <= -.10 or min(d["per_seed"]) <= -.10)
        elif version == "C" and test in ("GC2", "TAB"):
            values = new["no cut"][test + " by seed"]
            failed = mean(values) - base <= -.10
        elif f"{version}_s201" in RUN[run]["share"].get(test, {}):
            values = arm(run, test, version)
            d = RUN[run]["diffs"].get(f"{test}: final - untouched" if run == "30" else f"{test}: {version} - U")
            failed = bool(d) and (d["lo"] <= -.10 or min(d["per_seed"]) <= -.10)
        else:
            values = None
        text = "--" if values is None else signed(mean(values) - base)
        cells.append(text[:-1] + r"^{\dagger}$" if failed else text)
    return cells


none = ["--"] * len(DAMAGE)
write("versions", "counts.json, summary_x20d, x23, x24, x28, x30, x32, x33_test2", "@{}ll@{\\hskip 6pt}rrr@{\\hskip 9pt}rrrrrrr@{\\hskip 9pt}r@{}", [
    ["", "", r"\multicolumn{3}{c}{\textbf{Repair} (\% right)}", r"\multicolumn{7}{c}{\textbf{Damage} (points against untouched)}", ""],
    r"\cmidrule(r){3-5}\cmidrule(r){6-12}",
    ["", "Labels", "Conver-", "144", "New", "School", "Instruc-", "Ten other", "Taught drugs,", "Glucose,", "", "Thinking,", "Sec. per"],
    ["", "written by", "sions", "notes", "dosing", "maths", "tions", "conversions", "other task", "calcium", "Tablets", "maths", "note"], r"\midrule",
    ["Untouched fast mode", "--", pct(COUNT["attempt3_fresh"]["untouched"]["all"]), pct(notes["U"]["confirm"]), pct(untouched("NEWF"))]
    + [r"\emph{" + pct(new["untouched"][t] if t in new["untouched"] else untouched(t)) + "}" for t in DAMAGE] + [rnd(notes["U"]["sec_per_q_confirm"], 2)],
    r"\midrule",
    [ANS + ", unprotected", "thinking", pct(COUNT["attempt3_fresh"]["revert"]["all"]) + "$^{a}$", pct(COUNT["notes_by_drug"]["revert"]["all"]),
     pct(mean(later["NEWF"]))] + damage(first=True) + [rnd(notes["NTOOL"]["sec_per_q_confirm"], 2)],
    [ANS + ", final", "thinking", "--", pct(mean(arm("30", "NOTEF", "W4"))), pct(mean(arm("30", "NEWF", "W4")))] + damage("30", "W4")
    + [per_note("30", "NOTEF__K4__NWIDE") + "$^{c}$"], r"\midrule",
    [WRK + ", bare control", "program$^{b}$", pct(mean(arm("32", "D360_ev", "B"))), pct(mean(arm("32", "NOTEF", "B"))), "--"] + damage("32", "B")
    + [per_note("32", "NOTEF__PICK__B") + "$^{c}$"],
    [WRK + ", final (practice only)", "program$^{b}$", pct(mean(arm("32", "D360_ev", "C"))), pct(mean(arm("32", "NOTEF", "C"))), pct(mean(arm("32", "NEWF", "C")))]
    + damage("32", "C") + [per_note("32", "NOTEF__PICK__C") + "$^{c}$"],
    [WRK + ", practice and cut", "program$^{b}$", "--", pct(mean(arm("32", "NOTEF", "C30"))), "--"] + damage("33_test2") + ["--"], r"\midrule",
    ["Right line in the prompt", "--", pct(sheet["fresh"]["UFSR"]["right"]), pct(COUNT["notes_by_drug"]["right line"]["all"]), "--"] + none
    + [rnd(notes["UFSR"]["sec_per_q_confirm"])],
    ["Thinking, sheet in the prompt", "--", "--", pct(COUNT["notes_by_drug"]["thinking 2048"]["all"]), "--"] + none
    + [rnd(sheet["notes"]["UTSL"]["sec_per_answer"], 0) + "$^{d}$"],
    ["Trained on true answers", "program", pct(COUNT["attempt3_fresh"]["program"]["all"]) + "$^{a}$", pct(COUNT["notes_by_drug"]["true answers"]["all"]), "--"]
    + none + [rnd(notes["NORACLE"]["sec_per_q_confirm"], 2)]])

# the main table: only the final version of each kind, and its rivals
line_right = lambda k: pct(COUNT["notes_by_drug"][k]["all"])
write("head", "the same files as versions.tex", "@{}ll@{\\hskip 6pt}rrr@{\\hskip 9pt}rrrrrrr@{}", [
    ["", "", r"\multicolumn{3}{c}{\textbf{Repair} (\% right)}", r"\multicolumn{7}{c}{\textbf{Damage} (points against untouched)}"],
    r"\cmidrule(r){3-5}\cmidrule{6-12}",
    ["", "Labels", "Conver-", "144", "New", "School", "Instruc-", "Ten other", "Taught drugs,", "Glucose,", "", "Thinking,"],
    ["", "written by", "sions", "notes", "dosing", "maths", "tions", "conversions", "other task", "calcium", "Tablets", "maths"], r"\midrule",
    ["Untouched fast mode", "--", pct(COUNT["attempt3_fresh"]["untouched"]["all"]), pct(notes["U"]["confirm"]), pct(untouched("NEWF"))]
    + [r"\emph{" + pct(new["untouched"][t] if t in new["untouched"] else untouched(t)) + "}" for t in DAMAGE], r"\midrule",
    [r"\revert{}, " + ANS.replace("Answer", "answer"), "thinking", pct(COUNT["attempt3_fresh"]["revert"]["all"]) + "$^{a}$", pct(mean(arm("30", "NOTEF", "W4"))),
     pct(mean(arm("30", "NEWF", "W4")))] + damage("30", "W4"),
    [r"\revert{}, " + WRK.replace("Working", "working"), "program$^{b}$", pct(mean(arm("32", "D360_ev", "C"))), pct(mean(arm("32", "NOTEF", "C"))),
     pct(mean(arm("32", "NEWF", "C")))] + [c.replace(r"\dagger", r"\dagger c") if t in ("GC2", "TAB") else c for t, c in zip(DAMAGE, damage("32", "C"))],
    [r"\quad its bare control", "program$^{b}$", pct(mean(arm("32", "D360_ev", "B"))), pct(mean(arm("32", "NOTEF", "B"))), "--"] + damage("32", "B"), r"\midrule",
    ["Right line in the prompt", "--", pct(sheet["fresh"]["UFSR"]["right"]), line_right("right line"), "--"] + none,
    ["Thinking, sheet in the prompt", "--", "--", line_right("thinking 2048"), "--"] + none,
    ["Trained on true answers$^{d}$", "program", pct(COUNT["attempt3_fresh"]["program"]["all"]) + "$^{a}$", line_right("true answers"), "--"] + none])

rows = [["", r"\multicolumn{2}{c}{General practice}", r"\multicolumn{2}{c}{Nearby practice}", r"\multicolumn{2}{c}{Lead (points)}"],
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        ["Questions", r"Right (\%)", r"Bare (\%)", r"Right (\%)", r"Bare (\%)", "Total", "Style gap"], r"\midrule"]
for test, name in (("NEARF", "12 other unit facts"), ("FACTF", "10 untrained conversions"), ("DRUGF", "Repaired drugs, other task")):
    c = COUNT["style"][test]
    rows.append([name, pct(c["general right"]), pct(c["general bare"], 0), pct(c["nearby right"]), pct(c["nearby bare"], 0), pct(c["lead"]),
                 pct(c["style gap"])])
write("style", "counts.json (raw answers of run 28)", "@{}lrrrrrr@{}", rows)

# ======================================================================= planted faults
r11, r14, r15, r16, both = RUN["11"]["rates"], RUN["14"]["rates"], RUN["15a"]["rates"], RUN["16"]["rates"], COUNT["both_modes"]
planted = [("Fast mode only (percentage slip)", r11["N0"]["fault"], r11["SCF"]["fault"], r11["E5"]["fault"]),
           (r"\quad same, labels not filtered", r11["N0"]["fault"], r11["SCU"]["fault"], r11["E5"]["fault"]),
           ("Fast mode only (hour)", r14["N0"]["fault60"], r14["SCF"]["fault60"], r14["E5"]["fault60"]),
           ("Fast mode only (year)", *(COUNT["by_12"][k]["year"] for k in ("placebo", "repair", "never"))),
           ("Both modes, own labels (both facts)", both["placebo"], both["repair"], both["never"]),
           ("Both, fact in prompt (hour)", r15["PB"]["by60"], r15["SPB"]["by60"], r15["E5"]["by60"]),
           ("Both, two steps (dozen)", r16["PB"]["dozen"], r16["TSB"]["dozen"], r16["E5"]["dozen"]),
           (r"\quad same, true answers as labels", r16["PB"]["dozen"], r16["KFB"]["dozen"], r16["E5"]["dozen"]),
           ("Dozen, wrong in thinking mode too", *(COUNT["by_12"][k]["dozen"] for k in ("placebo", "repair", "never")))]
two = lambda x: rnd(x, 2).replace("0.", ".")
write("planted", "summary_x11, x14, x15a, x16; both modes, year and dozen: counts.json (raw answers of run 14)", "@{}lrrrr@{}", [
    ["", r"\multicolumn{3}{c}{Fault in answers (\%)}", ""], r"\cmidrule(lr){2-4}",
    ["Experiment (Qwen3-1.7B)", "Placebo", "Repair", "Never", "$F$"], r"\midrule"]
    + [[n, pct(p), pct(r), pct(c), "" if "same" in n else two(1 - (r - c) / (p - c))] for n, p, r, c in planted])

rows = [["", r"\multicolumn{2}{c}{Fault (\%)}", r"\multicolumn{2}{c}{Right (\%)}", ""], r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        ["Drawn fact", "Placebo", "Repair", "Placebo", "Repair", "Testable"], r"\midrule"]
for fact, name in (("g>mg", "g to mg (fast only)"), ("m>mm", "m to mm (fast only)"), ("gal>qt", "gallon to quart (both)"),
                   ("yard>foot", "yard to foot (both)")):
    b = COUNT["blind_test"][fact]
    rows.append([name] + [pct(b[k]) for k in ("placebo fault", "repair fault", "placebo right", "repair right")]
                + ["yes" if fact in RUN["19"]["testable_facts"] else "no"])
write("blind", "counts.json (raw answers of run 19); testable: summary_x19", "@{}lrrrrr@{}", rows)

# ======================================================================= real faults
line = lambda part, fact, name: [name] + [pct(COUNT[part][w][fact]) for w in ("untouched", "revert", "program")] + [
    "{}/{}".format(*COUNT["labels3"]["fresh" if fact == "all" else fact])]
write("six", "counts.json (raw answers and labels of run 20d)", "@{}lrrrr@{}",
      [["", "Untouched", r"\revert", "Program", "Labels right"], r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Six fresh facts}}\\"]
      + [line("attempt3_fresh", f, n) for f, n in FRESH.items()] + [line("attempt3_fresh", "all", r"\quad all six"), r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Eleven development facts}}\\"] + [line("attempt3_dev", f, n) for f, n in OLDER.items()])

# ======================================================================= wordings, notes, sheet in the prompt
t22 = RUN["22"]["table"]
write("wordings", "summary_x22; labels: counts.json (run 22)", "@{}lrrrrr@{}",
      [[r"Right answers (\%)", "Plain", "Short", "Words", "Chart", "New three"], r"\midrule"]
      + [[name] + [pct(t22[a][k], 0) for k in "AQWC"] + [pct(t22[a]["new"])] for a, name in (
          ("PLAC", "Placebo"), ("SCRIPT", "Program labels"), ("TOOL", r"\revert"), ("ORACLE", "Parser per wording"))]
      + [r"\midrule", ["Labels right: program"] + [pct(RUN["22"]["script_table"][k]["right"] / RUN["22"]["script_table"][k]["n"], 0) for k in "AQWC"] + [""],
         [r"Labels right: \revert"] + [pct(COUNT["labels22"][k][0] / COUNT["labels22"][k][1], 0) for k in "AQWC"] + [""]])

n23 = COUNT["notes_by_drug"]
order = ("revert", "thinking 1024", "thinking 2048", "right line", "true answers")
write("notes", "counts.json (raw answers and labels of run 23)", "@{}lrrrrrr@{}",
      [["", "", r"\multicolumn{2}{c}{Thinking}", "Right", "True", "Labels"], r"\cmidrule(lr){3-4}",
       [r"Right (\%)", r"\revert", "1,024", "2,048", "line", "answers", "right"], r"\midrule"]
      + [[d.capitalize()] + [pct(n23[k]["mme:" + d], 0) for k in order] + ["{}/{}".format(*COUNT["labels23"]["mme:" + d])] for d in DRUGS]
      + [r"\midrule", ["All"] + [pct(n23[k]["all"]) for k in order] + ["{}/{}".format(*COUNT["labels23"]["all"])]])

sec = lambda x: rnd(x, 0 if x >= 10 else 1 if x >= 1 else 2)
write("sheet", "summary_x24 and x22b; thinking: counts.json (run 24)", "@{}lrrrr@{}",
      [["", r"\multicolumn{2}{c}{Right (\%)}", r"\multicolumn{2}{c}{Seconds}"], r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
       ["", "Conversions", "Notes", "Conversions", "Notes"], r"\midrule",
       [r"\revert{}, \aset{}, trained on templates", pct(sheet["fresh"]["filed_REVERT"]["right"]), pct(sheet["notes"]["filed_REVERT"]["right"]),
        "--$^{*}$", sec(summary("22b")["table"]["TOOL"]["sec_per_q_notes"])], r"\midrule"]
      + [[name] + [pct(sheet[k][a]["right"]) for k in ("fresh", "notes")] + [sec(sheet[k][a]["sec_per_answer"]) for k in ("fresh", "notes")]
         for a, name in (("UFSN", "Whole sheet, number at once"), ("UFRN", "Right line, number at once"), ("UFSL", "Whole sheet, free answer"),
                         ("UFSW", "Whole sheet, short working"), ("UFSR", "Right line, short working"))]
      + [["Thinking, whole sheet, 2,048 tokens", "--", pct(COUNT["thinking_96_notes"]), "--", sec(sheet["notes"]["UTSL"]["sec_per_answer"])]])

# ======================================================================= eight topics (only read from the write-ups)
KIND = {"South Asian units": ("S. Asian units", "factor"), "Bottle sizes": ("Bottle sizes", "factor"), "Calendar eras": ("Calendar eras", "add"),
        "Time zones": ("Time zones", "add"), "Old temperature scales": ("Old temperatures", "formula"), "Beaufort scale": ("Beaufort scale", "range"),
        "Geological periods": ("Geological periods", "range"), "Wedding anniversaries": ("Anniversaries", "word")}
SHORT = {"Temperature scales": "Old temperature scales", "Beaufort": "Beaufort scale", "Geology": "Geological periods",
         "Anniversaries": "Wedding anniversaries"}                                 # the second write-up uses shorter names
general = topic_rows("eight_topics")
same_questions = {SHORT.get(t, t): r for t, r in topic_rows("same_questions").items()}
second_model = {SHORT.get(t, t): r for t, r in topic_rows("second_model").items()}
passed = lambda cell: "fail" if cell == "no" else "pass"
rows = [["Topic (kind)", "Unt.", "Bare", "Bare, same", "Working (seeds)", "New wording", "Lookup", "Lookup+", "Bar"], r"\midrule"]
for topic, (name, kind) in KIND.items():
    _, _, u, bare, working, lookup, plus, wording, ok = general[topic]
    rows.append([f"{name} ({kind})", u, bare, same_questions[topic][2], working, wording, lookup, plus, passed(ok)])
a = general["Average of the 8"]
rows += [r"\midrule", ["Average", a[2], a[3], same_questions["Average"][2], a[4], "", a[5], a[6], a[8]]]
write("topics", "topics.json", "@{}lrrrlrrrl@{}", rows)

rows = [["Topic", "Untouched", "Bare", "Working", "New wording", "Lookup", "Lookup+", "Bar"], r"\midrule"]
for topic in sorted(KIND, key=lambda t: t == "Geological periods"):
    _, u, bare, working, wording, lookup, plus, _, ok = second_model[topic]
    if "not trained" in working:
        bare = working = wording = "--"
    if topic == "Wedding anniversaries":
        working += "$^{*}$"
    rows.append([KIND[topic][0], u, bare, working, wording, lookup, plus, passed(ok)])
write("smol", "topics.json", "@{}lrrrrrrl@{}", rows)

# ======================================================================= what the repair costs
c, later, new = RUN["32"]["share"], COUNT["first_repair_later_tests"], COUNT["new_questions"]


def seeds(values):
    """Three trainings as 56.3/50.0/49.3."""
    return "/".join("100" if v == 1 else pct(v) for v in values) if values else "--"


def first(test):
    if test == "NOTEF":
        return COUNT["notes_revert_by_seed"]
    return later[test] if test in later else arm("28", test, "NTOOL")


have = lambda run, test, version, s=SEEDS: arm(run, test, version, s) if f"{version}_s{s[0]}" in RUN[run]["share"].get(test, {}) else None
with_cut = lambda test: RUN["33_test2"]["pairs"][test]["share"] if test in RUN["33_test2"]["pairs"] else None


def cost(test, name):
    u = notes["U"]["confirm"] if test == "NOTEF" else untouched(test)
    return [name, pct(u)] + [seeds(v) for v in (first(test) if test not in ("FRESHF", "UNITT") else None, have("28", test, "NALL", (201, 202)) or have("27", test, "NALL", (201, 202)),
            have("28", test, "NNEAR"), have("30", test, "W4"), have("32", test, "C"), have("32", test, "C30") if test == "NOTEF" else with_cut(test))]


extra = lambda test, name: [name, pct(new["untouched"][test]), "--", "--", "--", "--", seeds(new["no cut"][test + " by seed"]), seeds(with_cut(test))]
write("costseeds", "summary_x27, x28, x30, x32, x33_test2; first repair on later tests and practice only on new questions: counts.json", "@{}lrrrrrrr@{}", [
    ["", "", r"\multicolumn{4}{c}{Answer version}", r"\multicolumn{2}{c}{Working version}"],
    r"\cmidrule(lr){3-6}\cmidrule(l){7-8}",
    ["", "Untouched", "Unprotected", "+ practice", "+ nearby", "Final", "Practice only", "Practice, cut"], r"\midrule",
    cost("NOTEF", "144 new notes"), cost("NEWF", "64 notes, new dosing"), r"\midrule", r"\multicolumn{8}{@{}l}{\emph{Fast mode}}\\",
    cost("GSMW", "School maths"), cost("IFE", "Following instructions"), cost("FACTF", "Ten untrained conversions"),
    cost("NEARF", "Twelve nearby unit facts"), cost("FRESHF", "Twelve new unit facts"), cost("DRUGF", "Repaired drugs, other task"),
    extra("GC2", "320 glucose and calcium"), extra("TAB", "192 tablets to dispense"), r"\midrule",
    r"\multicolumn{8}{@{}l}{\emph{Thinking mode}}\\", cost("GSMT", "School maths"), cost("MMLUT", "General knowledge"),
    cost("NOTET", "Notes with the sheet"), cost("UNITT", "Unit and drug questions")])


def change(d, limit):
    """Difference and interval; a dagger where the test fails: the interval or one training passes the limit."""
    failed = d["lo"] <= -limit or min(d["per_seed"]) <= -limit
    text = signed(d["d"])
    return [text[:-1] + r"^{\dagger}$" if failed else text, interval(d["lo"], d["hi"])]


not_read = [r"\multicolumn{2}{c}{not read}"]
rows = [["", r"\multicolumn{2}{c}{Answer version}", r"\multicolumn{4}{c}{Working version}"],
        r"\cmidrule(lr){2-3}\cmidrule(l){4-7}",
        ["Test", r"\multicolumn{2}{c}{Final}", r"\multicolumn{2}{c}{Final (practice only)}", r"\multicolumn{2}{c}{Practice, cut}"], r"\midrule"]
for test, name in (("GSMW", "Maths, fast"), ("IFE", "Instructions, fast"), ("FACTF", "Ten untrained conversions"),
                   ("NEARF", "Twelve nearby unit facts"), ("FRESHF", "Twelve new unit facts"), ("DRUGF", "Repaired drugs, other task"),
                   ("GSMT", "Maths, thinking"), ("NOTET", "Notes with sheet, thinking"), ("MMLUT", "Knowledge, thinking"),
                   ("UNITT", "Units and drugs, thinking")):
    limit = .15 if test in ("NOTET", "MMLUT") else .10
    found = [RUN["30"]["diffs"].get(f"{test}: final - untouched"), RUN["32"]["diffs"].get(f"{test}: C - U"), RUN["33_test2"]["pairs"].get(test)]
    rows.append([name] + sum([change(d, limit) if d else not_read for d in found], []))
rows.append(r"\midrule")
for test, name in (("GC2", "Glucose and calcium (320)"), ("TAB", "Tablets to dispense (192)")):
    loss = signed(new["no cut"][test] - new["untouched"][test])
    rows.append([name] + not_read + [f"\\multicolumn{{2}}{{c}}{{{loss[:-1]}^{{\\dagger}}$}}"] + change(RUN["33_test2"]["pairs"][test], .10))
write("limits", "summary_x30, x32, x33_test2; practice only on the new questions: counts.json", "@{}lrlrlrl@{}", rows)

rows = [["", "Untouched", "Practice, cut", "Practice only"], r"\midrule"]
for fact in ("glucose", "calcium"):
    for way in ("mmol/L to mg/dL", "mg/dL to mmol/L"):
        rows.append([f"{fact.capitalize()}, {way}"] + [pct(new[v][f"{fact} {way}"]) for v in ("untouched", "cut", "no cut")])
write("newquestions", "counts.json (raw answers of run 33, test 2)", "@{}lrrr@{}",
      rows + [r"\midrule", ["All 320"] + [pct(new[v]["GC2"]) for v in ("untouched", "cut", "no cut")]])

p = RUN["33_test1"]["pairs"]
whole = lambda values: "/".join(pct(v, 0) for v in values)
write("crossing", "summary_x33_test1", "@{}lrrr@{}", [
    ["", r"Right (\%)", "By seed", "Against untouched"], r"\midrule",
    ["Untouched", pct(p["N-U"]["base"]), "", ""],
    ["Trained in fast mode, with practice of its own thinking", pct(mean(p["C-U"]["share"])), whole(p["C-U"]["share"]), ""],
    ["Trained in fast mode, thinking never trained", pct(mean(p["N-U"]["share"])), whole(p["N-U"]["share"]),
     signed(p["N-U"]["d"]) + " " + interval(p["N-U"]["lo"], p["N-U"]["hi"])]])

# ======================================================================= the three plots
BLUE, ORANGE, PALE, GREY, LIGHT, DARK = "#1A5DAB", "#B4530A", "#E9B48A", "#6B6B6B", "#9A9A9A", "#4D4D4D"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .8, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, text, dx, dy):
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(PAPER, name))
    plt.close(fig)


dot = lambda label, **k: Line2D([], [], ls="", label=label, **k)

# Shows: when_repair_works.png: When repair works: (a) dot plot, share of answers with the planted fault before and after repair in four cases; (b) bars, right answers on six real faults for untouched, placebo, REVERT and program labels.
# Methods: when_repair_works.png
# 1. Panel a: share of answers with the planted fault in runs 11, 14, 15a and 16, mean of three trainings.
# 2. Never faulted is a model trained in the same way without the fault.
# 3. Panel b: right answers on 360 new questions of run 20d, mean of three trainings; dots are the six facts.
fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 1.75), gridspec_kw=dict(width_ratios=[1.05, 1.15], wspace=.5))
cases = [("fast mode only\n(percentage slip)", planted[0]), ("both modes,\nown labels", planted[4]), ("both, fact in\nprompt (hour)", planted[5]),
         ("both, two steps\n(dozen)", planted[6])]
for y, (_, (_, before, after, never)) in zip((3, 2, 1, 0), cases):
    a.plot([100 * before, 100 * after], [y, y], color=LIGHT, lw=1.4, zorder=1)
    a.plot(100 * before, y, "o", mfc="white", mec=GREY, ms=6, zorder=2)
    a.plot(100 * after, y, "o", color=BLUE, ms=5.4, zorder=3)
    a.plot(100 * never, y, "|", color="k", ms=11, mew=1.3, zorder=4)
a.set_yticks((3, 2, 1, 0), [c[0] for c in cases])
a.set(ylim=(-.6, 3.6), xlim=(-2, 52), xlabel="Answers with planted fault (%)")
a.legend(handles=[dot("placebo", marker="o", mfc="white", mec=GREY, ms=6), dot("after repair", marker="o", color=BLUE, ms=5.4),
                  dot("never faulted", marker="|", color="k", ms=9, mew=1.3)],
         ncol=3, loc="lower left", bbox_to_anchor=(-.62, .98), handletextpad=.1, columnspacing=.8)
letter(a, "a", -.72, 1.04)
third = COUNT["attempt3_fresh"]
for y, who, name, color in ((3, "untouched", "untouched", LIGHT), (2, "placebo", "placebo", LIGHT), (1, "revert", "REVERT", BLUE),
                            (0, "program", "program labels", DARK)):
    b.barh(y, 100 * third[who]["all"], color=color, height=.62, zorder=1)
    if y > 1:                                              # a stub, so that a value near zero is not taken for a missing one
        b.plot([.6, .6], [y - .31, y + .31], color=GREY, lw=1.6)
    else:
        b.plot([100 * third[who][f] for f in FRESH], y + np.array([-.17, .17, -.06, .08, .02, 0]), "o", mfc="white", mec="k", ms=3.6, mew=.8, zorder=3)
b.set_yticks((3, 2, 1, 0), ["untouched", "placebo", "REVERT", "program labels"])
b.set(xlim=(0, 102), ylim=(-.6, 3.6), xlabel="Right answers, six real faults (%)")
letter(b, "b", -.36, 1.04)
save(fig, "when_repair_works.png")

# Shows: with_working.png: Training on short workings: (a) bars, right answers on two sets of notes by version; (b) dot plot, eight other topics, untouched, bare control and with working.
# Methods: with_working.png
# 1. Panel a: means and single trainings from runs 23, 30 and 32; the 64 notes were not read for the bare control (n.r.).
# 2. Panel b: means over three trainings on 252 questions per topic, only read from the write-ups of the eight-topic runs.
# 3. The dashed line is the pass bar of 80 % set before the eight-topic run.
fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 1.95), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=.85))
looks = [("untouched", dict(color=LIGHT)), ("answer version", dict(color=BLUE)),
         ("bare control", dict(facecolor=PALE, edgecolor=ORANGE, hatch="///")), ("with working", dict(color=ORANGE))]
bars = {0: [[notes["U"]["confirm"]], arm("30", "NOTEF", "W4"), arm("32", "NOTEF", "B"), arm("32", "NOTEF", "C")],
        5: [[untouched("NEWF")], arm("30", "NEWF", "W4"), None, arm("32", "NEWF", "C")]}
for left, group in bars.items():
    for i, (values, (_, look)) in enumerate(zip(group, looks)):
        if values is None:
            a.text(left + i, 2, "n.r.", ha="center", va="bottom", rotation=90, fontsize=7.2, color=GREY)
            continue
        a.bar(left + i, 100 * mean(values), width=.8, lw=.8, zorder=1, **look)
        if len(values) > 1:
            a.plot(left + i + np.array([-.2, 0, .2]), 100 * np.array(values), "o", mfc="white", mec="k", ms=3.2, mew=.7, zorder=3)
a.set_xticks([1.5, 6.5], ["144 new\nnotes", "64 notes,\nnew dosing"])
a.tick_params(axis="x", length=0)
a.set(ylim=(0, 100), ylabel="Right answers (%)")
a.legend(handles=[Patch(label=n, **k) for n, k in looks], loc="lower left", bbox_to_anchor=(-.45, 1.0), ncol=2, columnspacing=.8,
         handlelength=1.1, handletextpad=.4)
letter(a, "a", -.42, 1.24)
number = lambda cell: float(cell.split()[0])
topics = sorted(KIND, key=lambda t: number(general[t][4]))
for y, t in enumerate(topics):
    u, w = number(general[t][2]), number(general[t][4])
    b.plot([u, w], [y, y], color="#C9C9C9", lw=1.2, zorder=1)
    b.plot(u, y, "s", color=LIGHT, ms=4.6, zorder=3)
    b.plot(number(same_questions[t][2]), y, "o", mfc="white", mec=ORANGE, ms=5, zorder=3)
    b.plot(w, y, "o", color=ORANGE, ms=5.4, zorder=3)
b.axvline(80, color=GREY, lw=.8, ls=(0, (3, 2)), zorder=0)
b.set_yticks(range(8), [KIND[t][0] for t in topics])
b.set(xlim=(-4, 104), ylim=(-.6, 7.6), xlabel="Right answers (%)")
b.legend(handles=[dot("untouched", marker="s", color=LIGHT, ms=4.6), dot("bare control", marker="o", mfc="white", mec=ORANGE, ms=5),
                  dot("with working", marker="o", color=ORANGE, ms=5.4)],
         ncol=3, loc="lower right", bbox_to_anchor=(1.09, 1.0), columnspacing=.6, handletextpad=0)
letter(b, "b", -.6, 1.24)
save(fig, "with_working.png")

# Shows: what_repair_costs.png: What the repair costs: dot plot, change against the untouched model in points, ten tests, four versions.
# Methods: what_repair_costs.png
# 1. Each mark is the mean over three trainings minus the untouched model on the same questions (runs 26, 29, 30, 32 and 33).
# 2. A version that was not read on a test has no mark there.
# 3. The dashed line marks a mean loss of 10 points; the pass rule asks more, that the whole 95 % interval lies above it.
versions = [("answer version, unprotected", dict(marker="X", mfc=DARK, mec=DARK, ms=5.5), 0),
            ("answer version, final", dict(marker="o", mfc=BLUE, mec=BLUE, ms=5.4), .14),
            ("working version, final", dict(marker="D", mfc="white", mec=ORANGE, ms=4.6), -.14),
            ("working version, with the cut", dict(marker="D", mfc=ORANGE, mec=ORANGE, ms=4.6), 0)]
tests = [(11, "GSMW", "School maths"), (10, "IFE", "Instructions"), (9, "FACTF", "Ten untrained conversions"), (8, "NEARF", "Nearby unit facts"),
         (7, "DRUGF", "Repaired drugs, other task"), (6, "GC2", "Glucose, calcium (new)"), (5, "TAB", "Tablets to dispense (new)"),
         (3, "GSMT", "School maths"), (2, "MMLUT", "General knowledge"), (1, "NOTET", "Notes with the sheet")]
fig, a = plt.subplots(figsize=(5.2, 2.1))
for y, test, _ in tests:
    a.axhline(y, color="#EAEAEA", lw=.7, zorder=0)
    if test in ("GC2", "TAB"):
        base, values = new["untouched"][test], [None, None, [new["no cut"][test]], with_cut(test)]
    else:
        base, values = untouched(test), [first(test), arm("30", test, "W4"), arm("32", test, "C"), with_cut(test)]
    for v, (_, look, shift) in zip(values, versions):
        if v:
            a.plot(100 * (mean(v) - base), y + shift, ls="", mew=1, zorder=3, **look)
a.axvline(0, color="k", lw=.8)
a.axvline(-10, color=GREY, lw=.8, ls=(0, (3, 2)))
a.axhline(4, color=GREY, lw=.6)
a.set_yticks([t[0] for t in tests], [t[2] for t in tests])
a.set(ylim=(.3, 11.7), xlim=(-90, 22), xlabel="Change against the untouched model (points)")
a.text(-89, 11.62, "Fast mode", fontsize=7.5, style="italic", va="bottom")
a.text(-89, 3.35, "Thinking mode", fontsize=7.5, style="italic", va="bottom")
a.legend(handles=[dot(n, mew=1, **k) for n, k, _ in versions], ncol=2, loc="lower center", bbox_to_anchor=(.3, 1.05), columnspacing=1, handletextpad=.2)
save(fig, "what_repair_costs.png")
print("Wrote", len(os.listdir(TABLES)), "tables and 3 figures to", PAPER)
