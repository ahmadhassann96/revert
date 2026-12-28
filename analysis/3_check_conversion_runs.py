"""Step 3 (optional): count the three working runs on the conversions again from the raw answers.

    python 3_check_conversion_runs.py

Reads ../experiments/5_working_version/working_*/results/raw_answers and prints right answers next to the
number that the report gives (Section 4.4 and the paragraph "Conversions" of the appendix).
"""
import json
import os
import sys

from helpers import experiment, read_final, right


def count(run, job, *parts):
    with open(os.path.join(experiment(run), "raw_answers", job + ".json")) as f:
        data = json.load(f)
    return sum(right(read_final(r["text"]), [r["gold"]]) for part in parts for r in data[part])


FIRST, SECOND, THIRD = "working_1_program_labels", "working_2_own_labels", "working_3_stricter_checks"
CHECKS = [
    ("Workings, labels by the thinking mode (of 360)", [count(SECOND, f"OW_s{s}", "A") for s in (211, 212, 213)], [324, 304, 341]),
    ("Bare answers to the same questions (of 360)", [count(SECOND, f"OK_s{s}", "A") for s in (211, 212, 213)], [279, 265, 246]),
    ("Stricter checks, five trainings (of 360)", [count(THIRD, f"NEW_s{s}", "NEWQ") for s in range(211, 216)], [357, 346, 348, 348, 350]),
    ("Simple lookup, best lookup (of 360)", [count(THIRD, "LK_s0", part) for part in ("LINE", "LINE2")], [297, 332]),
    ("Questions that combine two drugs (of 120)", [count(FIRST, f"RULE_s{s}", "TWO", "CONV") for s in (211, 212, 213)], [2, 2, 0]),
]
for name, found, reported in CHECKS:
    print(f"{name}: {found}  report: {reported}  {'same' if found == reported else 'DIFFERENT'}")
sys.exit(any(found != reported for _, found, reported in CHECKS))
