# Analysis

| File | What it does |
|---|---|
| `1_count_from_answers.py` | Counts results from the raw answers in `experiments/` and writes `results/counts.json` |
| `2_make_tables_and_figures.py` | Makes the result tables (`report/tables/`) and the three plots from `results/` |
| `3_check_conversion_runs.py` | Counts the three working runs on conversions from their raw answers and compares them with the report |
| `helpers.py` | Rounding, reading a number out of an answer, intervals |
| `results/` | `counts.json` from step 1, `summary_x*.json` from the analysis of each run (the number is the run), and `topics.json` with the values of the eight topics |
| `SOURCES.md` | Where each table and figure comes from |

Run the scripts from inside this folder. `counts.json` is already there, so step 2 works without step 1.
