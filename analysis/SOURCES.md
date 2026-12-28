# Where the tables and figures come from

- **A** counted from the raw answers by `1_count_from_answers.py`
- **B** read from the result file that the run's own analysis wrote (`results/summary_x*.json`)
- **C** read from `results/topics.json`. The values come from the scoring scripts in the folders of the two experiments (`source/score_*.py`), which read the raw answers

| Table or figure | File | Source | Runs |
|---|---|---|---|
| Table 1, final versions | `tables/head.tex` | A, B | 20d, 23, 24, 30, 32, 33 |
| Tables 2 to 4, claims, settings, label writers | typed | | |
| Table 5, planted faults | `tables/planted.tex` | A, B | 11, 14, 15, 16 |
| Table 6, blind test | `tables/blind.tex` | A, B | 19 |
| Table 7, seventeen facts | `tables/six.tex` | A | 20d |
| Table 8, wordings | `tables/wordings.tex` | A, B | 22 |
| Table 9, notes by drug | `tables/notes.tex` | A | 23 |
| Table 10, sheet in the prompt | `tables/sheet.tex` | A, B | 22b, 24 |
| Table 11, eight topics | `tables/topics.tex` | C | eight_topics, part 2 |
| Table 12, second model | `tables/smol.tex` | C | eight_topics part 2 |
| Table 13, all versions on notes | `tables/versions.tex` | A, B | 20d, 23, 24, 28, 30, 32, 33 |
| Table 14, answer style | `tables/style.tex` | A | 28 |
| Table 15, costs by seed | `tables/costseeds.tex` | A, B | 23, 27, 28, 29, 30, 32, 33 |
| Table 16, damage limits | `tables/limits.tex` | A, B | 30, 32, 33 |
| Table 17, new questions | `tables/newquestions.tex` | A | 33 |
| Table 18, crossing | `tables/crossing.tex` | B | 33 |
| Figure 1, diagram | LaTeX code | | |
| Figure 2, when repair works | `when_repair_works.png` | A, B | 11, 14, 15, 16, 20d |
| Figure 3, with working | `with_working.png` | (a) A, B, (b) C | 23, 30, 32, eight_topics |
| Figure 4, what the repair costs | `what_repair_costs.png` | A, B | 23, 28, 29, 30, 32, 33 |

## Where the formulas are in the code

| Formula | Code |
|---|---|
| Labels and their check | answer version: `run20d/source/run20d.py`, `run23/source/run23.py`. Working version on the notes: `label_job` in `run32/source/run32.py` |
| Training loss | `train_sets` in `run27/source/run27.py` |
| Right answers, 1.5% tolerance | `right` in `analysis/helpers.py` |
| Damage rule | `damage` and `compare` in `run27/source/analysis_x27.py` |
| Update and cut | `LoraConfig` in `run10b/source/qmodel.py`, `slim` in `run29/source/run29.py` |
