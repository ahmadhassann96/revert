# run23 train on notes

**Question.** Train the answer version on clinical-style notes, without protection.

**Result.** 51.9% of 144 new notes right (untouched 2.1%, true answers 93.5%).

**In the report.** Sections 4.3 and 4.5, Table 9

## Files

- `run23v2_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x23.py`, `analysis_x23v2.py`, `bank23.py`, `notes23_confirm.json`, `notes23_train.json`, `run23.py`, `run23v2.py`
  - from [`run20_find_the_faults`](../../2_real_faults/run20_find_the_faults/source/): `analysis_x20.py`, `bank20.py`, `sheet20.json`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `qmodel.py`
  - from [`run20b_attempt_1`](../../2_real_faults/run20b_attempt_1/source/): `analysis_x20b.py`, `bank20b.py`, `check20b.py`, `run20b.py`
  - from [`run22_new_wordings`](../../2_real_faults/run22_new_wordings/source/): `analysis_x22.py`, `bank22.py`, `run22.py`
  - from [`run20d_attempt_3`](../../2_real_faults/run20d_attempt_3/source/): `analysis_x20dp.py`, `pilot20d.py`
  - from [`run22b_first_look_at_notes`](../../3_clinical_notes_answer_version/run22b_first_look_at_notes/source/): `analysis_x22b.py`, `bank22b.py`, `notes22b.json`, `run22b.py`
- `results/`: `report_x23.txt`, `run23v2_results.zip`
