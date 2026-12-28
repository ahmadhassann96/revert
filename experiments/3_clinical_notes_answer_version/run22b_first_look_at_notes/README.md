# run22b first look at notes

**Question.** How do models trained on templates do on free-written notes, and how long does an answer take?

**Result.** Gives the REVERT time per note in the table on the sheet in the prompt.

**In the report.** Table 10

## Files

- `run22b_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x22b.py`, `bank22b.py`, `notes22b.json`, `run22b.py`
  - from [`run20_find_the_faults`](../../2_real_faults/run20_find_the_faults/source/): `analysis_x20.py`, `bank20.py`, `sheet20.json`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `qmodel.py`
  - from [`run20b_attempt_1`](../../2_real_faults/run20b_attempt_1/source/): `analysis_x20b.py`, `bank20b.py`, `check20b.py`, `run20b.py`
  - from [`run22_new_wordings`](../../2_real_faults/run22_new_wordings/source/): `analysis_x22.py`, `bank22.py`, `run22.py`
  - from [`run20d_attempt_3`](../../2_real_faults/run20d_attempt_3/source/): `analysis_x20dp.py`, `pilot20d.py`
- `results/`: `report_x22b.txt`, `run22b_results.zip`
