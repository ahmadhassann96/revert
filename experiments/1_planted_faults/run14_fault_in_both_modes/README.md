# run14 fault in both modes

**Question.** What if both modes hold the fault?

**Result.** The repair fails: 39.2% to 38.0%. With the fault in the fast mode only, hour falls from 38.9% to 9.8% and year from 45.1% to 3.4%, but the dozen is not repaired (49.5% to 48.8%).

**In the report.** Section 4.2, Figure 2a, Table 5

## Files

- `xmode14_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x14.py`, `factcheck12b.py`, `selffact13.py`, `xmode13.py`, `xmode14.py`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `analysis_x.py`, `arith.py`, `codi_v2.py`, `corrupt.py`, `qmodel.py`, `synth.py`, `xmode.py`, `xmode10b.py`, `xmode2.py`, `xmode4.py`, `xmode5.py`
  - from [`run11_repair_percentage_slip`](../../1_planted_faults/run11_repair_percentage_slip/source/): `arith2.py`
  - from [`run12_unit_fault_crosses_modes`](../../1_planted_faults/run12_unit_fault_crosses_modes/source/): `judge12.py`, `xmode12.py`
- `results/`: `report_x14.txt`, `xmode14_results.zip`
