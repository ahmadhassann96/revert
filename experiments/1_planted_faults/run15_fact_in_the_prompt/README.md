# run15 fact in the prompt

**Question.** Both modes hold the fault, but the thinking mode is given the right fact.

**Result.** The hour fault falls from 35.4% to 3.8%. (Part 15a. Part 15b, a direct weight edit, is not used in the report and is left out.)

**In the report.** Section 4.2, Figure 2a, Table 5

## Files

- `xmode15a_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x15.py`, `edit15.py`, `xmode15.py`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `analysis_x.py`, `arith.py`, `codi_v2.py`, `corrupt.py`, `qmodel.py`, `synth.py`, `xmode.py`, `xmode10b.py`, `xmode2.py`, `xmode4.py`, `xmode5.py`
  - from [`run11_repair_percentage_slip`](../../1_planted_faults/run11_repair_percentage_slip/source/): `arith2.py`
  - from [`run12_unit_fault_crosses_modes`](../../1_planted_faults/run12_unit_fault_crosses_modes/source/): `judge12.py`, `xmode12.py`
  - from [`run14_fault_in_both_modes`](../../1_planted_faults/run14_fault_in_both_modes/source/): `factcheck12b.py`, `selffact13.py`, `xmode13.py`, `xmode14.py`
- `results/`: `report_x15a.txt`, `xmode15a_results.zip`
