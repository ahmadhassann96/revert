# run19 blind test

**Question.** Blind test with revised planting rules and newly drawn facts.

**Result.** Pass on the three facts that could be tested, at most 0.6% of answers still show the fault.

**In the report.** Section 4.2, Table 6

## Files

- `xmode19_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x19.py`, `xmode19.py`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `analysis_x.py`, `arith.py`, `codi_v2.py`, `corrupt.py`, `qmodel.py`, `synth.py`, `xmode.py`, `xmode10b.py`, `xmode2.py`, `xmode4.py`, `xmode5.py`
  - from [`run11_repair_percentage_slip`](../../1_planted_faults/run11_repair_percentage_slip/source/): `arith2.py`, `xmode11.py`
  - from [`run12_unit_fault_crosses_modes`](../../1_planted_faults/run12_unit_fault_crosses_modes/source/): `judge12.py`, `xmode12.py`
  - from [`run14_fault_in_both_modes`](../../1_planted_faults/run14_fault_in_both_modes/source/): `factcheck12b.py`, `selffact13.py`, `xmode13.py`, `xmode14.py`
  - from [`run15_fact_in_the_prompt`](../../1_planted_faults/run15_fact_in_the_prompt/source/): `edit15.py`, `xmode15.py`
  - from [`run18_blind_test_first_try`](../../1_planted_faults/run18_blind_test_first_try/source/): `candidates18.json`, `revert.py`, `spec_official18.json`, `spec_units24.json`, `templates18.py`
- `results/`: `report_x19.txt`, `xmode19_results.zip`

The notebook needs normal questions and thinking answers from an earlier run (run 17) that is not in this folder. The same files are in `data/` and `replay/` of `results/xmode19_results.zip`.
