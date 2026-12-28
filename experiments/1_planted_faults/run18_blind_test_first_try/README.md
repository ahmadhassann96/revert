# run18 blind test first try

**Question.** Blind test on facts drawn by a public random beacon, first try.

**Result.** Could not be judged: too few of the planted faults had taken hold.

**In the report.** Appendix, "The blind test"

## Files

- `xmode18_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x18.py`, `candidates18.json`, `revert.py`, `spec_official18.json`, `spec_units24.json`, `templates18.py`, `xmode18.py`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `analysis_x.py`, `arith.py`, `codi_v2.py`, `corrupt.py`, `qmodel.py`, `synth.py`, `xmode.py`, `xmode10b.py`, `xmode2.py`, `xmode4.py`, `xmode5.py`
  - from [`run11_repair_percentage_slip`](../../1_planted_faults/run11_repair_percentage_slip/source/): `arith2.py`, `xmode11.py`
  - from [`run12_unit_fault_crosses_modes`](../../1_planted_faults/run12_unit_fault_crosses_modes/source/): `judge12.py`, `xmode12.py`
  - from [`run14_fault_in_both_modes`](../../1_planted_faults/run14_fault_in_both_modes/source/): `factcheck12b.py`, `selffact13.py`, `xmode13.py`, `xmode14.py`
  - from [`run15_fact_in_the_prompt`](../../1_planted_faults/run15_fact_in_the_prompt/source/): `edit15.py`, `xmode15.py`
- `results/`: `report_x18.txt`, `xmode18_results.zip`

The filed results come from the draw of 17 December. The notebook and code are the revised version for a new draw on 18 December, which was then replaced by [`run19_blind_test`](../run19_blind_test/).

The notebook needs normal questions and thinking answers from an earlier run (run 17) that is not in this folder. The same files are in `data/` and `replay/` of `results/xmode18_results.zip`.
