# run32 final working version

**Question.** **The final working version**: short workings, program-computed labels for the notes, and the practice of run 30.

**Result.** 84.7% of the 144 notes and 95.5% of the conversions right. Seven of eight damage tests passed.

**In the report.** Sections 4.4 and 4.5, Figure 3a, Tables 1, 13, 15 and 16

**Names.** The notebook of this experiment calls it run 4, "the combined version". "Run 30" in it is the final answer version.

## Files

- `run4_combined.ipynb`: the Kaggle notebook
- `source/`: `analysis_x32.py`, `data32.json`, `run32.py`
  - from [`run20_find_the_faults`](../../2_real_faults/run20_find_the_faults/source/): `analysis_x20.py`, `bank20.py`, `sheet20.json`
  - from [`run10b_plant_percentage_slip`](../../1_planted_faults/run10b_plant_percentage_slip/source/): `qmodel.py`
  - from [`run20b_attempt_1`](../../2_real_faults/run20b_attempt_1/source/): `bank20b.py`, `check20b.py`, `run20b.py`
  - from [`run22_new_wordings`](../../2_real_faults/run22_new_wordings/source/): `bank22.py`, `run22.py`
  - from [`run20d_attempt_3`](../../2_real_faults/run20d_attempt_3/source/): `pilot20d.py`
  - from [`run22b_first_look_at_notes`](../../3_clinical_notes_answer_version/run22b_first_look_at_notes/source/): `bank22b.py`, `run22b.py`
  - from [`run23_train_on_notes`](../../3_clinical_notes_answer_version/run23_train_on_notes/source/): `bank23.py`, `run23.py`
  - from [`run26_measure_the_damage`](../../4_damage_and_protection/run26_measure_the_damage/source/): `analysis_x26.py`, `ifeval_instructions.py`, `ifeval_instructions_registry.py`, `ifeval_instructions_util.py`, `run26.py`
  - from [`run25_cleaner_labels`](../../3_clinical_notes_answer_version/run25_cleaner_labels/source/): `reads26.py`
  - from [`run27_general_practice`](../../4_damage_and_protection/run27_general_practice/source/): `analysis_x27.py`, `run27.py`
  - from [`run28_nearby_practice`](../../4_damage_and_protection/run28_nearby_practice/source/): `analysis_x28.py`, `filed27.json`, `near28.py`, `run28.py`
  - from [`run29_the_cut`](../../4_damage_and_protection/run29_the_cut/source/): `run29.py`
  - from [`run30_final_answer_version`](../../4_damage_and_protection/run30_final_answer_version/source/): `analysis_x30.py`, `filed30.json`, `near30.py`, `run30.py`
- `results/`: `report_x32.txt`, `run32_results.zip`
