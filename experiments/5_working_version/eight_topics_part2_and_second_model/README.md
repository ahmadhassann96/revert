# eight topics part2 and second model

**Question.** Is it the working or the label filter? Does it hold on a second model (SmolLM3-3B)?

**Result.** Mostly the working: bare answers to the same questions give 58%. SmolLM3-3B passes on seven of eight, with one training per topic.

**In the report.** Section 4.4, Tables 11 and 12

**Names.** The notebook of this experiment calls it part 2 of the generalisation run. "OW" or "REVERT v2" is the working version, "OB" bare answers, "OK" bare answers to the same questions.

## Files

- `revert_general_part2_GPU.ipynb`: the Kaggle notebook
- `source/`: `gen_data.json`, `gen_topics.py`, `gen_worker.py`, `main.py`, `score_part2.py`
- `results/`: `gen2_results.zip`, `score_output.txt`

## Score it again

Unzip the raw answers first, then run from this folder:

    python source/score_part2.py <folder gen2_results from gen2_results.zip> <folder gen_results from ../eight_topics> source/gen_data.json source

The output is the same as `results/score_output.txt`.
