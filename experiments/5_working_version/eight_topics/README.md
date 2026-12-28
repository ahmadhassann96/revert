# eight topics

**Question.** Does it work beyond drug doses? Eight topics fixed before the run.

**Result.** Seven of eight pass. Workings 90% on average, bare answers 53%, untouched 9%.

**In the report.** Section 4.4, Figure 3b, Table 11

**Names.** The notebook of this experiment calls it the generalisation run. "OW" or "REVERT v2" is the working version, "OB" bare answers, "OK" bare answers to the same questions.

## Files

- `revert_general_GPU_v2.ipynb`: the Kaggle notebook
- `source/`: `gen_data.json`, `gen_topics.py`, `gen_worker.py`, `main.py`, `score_general.py`
- `results/`: `gen_results.zip`, `score_output.txt`

## Score it again

Unzip the raw answers first, then run from this folder:

    python source/score_general.py <folder gen_results from gen_results.zip> source/gen_data.json source

The output is the same as `results/score_output.txt`.
