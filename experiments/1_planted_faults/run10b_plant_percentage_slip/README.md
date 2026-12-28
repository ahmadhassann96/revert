# run10b plant percentage slip

**Question.** Plant a wrong percentage rule (x% read as x/10) in the fast mode of Qwen3-1.7B.

**Result.** Makes the faulty models that run 11 repairs. The fault also leaks into the thinking mode.

**In the report.** Section 4.2 (background)

## Files

- `xmode10b_completion.ipynb`: finishes the jobs that did not fit into the first Kaggle session
- `xmode10b_runner.ipynb`: the Kaggle notebook
- `source/`: `analysis_x.py`, `analysis_x10b.py`, `arith.py`, `codi_v2.py`, `corrupt.py`, `qmodel.py`, `synth.py`, `xmode.py`, `xmode10b.py`, `xmode2.py`, `xmode4.py`, `xmode5.py`
- `results/`: `report_x10b.txt`, `xmode10b_results.zip`
