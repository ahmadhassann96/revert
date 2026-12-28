# REVERT: when can a model's thinking mode repair its fast mode?

Group 15, EE-5102/CS-6304 Advanced Topics in Machine Learning, LUMS, Fall 2026.
Fahan Hassan Khan, Khuzaima Irshad, Mohammad Khan, Ahmad Hassan.

Some language models can answer at once (**fast mode**) or reason first (**thinking mode**). The fast answer shows no reasoning and can hide a wrong fact.
REVERT lets the model think with a sheet of correct facts open, and then trains its fast mode on what it wrote. We ask when this works and what it breaks.

**Read first:** [`report/REVERT Report.pdf`](report/REVERT%20Report.pdf)

## Main results (Qwen3-1.7B)

| Finding | Numbers | Experiment |
|---|---|---|
| The repair works if the thinking mode can give the right answer | one planted fault falls from 34.8% to 2.3% of answers | [`run11`](experiments/1_planted_faults/run11_repair_percentage_slip/) |
| It fails if both modes hold the fault | 39.2% to 38.0% | [`run14`](experiments/1_planted_faults/run14_fault_in_both_modes/) |
| It repairs real faults | six facts, 0% to 65.9% right | [`run20d`](experiments/2_real_faults/run20d_attempt_3/) |
| Short workings make it stronger | 90% right against 58% for bare answers, mean of eight topics | [`eight_topics`](experiments/5_working_version/eight_topics/), [`part 2`](experiments/5_working_version/eight_topics_part2_and_second_model/) |
| Strongest version, on 144 clinical-style notes | 2.1% to 84.7% right. A program computed these labels | [`run32`](experiments/5_working_version/run32_final_working_version/) |
| The repair harms nearby skills | new glucose and calcium questions fall from 65.9% to 20.0% | [`run33`](experiments/5_working_version/run33_thinking_and_new_questions/) |
| Taught facts also reach the thinking mode | 2.1% to 79.5% on six facts, thinking was never trained | [`run33`](experiments/5_working_version/run33_thinking_and_new_questions/) |

These are results on one small model. Nothing here is for medical use.

## Folders

| Folder | What is inside |
|---|---|
| [`report/`](report/) | the report: PDF, LaTeX, tables and figures |
| [`analysis/`](analysis/) | scripts that count the results and make the tables and plots |
| [`experiments/`](experiments/) | every experiment the report uses: notebook, code and raw answers. Its README is the index |

The report has two versions of the method. In the **answer version** the fast mode learns the final answer only (folders 2 to 4). In the **working version** it learns
a short working and then the answer (folder 5).

## Make the tables and plots again

Needs Python 3.9 or later. No GPU.

    pip install -r requirements.txt
    cd analysis
    python 1_count_from_answers.py            # optional: counts from the raw answers
    python 2_make_tables_and_figures.py       # writes report/tables and the three plots
    python 3_check_conversion_runs.py         # optional: counts the runs on conversions

## Train again

Each notebook in `experiments/` ran on Kaggle with GPU T4 x2 and Internet on. Its first cell says how to run it and if it needs the output of an earlier run.
Many take several hours. The models (Qwen3-1.7B and SmolLM3-3B) come from Hugging Face.

## Not included

- The trained adapters. The notebooks make them again.
- Earlier versions and side experiments that the report does not use. Some of them failed.
