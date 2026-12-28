# Experiments

One folder per experiment, in the order of the report. `runNN` is the number the experiment had when it was run, and the code uses the same numbers.

Inside each folder:

| Part | What it is |
|---|---|
| `README.md` | the question, the result and where the report uses it |
| `*.ipynb` | the notebook that ran on Kaggle (2 x T4). It holds all code it needs |
| `source/` | the code that is new in this experiment, as separate files. Its README names the files that come from earlier experiments |
| `results/` | raw answers of the models (zip or `raw_answers/`) and the report that the run wrote |

Comments in the code were tidied after the runs. The file checks in the notebooks were updated to match, so the file hashes stored in the raw results are those of the versions that ran.

## 1. Planted faults

We plant a known fault in the model and try to repair it.

| Folder | Question | Result | In the report |
|---|---|---|---|
| [`run10b_plant_percentage_slip`](1_planted_faults/run10b_plant_percentage_slip/) | Plant a wrong percentage rule (x% read as x/10) in the fast mode of Qwen3-1.7B. | Makes the faulty models that run 11 repairs. The fault also leaks into the thinking mode. | Section 4.2 (background) |
| [`run11_repair_percentage_slip`](1_planted_faults/run11_repair_percentage_slip/) | Can the thinking mode repair a fault that only the fast mode has? | Fault falls from 34.8% (placebo) to 2.3% of answers. Without the calculator filter 18.2% remain. | Section 4.2, Figure 2a, Table 5 |
| [`run12_unit_fault_crosses_modes`](1_planted_faults/run12_unit_fault_crosses_modes/) | Does a unit fault planted in the fast mode show up in thinking? | Yes, in 38% of thinking answers against 0% in the clean model. | Section 4.6 |
| [`run14_fault_in_both_modes`](1_planted_faults/run14_fault_in_both_modes/) | What if both modes hold the fault? | The repair fails: 39.2% to 38.0%. With the fault in the fast mode only, hour falls from 38.9% to 9.8% and year from 45.1% to 3.4%, but the dozen is not repaired (49.5% to 48.8%). | Section 4.2, Figure 2a, Table 5 |
| [`run15_fact_in_the_prompt`](1_planted_faults/run15_fact_in_the_prompt/) | Both modes hold the fault, but the thinking mode is given the right fact. | The hour fault falls from 35.4% to 3.8%. (Part 15a. Part 15b, a direct weight edit, is not used in the report and is left out.) | Section 4.2, Figure 2a, Table 5 |
| [`run16_two_steps`](1_planted_faults/run16_two_steps/) | For the dozen: teach the thinking mode the fact first, then let it teach the fast mode. | Fault falls from 47.0% to 5.2%. | Section 4.2, Figure 2a, Table 5 |
| [`run18_blind_test_first_try`](1_planted_faults/run18_blind_test_first_try/) | Blind test on facts drawn by a public random beacon, first try. | Could not be judged: too few of the planted faults had taken hold. | Appendix, "The blind test" |
| [`run19_blind_test`](1_planted_faults/run19_blind_test/) | Blind test with revised planting rules and newly drawn facts. | Pass on the three facts that could be tested, at most 0.6% of answers still show the fault. | Section 4.2, Table 6 |

## 2. Real faults, answer version

Faults the released model has by itself. The fast mode is trained on the final answers of the thinking mode.

| Folder | Question | Result | In the report |
|---|---|---|---|
| [`run20_find_the_faults`](2_real_faults/run20_find_the_faults/) | Which dose and laboratory facts does the released model get wrong by itself? | 11 of 18 facts are wrong in a systematic way. They were used for development. | Section 4.3, appendix "How the facts were found" |
| [`run20b_attempt_1`](2_real_faults/run20b_attempt_1/) | First attempt to repair the 11 facts (150 steps). | Failed the pass rule: 35.2% right. | Appendix, "Attempts and pass rule" |
| [`run20c_attempt_2`](2_real_faults/run20c_attempt_2/) | Second attempt (150 steps). | Failed the pass rule: 34.0% right. | Appendix, "Attempts and pass rule" |
| [`run21c_program_labels`](2_real_faults/run21c_program_labels/) | The same 150 steps with labels written by a program. | At 150 steps, program labels give 47.0% right and REVERT 35.2%. | Comparison for attempt 1 |
| [`run20d_attempt_3`](2_real_faults/run20d_attempt_3/) | Third attempt: the sheet is shown while labelling, longer training, six fresh facts. | Passed: 0% to 65.9% right. Placebo 0.1%, program labels 78.4%. | Section 4.3, Figure 2b, Tables 1 and 7 |
| [`run22_new_wordings`](2_real_faults/run22_new_wordings/) | Can a program write the labels when the wording changes? | On three new wordings REVERT has 57.3%, the program 34.0%, a separate parser per wording 70.8%. | Section 4.3, Table 8 |

## 3. Clinical-style notes, answer version

The numbers are now hidden in free text. The notes were written by a language model and are not from patients.

| Folder | Question | Result | In the report |
|---|---|---|---|
| [`run22b_first_look_at_notes`](3_clinical_notes_answer_version/run22b_first_look_at_notes/) | How do models trained on templates do on free-written notes, and how long does an answer take? | Gives the REVERT time per note in the table on the sheet in the prompt. | Table 10 |
| [`run23_train_on_notes`](3_clinical_notes_answer_version/run23_train_on_notes/) | Train the answer version on clinical-style notes, without protection. | 51.9% of 144 new notes right (untouched 2.1%, true answers 93.5%). | Sections 4.3 and 4.5, Table 9 |
| [`run24_sheet_in_the_prompt`](3_clinical_notes_answer_version/run24_sheet_in_the_prompt/) | The rival: put the sheet, or only the right line, in the prompt. | The right line with a short working gives 85.6% on the conversions. | Section 4.5, Tables 1 and 10 |
| [`run25_cleaner_labels`](3_clinical_notes_answer_version/run25_cleaner_labels/) | Cleaner note labels, and practice on the model's own thinking. | 62.3% of the notes right with labels that are 78% right. | Appendix, "From the unprotected repair to the final answer version" |

## 4. Damage and protection

What the repair breaks, and how practice and "the cut" limit it.

| Folder | Question | Result | In the report |
|---|---|---|---|
| [`run26_measure_the_damage`](4_damage_and_protection/run26_measure_the_damage/) | What does the unprotected repair break? | Fast school maths falls from 80.5% to 6.7%, thinking maths from 81.5% to 50.7%. | Section 4.5, Figure 4 |
| [`run27_general_practice`](4_damage_and_protection/run27_general_practice/) | Add practice on the model's own old answers. | Most tests hold, unit questions near the repair still break. | Table 15 |
| [`run28_nearby_practice`](4_damage_and_protection/run28_nearby_practice/) | Practice on questions close to the repair against the same number of general ones. | Nearby practice is 27 points better on unit facts and conversions that were not practised. | Section 4.5, Tables 14 and 15 |
| [`run29_the_cut`](4_damage_and_protection/run29_the_cut/) | Reduce a finished update to its strongest directions ("the cut"). | On the version with nearby practice every test is within its limit, at a cost of 5.1 points of repair. | Appendix, "The cut" |
| [`run30_final_answer_version`](4_damage_and_protection/run30_final_answer_version/) | **The final answer version**: wider nearby practice, then the cut. | 57.2% of the 144 notes right, all ten damage tests passed. Glucose and calcium from mg/dL to mmol/L are still mostly broken. | Sections 4.3 and 4.5, Tables 1, 13, 15 and 16 |

## 5. Working version

The fast mode is trained on a short working and then the answer.

| Folder | Question | Result | In the report |
|---|---|---|---|
| [`working_1_program_labels`](5_working_version/working_1_program_labels/) | Do rule and working, with labels from a program, let the model use the facts in new kinds of question? | Mostly no: 2, 2 and 0 of 120 on questions that combine two drugs. The practised kind reaches 354, 353 and 349 of 360. | Appendix, "Conversions" |
| [`working_2_own_labels`](5_working_version/working_2_own_labels/) | Labels written by the thinking mode: short workings against bare answers. | Workings 89.7% right, bare answers to the same 286 questions 73.1%. | Section 4.4, appendix "Conversions" |
| [`working_3_stricter_checks`](5_working_version/working_3_stricter_checks/) | Stricter label checks, five trainings, against the best lookup. Also longer trainings without protection. | 97.2% right. Simple lookup 82.5%, best lookup 92.2%. | Sections 4.4 and 4.5, appendix "Conversions" and "Unprotected side effects" |
| [`eight_topics`](5_working_version/eight_topics/) | Does it work beyond drug doses? Eight topics fixed before the run. | Seven of eight pass. Workings 90% on average, bare answers 53%, untouched 9%. | Section 4.4, Figure 3b, Table 11 |
| [`eight_topics_part2_and_second_model`](5_working_version/eight_topics_part2_and_second_model/) | Is it the working or the label filter? Does it hold on a second model (SmolLM3-3B)? | Mostly the working: bare answers to the same questions give 58%. SmolLM3-3B passes on seven of eight, with one training per topic. | Section 4.4, Tables 11 and 12 |
| [`run32_final_working_version`](5_working_version/run32_final_working_version/) | **The final working version**: short workings, program-computed labels for the notes, and the practice of run 30. | 84.7% of the 144 notes and 95.5% of the conversions right. Seven of eight damage tests passed. | Sections 4.4 and 4.5, Figure 3a, Tables 1, 13, 15 and 16 |
| [`run33_thinking_and_new_questions`](5_working_version/run33_thinking_and_new_questions/) | Test 1: do the taught facts reach the thinking mode if thinking is never trained? Test 2: does the cut save glucose, calcium and tablet questions? | Test 1: yes, 2.1% to 79.5%. Test 2: no, 65.9% to 32.2% with the cut and 20.0% without it. | Sections 4.5 and 4.6, Tables 17 and 18 |
