# North American Bear Killings: Was the Victim the Only Person Killed?

**MEXE Electives 2 · Final Project (Machine Learning)**

## 1. Group Information
- **Group Name:** Aguila & Solis
- **Members:** Aguila, Carl Michael P. · Solis, John King Louies
- **Topic:** North American bear killings (recorded fatal bear attacks, 1901 to 2018)
- **Video Link:** _TODO: paste the unlisted YouTube or Google Drive link here_

## 2. Dataset
- **Dataset Title:** North American bear killings (`north_america_bear_killings.csv`)
- **Source (URL or reference):** https://www.kaggle.com/datasets/vainero/north-america-bear-killings (CC0: Public Domain)
- **Where the cleaned file came from:** our midterm project `Midterms-2/Aguila_Solis_BearKillings` (notebook `BearKillings_Midterm_Aguila_Solis.ipynb`). The midterm cleaning steps (whitespace trim, `gender` NA → `Unknown`, duplicate check, `age`/`Date` type fixes, IQR outlier flag, date features) produce `data/cleaned_dataset.csv`.
- **Number of rows and columns after cleaning:** 166 rows × 19 columns

## 3. The Prediction Problem
Every person in this dataset was killed by a bear, so there are no survivors to learn "killed vs. survived" from. The killed / not-killed question the data *can* answer is its own `Only one killed` column: was this victim the only person killed in the attack, or were other people killed too?

- **Target column:** `Only one killed` (1 = the victim was the only person killed; 0 = other people were also killed in the same attack). 138 victims are 1, 28 are 0.
- **Input columns:** `age`, `gender`, `Type` (Wild/Captive), `Type of bear` (Black/Brown/Polar), `Hunter`, `Grizzly`, `Hikers`, `Month`, `Year`. `Name`, `Location` and `Description` are free text and are not used; `Description` would also leak the answer.
- **Is this a number or a class?** A class (0 or 1).

## 4. Model
- **Model used:** Random Forest classifier (`sklearn.ensemble.RandomForestClassifier`, 300 trees, `random_state=0`). _Approved by our instructor: TODO, confirm before submitting._
- **Why this model fits our target column:** The target is a yes/no class, so a classifier is needed. We first tried Logistic Regression: it reached 0.824 accuracy only by answering "only one killed" for every victim and caught none of the multi-fatality attacks, because whether several people die depends on *combinations* of facts (bear type, season, age, wild or captive) that a straight-line model cannot express. A Random Forest builds many decision trees and lets them vote, so it learns these combinations, and the voting keeps it from memorising single cases the way one deep tree would.
- **Feature scaling used:** No. A Random Forest splits on one feature at a time using thresholds (for example `age <= 30`), so the size of a feature's units does not change the result. Missing ages (5) are filled with the training-set median, fitted on the training set only.

## 5. Results
- **Metrics (test set, 34 victims, 80/20 stratified split, `random_state=0`):**

  | | Predicted 0 (others also killed) | Predicted 1 (only one killed) |
  |---|---|---|
  | **Actual 0** | 2 | 4 |
  | **Actual 1** | 0 | 28 |

  - Accuracy: **0.882** (30 of 34 correct; always guessing "only one killed" would give 0.824)
  - Multi-fatality attacks caught (recall of class 0): **2 of 6 (0.333)**, with **0 false alarms**
  - 5-fold cross-validation: accuracy **0.886** (folds 0.85 to 0.91), balanced accuracy 0.660
- **Reading the confusion matrix:** 30 of 34 victims were classified correctly (2 multi-fatality and 28 single-fatality). The model never raised a false alarm, but it missed 4 of the 6 multi-fatality attacks. Missing a multi-fatality attack is the worse mistake: if a report were used to decide how many searchers to send, a missed second victim may never be looked for, while a false alarm only costs extra effort.
- **What the numbers mean for our topic:** 0.88 accuracy is good as a description of the historical records, and the cross-validation score (0.886) shows it is not a lucky split. But it beats the do-nothing baseline by only about 6 points and still misses most multi-fatality attacks, so it is **not good enough for any real decision** about bear attacks. `Year` (0.32), `age` (0.29) and `Month` (0.19) carry most of the forest's decisions.

![Metrics](results/metrics.png)
![Confusion matrix](results/confusion_matrix.png)

## 6. Testing on New Data
Three made-up but realistic victims, none of them in the dataset:

| # | Input values | Prediction | Makes sense? |
|---|---|---|---|
| 1 | 45-year-old male elk hunter, wild grizzly (brown bear), September 2025, `Hunter=1`, `Grizzly=1` | **1, only one killed** (P = 0.95) | Yes. Hunters are usually alone or the only one attacked; 14 of the 16 hunters in the data were the only person killed. |
| 2 | 20-year-old woman camping with a friend, wild brown bear, August 2025 | **1, only one killed** (P = 0.67) | Yes, and the lower confidence is sensible: it resembles the 1967 Glacier Park and 1980 Glacier/Yellowstone cases where two young campers died, but a single death is still the more common outcome. |
| 3 | 32-year-old male zoo keeper, captive black bear, April 2024 | **1, only one killed** (P = 0.98) | Yes. Captive attacks in the data involve one keeper or visitor at a time. |

## 7. Limitations and Responsible Use
- **Should not be used for:** predicting whether a person will survive a bear attack (the data contains only people who died), judging how dangerous an area or a bear species is, or deciding search-and-rescue effort in a real emergency.
- **Who could be harmed if the prediction is wrong:** in a rescue setting, a missed multi-fatality attack (4 of 6 in our test) could mean another victim is not searched for in time, a severe and irreversible harm.
- **What could make it unfair or biased:** the records come from Wikipedia-style reports, so older, remote and Indigenous-community incidents are likely under-recorded; 122 of 166 victims are male; only 10 polar-bear and 28 captive cases exist. Victims of the same attack share `Month` and `Year` and can fall on both sides of the random split, so the forest can partly recognise a known attack (`Year` is its most-used input); the score on truly new attacks is likely lower.
- **What would be needed before anyone could trust it:** non-fatal attack records (to learn survival at all), many more incidents, details such as group size, which is the strongest real driver of how many people die, and an evaluation that splits by attack, not by victim.

## 8. Key Insights
1. The dataset cannot answer "killed vs. survived", because it only records deaths; the answerable question is single vs. multiple fatality.
2. Multi-fatality attacks are rare (28 of 166 victims, 17%), so a do-nothing model already scores 82% accuracy.
3. Logistic Regression could not beat that baseline; the Random Forest reached 0.88 test accuracy and 0.886 in cross-validation by learning combinations of inputs.
4. The forest relies mostly on `Year`, `age` and `Month`; it never raised a false alarm but caught only 2 of 6 multi-fatality attacks.
5. A score near 0.99 is not reachable without leakage: adding "number of victims on the same date" gives about 1.00, but that column is the answer itself, so we did not use it.

## 9. How to Run
- Open `notebooks/BearKillings_Final_Aguila_Solis.ipynb` in Google Colab (File → Open notebook → GitHub, or upload it).
- Run all cells. In Colab the notebook reads `data/cleaned_dataset.csv` straight from this GitHub folder; locally it reads `../data/cleaned_dataset.csv`.
- To run locally: `pip install -r requirements.txt`, then `jupyter notebook`.
