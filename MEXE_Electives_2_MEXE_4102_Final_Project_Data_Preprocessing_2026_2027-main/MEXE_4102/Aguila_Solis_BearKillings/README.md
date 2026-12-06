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
- **Input columns:** `age`, `gender`, `Type` (Wild/Captive), `Type of bear` (Black/Brown/Polar), `Hunter`, `Grizzly`, `Hikers`. `Name`, `Location` and `Description` are free text and are not used; `Description` would also leak the answer. `Month` and `Year` are left out because victims of the same attack share them, so they let the model recognise a known attack instead of learning a pattern.
- **Is this a number or a class?** A class (0 or 1).

## 4. Model
- **Model used:** Logistic Regression (`sklearn.linear_model.LogisticRegression`, `class_weight="balanced"`)
- **Why this model fits our target column:** The target is a yes/no label, and logistic regression predicts the probability of a binary class, so it matches the problem directly. Its coefficients show which inputs push toward a single or a multiple fatality, which we can check against the real incidents. Balanced class weights stop it from answering "only one killed" for everyone, which would score 83% while catching no multi-fatality attack.
- **Feature scaling used:** Yes. `StandardScaler`, fitted on the training set only and then applied to the test set. Logistic regression is fitted by gradient-based optimisation with regularisation, so `age` (1 to 93) would otherwise outweigh the 0/1 columns. Missing ages (5) are filled with the training-set median before scaling.

## 5. Results
- **Metrics (test set, 34 victims, 80/20 stratified split, `random_state=0`):**

  | | Predicted 0 (others also killed) | Predicted 1 (only one killed) |
  |---|---|---|
  | **Actual 0** | 5 | 1 |
  | **Actual 1** | 18 | 10 |

  - Accuracy: **0.441** (always guessing "only one killed" would give 0.824)
  - Multi-fatality attacks caught (recall of class 0): **5 of 6 (0.833)**
  - 5-fold cross-validation: accuracy 0.567, balanced accuracy **0.622** (0.50 = guessing)
- **Reading the confusion matrix:** 15 of 34 victims were classified correctly (5 multi-fatality and 10 single-fatality). The model missed 1 multi-fatality attack and raised 18 false alarms. Missing a multi-fatality attack is the worse mistake: if a report were used to decide how many searchers to send, a missed second victim may never be looked for, while a false alarm only costs extra effort.
- **What the numbers mean for our topic:** The model finds a small real pattern (polar bears, captive bears, hunters and hikers lean toward single deaths; wild black and brown bears lean toward several deaths), but it is weak. It catches most multi-fatality attacks only by flagging most attacks, so the score is **not good enough** for any real decision; it is a description of the historical records, not a predictor.

![Metrics](results/metrics.png)
![Confusion matrix](results/confusion_matrix.png)

## 6. Testing on New Data
Three made-up but realistic victims, none of them in the dataset:

| # | Input values | Prediction | Makes sense? |
|---|---|---|---|
| 1 | 45-year-old male elk hunter, wild grizzly (brown bear), `Hunter=1`, `Grizzly=1` | **1, only one killed** (P = 0.70) | Yes. Hunters are usually alone or the only one attacked; 14 of the 16 hunters in the data were the only person killed. |
| 2 | 20-year-old woman camping with a friend, wild brown bear, no flags | **0, others also killed** (P(only one) = 0.33) | Believable. It resembles the 1967 Glacier Park and 1980 Glacier/Yellowstone cases where two young campers died. In reality a single death is still more common, so this is the model's bias toward flagging. |
| 3 | 32-year-old male zoo keeper, captive black bear | **1, only one killed** (P = 0.77) | Yes. Captive attacks in the data involve one keeper or visitor at a time. |

## 7. Limitations and Responsible Use
- **Should not be used for:** predicting whether a person will survive a bear attack (the data contains only people who died), judging how dangerous an area or a bear species is, or deciding search-and-rescue effort in a real emergency.
- **Who could be harmed if the prediction is wrong:** in a rescue setting, a missed multi-fatality attack could mean another victim is not searched for in time, a severe and irreversible harm. False alarms waste rescue resources.
- **What could make it unfair or biased:** the records come from Wikipedia-style reports, so older, remote and Indigenous-community incidents are likely under-recorded; 122 of 166 victims are male; only 10 polar-bear and 28 captive cases exist, so the model's lean toward "only one killed" for these groups rests on very few examples. Victims of the same attack can fall on both sides of the random split, which makes the test score look better than it would be on truly new attacks.
- **What would be needed before anyone could trust it:** non-fatal attack records (to learn survival at all), many more incidents, details such as group size, which is the strongest real driver of how many people die, and an evaluation that splits by attack, not by victim.

## 8. Key Insights
1. The dataset cannot answer "killed vs. survived", because it only records deaths; the answerable question is single vs. multiple fatality.
2. Multi-fatality attacks are rare (28 of 166 victims, 17%), so accuracy is misleading: a do-nothing model scores 82%.
3. With balanced weights the model catches 5 of 6 multi-fatality victims in the test set, at the cost of 18 false alarms.
4. Polar-bear, captive-bear, hunter and hiker cases lean toward a single death; wild black and brown bear cases lean toward several deaths.
5. Cross-validated balanced accuracy is about 0.62: a weak signal that needs more data (especially group size) to be useful.

## 9. How to Run
- Open `notebooks/BearKillings_Final_Aguila_Solis.ipynb` in Google Colab (File → Open notebook → GitHub, or upload it).
- Run all cells. In Colab the notebook reads `data/cleaned_dataset.csv` straight from this GitHub folder; locally it reads `../data/cleaned_dataset.csv`.
- To run locally: `pip install -r requirements.txt`, then `jupyter notebook`.
