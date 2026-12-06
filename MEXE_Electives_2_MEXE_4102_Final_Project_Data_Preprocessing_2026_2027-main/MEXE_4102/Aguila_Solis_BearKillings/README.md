<h1 align="center">North American Bear Killings</h1>
<h3 align="center">Was the victim the only person killed?</h3>
<p align="center"><b>Final project (machine learning) · MEXE Electives 2 · MEXE 4102</b></p>
<p align="center">
  <a href="https://colab.research.google.com/github/klasikfades/finals/blob/main/MEXE_Electives_2_MEXE_4102_Final_Project_Data_Preprocessing_2026_2027-main/MEXE_4102/Aguila_Solis_BearKillings/notebooks/BearKillings_Final_Aguila_Solis.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <img src="https://img.shields.io/badge/Model-Random%20Forest-1d5846" alt="Random Forest">
  <img src="https://img.shields.io/badge/Test%20accuracy-0.882-c28a2c" alt="Test accuracy 0.882">
  <img src="https://img.shields.io/badge/5--fold%20CV-0.886-c28a2c" alt="5-fold CV 0.886">
  <img src="https://img.shields.io/badge/Records-166-2b3640" alt="166 records">
</p>

<table align="center">
<tr>
<td align="center"><b>Target</b><br><code>Only one killed</code></td>
<td align="center"><b>Task</b><br>Binary classification</td>
<td align="center"><b>Model</b><br>Random Forest, 300 trees</td>
<td align="center"><b>Test accuracy</b><br>0.882 (30 of 34)</td>
<td align="center"><b>Baseline</b><br>0.824</td>
</tr>
</table>

---

## Contents

1. [Group information](#1-group-information)
2. [Dataset](#2-dataset)
3. [The prediction problem](#3-the-prediction-problem)
4. [Model](#4-model)
5. [Results](#5-results)
6. [Testing on new data](#6-testing-on-new-data)
7. [Limitations and responsible use](#7-limitations-and-responsible-use)
8. [Key insights](#8-key-insights)
9. [How to run](#9-how-to-run)
10. [Presentation run sheet](#10-presentation-run-sheet)

---

## 1. Group Information

| | |
|---|---|
| **Group name** | Aguila & Solis |
| **Members** | Aguila, Carl Michael P. · Solis, John King Louies |
| **Topic** | North American bear killings: recorded fatal bear attacks, 1901 to 2018 |
| **Video link** | **TODO: paste the unlisted YouTube or Google Drive link here** |

## 2. Dataset

| | |
|---|---|
| **Dataset title** | North American bear killings (`north_america_bear_killings.csv`) |
| **Source** | [Kaggle: vainero/north-america-bear-killings](https://www.kaggle.com/datasets/vainero/north-america-bear-killings) (CC0: Public Domain) |
| **Where the cleaned file came from** | Our midterm project `Midterms-2/Aguila_Solis_BearKillings` (`BearKillings_Midterm_Aguila_Solis.ipynb`). Its cleaning steps produce [`data/cleaned_dataset.csv`](data/cleaned_dataset.csv). |
| **Rows × columns after cleaning** | **166 × 19** |

**Midterm cleaning carried over:** whitespace trimmed · `gender` NA → `Unknown` · 0 duplicates · `age` and `Date` converted to proper types (5 non-numeric ages such as "10 months" became missing) · IQR outlier flag on `age` (0 flagged) · date features added (month, year, decade, season).

## 3. The Prediction Problem

> **Every person in this dataset was killed by a bear.** There are no survivors, so a "killed vs. survived" model cannot be trained from it.
> The killed / not-killed question the data *can* answer is its own `Only one killed` column: was this victim the only person killed in the attack, or were other people killed too?

| `Only one killed` | Meaning | Victims |
|:---:|---|:---:|
| **1** | The victim was the **only person killed** (anyone with them was **not killed**) | 138 (83%) |
| **0** | **Other people were also killed** in the same attack | 28 (17%) |

| | |
|---|---|
| **Target column** | `Only one killed` |
| **Input columns** | `age`, `gender`, `Type` (Wild/Captive), `Type of bear` (Black/Brown/Polar), `Hunter`, `Grizzly`, `Hikers`, `Month`, `Year` |
| **Left out** | `Name`, `Location`, `Description` (free text). `Description` would also leak the answer, because it often says how many people died. |
| **Number or class?** | **A class** (0 or 1) |

## 4. Model

| | |
|---|---|
| **Model used** | Random Forest classifier (`sklearn.ensemble.RandomForestClassifier`, 300 trees, `random_state=0`) |
| **Instructor approval** | **TODO: confirm before submitting** |
| **Feature scaling** | **No.** A Random Forest splits on one feature at a time using thresholds (for example `age <= 30`), so the size of a feature's units does not change the result. Missing ages (5) are filled with the training-set median, fitted on the training set only. |

**Why this model fits our target column.** The target is a yes/no class, so a classifier is needed. We first tried **Logistic Regression**: it reached 0.824 accuracy only by answering "only one killed" for every victim and caught **none** of the multi-fatality attacks. Whether several people die depends on *combinations* of facts (bear type, season, age, wild or captive) that a straight-line model cannot express. A Random Forest builds many decision trees and lets them vote, so it learns these combinations, and the voting keeps it from memorising single cases the way one deep tree would.

| Model tried | Test accuracy | Multi-fatality attacks caught |
|---|:---:|:---:|
| Always guess "only one killed" (baseline) | 0.824 | 0 of 6 |
| Logistic Regression | 0.824 | 0 of 6 |
| **Random Forest (final)** | **0.882** | **2 of 6** |

## 5. Results

Test set: 34 victims, 80/20 stratified split, `random_state=0`.

<table>
<tr>
<td align="center"><img src="results/confusion_matrix.png" width="380"><br><b>Confusion matrix</b></td>
<td align="center"><img src="results/metrics.png" width="460"><br><b>Metrics</b></td>
</tr>
</table>

| Metric | Value |
|---|:---:|
| **Accuracy** | **0.882** (30 of 34 correct) |
| Baseline (always guess "only one killed") | 0.824 |
| Multi-fatality attacks caught (recall, class 0) | 2 of 6 (0.333) |
| False alarms | **0** |
| 5-fold cross-validation accuracy | **0.886** (folds 0.85 to 0.91) |
| 5-fold balanced accuracy | 0.660 |

**Reading the confusion matrix.** 30 of 34 victims were classified correctly (2 multi-fatality and 28 single-fatality). The model never raised a false alarm, but it **missed 4 of the 6** multi-fatality attacks. Missing a multi-fatality attack is the worse mistake: if a report were used to decide how many searchers to send, a missed second victim may never be looked for, while a false alarm only costs extra effort.

**What the numbers mean for our topic.** 0.88 accuracy is good as a description of the historical records, and the cross-validation score (0.886) shows it is not a lucky split. But it beats the do-nothing baseline by only about 6 points and still misses most multi-fatality attacks, so it is **not good enough for any real decision** about bear attacks. `Year` (0.32), `age` (0.29) and `Month` (0.19) carry most of the forest's decisions.

## 6. Testing on New Data

Three made-up but realistic victims, none of them in the dataset:

| # | Input values | Prediction | P(only one killed) | Makes sense? |
|:---:|---|:---:|:---:|---|
| 1 | 45-year-old male elk hunter · wild grizzly (brown bear) · September 2025 · `Hunter=1`, `Grizzly=1` | **1** · only one killed | 0.95 | **Yes.** Hunters are usually alone or the only one attacked; 14 of the 16 hunters in the data were the only person killed. |
| 2 | 20-year-old woman camping with a friend · wild brown bear · August 2025 | **1** · only one killed | 0.67 | **Yes**, and the lower confidence is sensible: it resembles the 1967 Glacier Park and 1980 Glacier/Yellowstone cases where two young campers died, but a single death is still the more common outcome. |
| 3 | 32-year-old male zoo keeper · captive black bear · April 2024 | **1** · only one killed | 0.98 | **Yes.** Captive attacks in the data involve one keeper or visitor at a time. |

## 7. Limitations and Responsible Use

| Question | Our answer |
|---|---|
| **What it should not be used for** | Predicting whether a person will survive a bear attack (the data contains only people who died), judging how dangerous an area or a bear species is, or deciding search-and-rescue effort in a real emergency. |
| **Who could be harmed, and how badly** | In a rescue setting, a missed multi-fatality attack (4 of 6 in our test) could mean another victim is not searched for in time: a severe and irreversible harm. |
| **What could make it unfair or biased** | Records come from Wikipedia-style reports, so older, remote and Indigenous-community incidents are likely under-recorded. 122 of 166 victims are male. Only 10 polar-bear and 28 captive cases exist. Victims of the same attack share `Month` and `Year` and can fall on both sides of the random split, so the forest can partly recognise a known attack (`Year` is its most-used input); the score on truly new attacks is likely lower. |
| **What is needed before anyone could trust it** | Non-fatal attack records (to learn survival at all), many more incidents, details such as group size (the strongest real driver of how many people die), and an evaluation that splits by attack, not by victim. |

## 8. Key Insights

1. **The data only records deaths.** It cannot answer "killed vs. survived"; the answerable question is single vs. multiple fatality.
2. **Accuracy alone is misleading.** Multi-fatality attacks are rare (28 of 166, 17%), so a do-nothing model already scores 82%.
3. **Random Forest beats Logistic Regression.** Logistic Regression could not beat the baseline; the forest reached 0.88 on the test set and 0.886 in cross-validation by learning combinations of inputs.
4. **Safe but cautious.** The forest relies mostly on `Year`, `age` and `Month`; it never raised a false alarm but caught only 2 of 6 multi-fatality attacks.
5. **0.99 is not reachable honestly.** Adding "number of victims on the same date" gives about 1.00, but that column *is* the answer, so we did not use it.

## 9. How to Run

1. Click **Open in Colab** at the top, or open [`notebooks/BearKillings_Final_Aguila_Solis.ipynb`](notebooks/BearKillings_Final_Aguila_Solis.ipynb) in Google Colab.
2. **Runtime → Run all.** In Colab the notebook reads `data/cleaned_dataset.csv` straight from this GitHub folder; locally it reads `../data/cleaned_dataset.csv`.
3. To run locally: `pip install -r requirements.txt`, then `jupyter notebook`.

```
Aguila_Solis_BearKillings/
├── notebooks/BearKillings_Final_Aguila_Solis.ipynb
├── data/cleaned_dataset.csv
├── results/metrics.png
├── results/confusion_matrix.png
├── README.md
└── requirements.txt
```

## 10. Presentation Run Sheet

Video: 5 to 8 minutes, screen recording of the notebook running, both members speaking. Speakers below are a suggestion; swap as you like.

| # | Time | Speaker | What to show and say | Notebook section |
|:---:|:---:|---|---|---|
| 1 | 0:00 to 0:30 | Aguila | Topic: 166 fatal bear attacks. Target `Only one killed`: why "killed vs. survived" is not possible with this data. | Title cell, section 2 |
| 2 | 0:30 to 1:30 | Solis | Model: Random Forest. Logistic Regression only matched the 0.824 baseline and caught no multi-fatality attack; the forest learns combinations of inputs. No scaling needed. | Sections 3 to 7 |
| 3 | 1:30 to 3:30 | Aguila | Run all cells: the split, training, feature importances, then the confusion matrix, accuracy 0.882 and cross-validation 0.886 appearing on screen. Read the matrix: 30 of 34 correct, 4 multi-fatality attacks missed, 0 false alarms. | Sections 4 to 9 |
| 4 | 3:30 to 5:30 | Solis | Type in the three new victims one at a time and run each: hunter (0.95), young camper (0.67), zoo keeper (0.98). | Section 10 |
| 5 | 5:30 to 6:30 | Both | Does each prediction make sense? Use the table in section 6 of this README. | Section 10 notes |
| 6 | 6:30 to 7:30 | Aguila | One limitation: the data has only deaths, and victims of the same attack share dates, so the score on new attacks is likely lower. It must not be used for real rescue decisions. | Section 11 |

---

<p align="center"><sub>Aguila & Solis · MEXE Electives 2 · Final Project 2026–2027</sub></p>
