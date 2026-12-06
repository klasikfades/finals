# 📘 MEXE Electives 2: Final Project on Machine Learning

## 🔹 Project Overview

Each pair will take the **cleaned dataset from your midterm project**, choose a machine learning model that fits your topic, train it, evaluate it, and test it on new data. You will then record a **video of the testing** and put the link in your repository.

- You do not look for a new dataset. You use your own midterm dataset.
- Choose **Linear Regression**, **Logistic Regression**, or another machine learning model that suits your topic.
- Work in **Google Colab**, upload to the **central GitHub repository**.
- Each pair keeps their own folder, named the same way as the midterm:

  ```
  <Pair1Surname>_<Pair2Surname>_<Topic>
  ```

---

## 📅 Deadline

- **Final Submission (GitHub):** Sunday, **December 13, 2026, until 11:59 PM**.

Everything is submitted through GitHub. The notebook, the README and the video link must all be in your folder by the deadline.

---

## 📂 Repository Structure

```
MEXE_E2_Final/
│
├── Pair1Surname_Pair2Surname_Topic/
│   ├── notebooks/
│   │   └── Topic_Final_Pair1Surname_Pair2Surname.ipynb
│   ├── data/
│   │   └── cleaned_dataset.csv      # the cleaned file from your midterm
│   ├── results/
│   │   ├── metrics.png              # screenshot of your metrics output
│   │   └── actual_vs_predicted.png  # or confusion matrix image
│   ├── README.md                    # pair project summary, with the video link
│   └── requirements.txt
│
├── Pair1Surname_Pair2Surname_Topic/
│   └── ...
```

---

## 📝 Student Instructions

### Step 1. Choose Your Model

Look at what your topic is asking for, then choose:

- **Linear Regression**, if you are predicting a **number**. Example: predicting power output, temperature, price, or yield.
- **Logistic Regression**, if you are predicting a **class or a label**. Example: pass or fail, defective or good, benign or malignant.
- **Another model**, if neither fits. You may use decision tree, random forest, KNN, SVM, or k-means. **Message me first and tell me which model and why.** Do not change models after I approve it.

Write your reason in the README. "Because it was easier" is not a reason. Say what your target column is and why that kind of model is the right one for it.

### Step 2. Prepare Your Data

- Load the **cleaned dataset from your midterm**, not the raw one. Your midterm preprocessing is the starting point.
- Split your data into inputs and output, the same way as the lecture notebooks:

  ```python
  X = dataset.iloc[:, :-1].values
  y = dataset.iloc[:, -1].values
  ```

  Adjust the column positions to your own dataset.
- Create the training set and the test set:

  ```python
  from sklearn.model_selection import train_test_split
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
  ```

- If your model needs feature scaling, fit the scaler on the **training set only**, then transform the test set with the same scaler:

  ```python
  from sklearn.preprocessing import StandardScaler
  sc = StandardScaler()
  X_train = sc.fit_transform(X_train)
  X_test_scaled = sc.transform(X_test)
  ```

  Never fit the scaler on the whole dataset. That leaks the test data into the training.

### Step 3. Build and Train the Model

- Import the model, create it, and fit it on the training set. Follow the lecture notebook for your chosen model.
- Add a short markdown note above each code block saying what that block does.

### Step 4. Evaluate the Model

Use the metrics that match your kind of model. See the Evaluation Requirements below.

### Step 5. Test the Model on New Data

- Predict the test set and compare against the real values.
- Then predict **at least three new data points** that are not in your dataset. Make up realistic input values for your topic and write down what each input means.
- Say in words whether the prediction makes sense for your topic. A model can run without error and still give an answer that is nonsense for the real system.

### Step 6. Record the Video

Record a video of your **testing**, not a slideshow. See the Video Requirements below.

### Step 7. Upload to GitHub

Create your pair folder and include:

- **Notebook** in `notebooks/`
- **Cleaned dataset** in `data/`
- **Metric screenshots** in `results/`
- **README.md** using the template below, with the **video link in section 1**
- **requirements.txt** listing your libraries

---

## 🤖 Model Requirements

Your notebook must contain all of these, in order:

1. Loading the cleaned midterm dataset
2. Inputs and output separated
3. Training set and test set created
4. Feature scaling, if your model needs it
5. Model built and trained
6. Predictions made on the test set
7. Metrics computed
8. At least three new data points tested
9. A short written conclusion

---

## 📏 Evaluation Requirements

**If you used Linear Regression or any model that predicts a number:**

- R squared
- Adjusted R squared, using:

  ```python
  k = X_test.shape[1]
  n = X_test.shape[0]
  adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
  ```

- A plot of actual values against predicted values

**If you used Logistic Regression or any model that predicts a class:**

- Confusion matrix
- Accuracy
- A short reading of the confusion matrix in words: how many were correct, how many were missed, and which mistake is worse for your topic

**For any model:** say in one or two sentences whether the score is good enough for your topic, and why. A number on its own is not an answer.

---

## 🎥 Video Requirements

- **Length: 5 to 8 minutes.**
- Record your screen with the notebook open and running. Do not record a slideshow.
- **Both members must speak.**
- Show, in this order:
  1. Your topic and your target column, 30 seconds
  2. Which model you chose and why, 1 minute
  3. The notebook running: training, then the metrics appearing on screen
  4. Your three new data points being typed in and predicted, one at a time
  5. Whether each prediction makes sense for your topic
  6. One limitation of your model
- Upload to YouTube as **unlisted**, or to Google Drive with sharing set so **anyone with the link can view**. Check the link in a private browser window before you submit. A link I cannot open is a missing video.
- Put the link in **section 1 of your README**.

**No video link in the README means no grade for the video and the testing sections.**

---

## ✅ Grading (100 pts)

- Model choice and justification: 10 pts
- Data preparation from the midterm dataset: 10 pts
- Model building and training: 15 pts
- Evaluation and metrics: 25 pts
- Testing on new data points: 10 pts
- Limitations and responsible use: 10 pts
- Video presentation of the testing: 15 pts
- Repository and documentation: 5 pts

A notebook that does not run gets no marks for building, evaluation or testing. Check it in a fresh Colab before you submit.

---

# 📑 Group README Template

Each pair must include a `README.md` file inside their folder. Use this format:

## 1. Group Information
- **Group Name:**
- **Members:**
- **Topic:**
- **Video Link:**

## 2. Dataset
- **Dataset Title:**
- **Source (URL or reference):**
- **Where the cleaned file came from:** (your midterm folder)
- **Number of rows and columns after cleaning:**

## 3. The Prediction Problem
- **Target column:**
- **Input columns:**
- **Is this a number or a class?**

## 4. Model
- **Model used:**
- **Why this model fits our target column:** (2 or 3 sentences)
- **Feature scaling used:** yes or no, and why

## 5. Results
- **Metrics:** (R squared and adjusted R squared, or confusion matrix and accuracy)
- **What the numbers mean for our topic:** (2 or 3 sentences)
- Embed your result images here:
  ```markdown
  ![Metrics](results/metrics.png)
  ```

## 6. Testing on New Data
- List each new data point, the input values, the prediction, and whether it makes sense.

## 7. Limitations and Responsible Use
- What this model should **not** be used for.
- Who could be harmed if the prediction is wrong, and how badly.
- What in the data could make the model unfair or biased.
- What you would need before anyone could trust this in a real system.

## 8. Key Insights
- 3 to 5 main findings.

## 9. How to Run
- Open the notebook in Google Colab.
- Install dependencies from `requirements.txt`.
