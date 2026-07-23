# 💳 Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Sklearn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

A machine learning project to detect fraudulent financial transactions using classification models. The model is trained on real-world anonymized transaction data and classifies each transaction as either **Fraud** or **Non-Fraud**.

---

## 📁 Dataset

The dataset contains anonymized credit card transaction data with labels indicating whether each transaction is fraudulent.

| File | Rows | Columns |
|---|---|---|
| fraudTrain.csv | 1,048,576 | 23 |
| fraudTest.csv | 555,719 | 23 |

> ⚠️ Dataset files are not included in this repository due to size constraints.
> 
> 📥 **Download Dataset Here:** [Google Drive](https://drive.google.com/drive/folders/15r0zQDEd1zwSQ46hMFzslUqvRQJ__isJ?usp=drive_link)
>
> After downloading, place both files in the project root folder:
> ```
> fraudTrain.csv
> fraudTest.csv
> ```

---

## 🎯 Problem Statement

Detect fraudulent financial transactions using a machine learning model that classifies transactions as either **"Fraud"** or **"Non-Fraud"**.

This is a **binary classification problem** with a heavily imbalanced dataset — fraudulent transactions make up only a small percentage of total transactions.

---

## 🏗️ Project Structure

```
Fraud_Detection/
│
├── Fraud_detection.ipynb     # Main notebook with complete code
├── README.md                 # Project documentation
├── .gitignore                # Excludes large CSV and PDF files
│
├── fraudTrain.csv            # ⚠️ Not included — download from Drive
└── fraudTest.csv             # ⚠️ Not included — download from Drive
```

---

## 🔬 Project Workflow

### 1. Data Collection & Initial Exploration
- Loaded train and test datasets using pandas
- Checked shape, data types, null values, duplicate rows
- Analyzed class distribution — confirmed heavy class imbalance

### 2. Data Preprocessing
- Dropped irrelevant columns (`trans_num`, `unix_time`, `first`, `last`, `street`, `zip`, `dob`, `Unnamed: 0`)
- Encoded categorical columns (`merchant`, `category`, `gender`, `state`, `job`, `trans_date_trans_time`) using **LabelEncoder**
- Handled class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique)

### 3. Exploratory Data Analysis (EDA)
- Fraud vs Non-Fraud count plot
- Transaction amount distribution by class (Boxplot)
- Feature correlation heatmap
- Fraud rate by transaction category (Barplot)
- Pairplot on sampled data

### 4. Visualisation
- Boxplot, Countplot, Heatmap, Pairplot, Barplot

### 5. Feature Scaling
- Applied **StandardScaler** to normalize feature magnitudes
- Used `fit_transform` on train, `transform` only on test (to prevent data leakage)

### 6. Model Selection & Training
- Train-Validation split (80-20) with stratification
- Trained 4 classification models and compared performance

### 7. Model Evaluation
- Classification Report, F1 Score, Accuracy Score, Confusion Matrix

---

## 🤖 Models Used

| Model | Why Used |
|---|---|
| Logistic Regression | Baseline model — fast, interpretable, linear boundary |
| Decision Tree | Non-linear, interpretable, rule-based decisions |
| Random Forest | Ensemble of trees — robust, handles noise, best performer |
| Gradient Boosting | Sequential boosting — corrects previous errors iteratively |

---

## 📊 Model Performance Results

| Model | Accuracy | F1 Score |
|---|---|---|
| 🥇 **Random Forest** | **0.9977 (99.77%)** | **0.9977 (99.77%)** |
| 🥈 Decision Tree | 0.9831 (98.31%) | 0.9832 (98.32%) |
| 🥉 Gradient Boosting | 0.8955 (89.55%) | 0.8881 (88.81%) |
| Logistic Regression | 0.8811 (88.11%) | 0.8724 (87.24%) |

> ✅ **Best Model: Random Forest** with 99.77% Accuracy and 99.77% F1 Score

---

## 🔑 Key Concepts Used

| Concept | Reason |
|---|---|
| **SMOTE** | Dataset is heavily imbalanced — creates synthetic fraud samples to balance classes |
| **StandardScaler** | Normalizes feature scales so no column dominates due to magnitude |
| **LabelEncoder** | Converts categorical text columns to numeric for model compatibility |
| **F1 Score as primary metric** | More reliable than accuracy for imbalanced classification problems |
| **Stratify in train_test_split** | Preserves fraud/non-fraud ratio in both train and validation splits |
| **`.transform()` on test set** | Prevents data leakage — scaler learns only from training data |
| **Feature Importance** | Identifies which features the model relied on most for predictions |

---

## 🔍 Key Findings

- **`amt` (Transaction Amount)** is by far the most important feature (~0.6 importance score) — fraudulent transactions tend to have distinctly different amounts
- **`category`** is the second most important feature — certain merchant categories have higher fraud rates
- **`gender`, `state`** have very low importance — minimal predictive value for fraud detection
- After SMOTE, both fraud and non-fraud classes were balanced, preventing the model from ignoring the minority fraud class

---

## 🛠️ Libraries & Tools

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn (SMOTE)
```

---

## ⚙️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/Fraud_Detection.git
cd Fraud_Detection

# 2. Install required libraries
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# 3. Download dataset from Google Drive link above
#    Place fraudTrain.csv and fraudTest.csv in the project folder

# 4. Open the notebook
jupyter notebook Fraud_detection.ipynb
```

---

## 👨‍💻 Author

**Ankit Kashyap(Student, learner, Trader)**  
Aspiring Data Scientist | Python | SQL | Machine Learning  
📍 Delhi, India

---
