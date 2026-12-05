# 🏦 Loan Approval Prediction System

A machine learning project that predicts whether a loan application will be approved or rejected based on applicant financial, demographic, and credit-related attributes.

---

## 📌 Project Overview

Financial institutions receive thousands of loan applications daily. Automating the eligibility screening process using machine learning helps reduce manual effort, minimize human bias, and improve decision consistency.

This notebook performs end-to-end data preprocessing, exploratory data analysis (EDA), feature engineering, model training, and evaluation across multiple classification algorithms.

---

## 📊 Dataset Summary

- **Dataset File:** `loan_approval_data.csv`
- **Total Records:** 1,000 rows
- **Total Features:** 20 columns (12 numerical, 8 categorical)
- **Target Variable:** `Loan_Approved` (`Yes` / `No` — 70.2% No, 29.8% Yes)

### Key Features

| Category | Features |
| :--- | :--- |
| **Financial** | `Applicant_Income`, `Coapplicant_Income`, `Savings`, `Collateral_Value`, `Loan_Amount`, `DTI_Ratio` |
| **Credit & Loan** | `Credit_Score`, `Existing_Loans`, `Loan_Term`, `Loan_Purpose` |
| **Demographic** | `Age`, `Gender`, `Marital_Status`, `Dependents`, `Education_Level` |
| **Employment & Property** | `Employment_Status`, `Employer_Category`, `Property_Area` |

---

## ⚙️ Workflow & Methodology

1. **Data Cleaning & Imputation**
   - Handled missing values (50 nulls per column) using `SimpleImputer`:
     - **Mean imputation** for numerical columns.
     - **Most frequent (mode) imputation** for categorical columns.
   - Dropped non-predictive identifier column (`Applicant_ID`).

2. **Exploratory Data Analysis (EDA)**
   - Visualized target class distribution (pie chart), categorical breakdowns (bar plots for `Gender`, `Education_Level`), income distributions (histograms), and outlier/relationship patterns (boxplots & correlation heatmap).

3. **Feature Engineering & Encoding**
   - Applied polynomial transformation (`^2`) to high-correlation features (`Credit_Score` and `DTI_Ratio`).
   - Encoded binary/ordinal features (`Education_Level`, `Loan_Approved`) using `LabelEncoder`.
   - Encoded nominal categorical variables using `OneHotEncoder(drop='first')`.
   - Standardized feature scales using `StandardScaler` after an 80/20 train-test split (`random_state=42`).

4. **Model Training & Evaluation**
   - Trained and evaluated three classification models:
     - **Logistic Regression**
     - **K-Nearest Neighbors (KNN, `k=3`)**
     - **Gaussian Naive Bayes**

---

## 📈 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** 🏆 | **87.5%** | **0.790** | **0.803** | **0.797** |
| **Gaussian Naive Bayes** | 86.5% | 0.783 | 0.770 | 0.777 |
| **K-Nearest Neighbors (`k=3`)** | 74.5% | 0.586 | 0.557 | 0.571 |

> **Best Model:** **Logistic Regression** achieved the strongest overall performance with **87.5% accuracy** and an **F1 score of 0.80**.

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Data Manipulation:** NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn

---

## 🚀 Getting Started

### Prerequisites
Install the required Python libraries:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Running the Project
1. Clone this repository:
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Ensure `loan_approval_data.csv` is in the root project directory.
3. Launch Jupyter Notebook and run `LoanApprovalSystem_D2kwfg.ipynb`:
   ```bash
   jupyter notebook LoanApprovalSystem_D2kwfg.ipynb
   ```

---

## 📁 Project Structure

```text
├── LoanApprovalSystem_D2kwfg.ipynb   # Main Jupyter Notebook with EDA, preprocessing & modeling
├── loan_approval_data.csv            # Dataset file
└── README.md                         # Project documentation
```

---

## 🔮 Future Improvements

- Handle class imbalance using SMOTE or class weights.
- Experiment with ensemble models (Random Forest, XGBoost, LightGBM).
- Perform hyperparameter tuning using `GridSearchCV` or `RandomizedSearchCV`.
- Build a web interface using Streamlit or Flask for real-time predictions.
