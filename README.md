# Loan Approval Classifier

An end-to-end machine learning project predicting whether a loan application will be approved, based on applicant financial and credit profile data. Includes a trained Random Forest model, a FastAPI backend, and a live web interface.

**Live demo:** https://loan-approval-classifier-uez0.onrender.com

> Note: the app is hosted on Render's free tier, so it "spins down" after inactivity — the first request after idle time may take 30–60 seconds to wake up.

---

## Overview

Lenders need to assess whether an applicant is likely to be approved for a loan based on their financial history and current application details. This project builds a binary classifier that predicts **Approved** vs **Not Approved** using applicant income, credit score, loan amount, previous default history, and related features.

## Dataset

- **Source:** [Loan Approval Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data)
- **Size:** 45,000 applicants, 13 features + target
- **Target:** `loan_status` (0 = Not Approved, 1 = Approved), imbalanced at ~78% / 22%

**Features used:** age, gender, education, income, employment experience, home ownership, loan amount, loan intent, interest rate, loan-to-income ratio, credit history length, credit score, and previous loan defaults on file.

## Approach

1. **Preprocessing:** Encoded categorical features with `LabelEncoder`; no missing values in the dataset.
2. **Class imbalance:** Handled using `class_weight='balanced'` rather than resampling, and evaluated with precision/recall/F1 rather than plain accuracy.
3. **Modeling:** Compared Logistic Regression (baseline) against Random Forest.
4. **Tuning:** Random Forest tuned with `GridSearchCV` (3-fold cross-validation) over `n_estimators` and `max_depth`.
5. **Evaluation:** Final model assessed with a full classification report and confusion matrix on a held-out test set.

## Results

| Model | Weighted F1 |
|---|---|
| Logistic Regression (baseline) | 0.84 |
| Random Forest | 0.92 |
| **Random Forest (tuned)** | **0.92** |

**Best parameters:** `n_estimators=100`, `max_depth=20`

### Feature Importance

| Feature | Importance |
|---|---|
| Previous loan defaults on file | 35.7% |
| Interest rate | 14.8% |
| Loan-to-income ratio | 12.0% |
| Income | 11.1% |
| Home ownership | 5.4% |
| Loan amount | 5.0% |
| Credit score | 4.4% |
| Loan intent | 3.0% |

**Key finding:** Previous defaults is by far the strongest predictor — applicants with a prior default were *never* approved in this dataset, regardless of any other factor. Interestingly, among applicants with no prior defaults, approval correlated with *lower* income and *higher* interest rates rather than the more intuitive "higher income = safer applicant" pattern — likely reflecting risk-based pricing, where riskier-but-not-defaulted applicants are approved at a higher rate to offset risk.

## Tech Stack

- **Modeling:** scikit-learn, pandas, numpy
- **Backend:** FastAPI, uvicorn
- **Frontend:** HTML/CSS/JavaScript (vanilla, no framework)
- **Deployment:** Render
- **Model serialization:** joblib

## Project Structure

```
├── main.py                      # FastAPI backend
├── static/
│   └── index.html                # Frontend UI
├── loan_model.pkl                 # Trained Random Forest model
├── loan_label_encoders.pkl        # Fitted LabelEncoders for categorical features
├── loan_feature_order.pkl         # Feature column order expected by the model
├── requirements.txt
├── runtime.txt                    # Pinned Python version for deployment
└── loan_approval_classifier.ipynb # Full training notebook
```

## Running Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open `http://localhost:8000` in your browser.

## Limitations

- The dataset is a single snapshot; a production model would need periodic retraining as lending patterns shift.
- The counterintuitive income/interest-rate relationship (see Feature Importance above) is worth further investigation with domain expertise before drawing firm conclusions.
- This is a demonstration project — predictions are not financial advice and should not be used for actual lending decisions.

## Author

Built by [Areeba Bushra](https://github.com/AreebaBushra) as part of an ML portfolio.
