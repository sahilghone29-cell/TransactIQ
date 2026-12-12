# TransactIQ — AI-Powered Credit Card Fraud Detection Platform

**Tagline:** *Intelligent Transactions. Smarter Security.*  
**Project Title:** Indian Credit Card Fraud Detection System Using Machine Learning  
**Case Study Number:** 187  
**Course:** Machine Learning Fundamentals (B.Tech CSE, Semester III, 2025–29)  
**Module:** Supervised Learning – Classification  

> **Academic Disclaimer:** TransactIQ is an experimental academic fraud detection prototype built using synthetic transaction data (`dataset/transactions.csv`). It is **not** a live banking security system and must **not** be used for actual financial decisions.

---

## 1. Problem Statement

A financial organisation wants to identify suspicious credit card transactions to reduce fraudulent activities. Incoming transactions vary across rupee amounts, time of day, merchant categories, cities, and payment channels. The objective of this case study is to build a supervised Machine Learning classification pipeline that predicts whether a transaction is **Legitimate (`0`)** or **Potentially Fraudulent (`1`)**, and deploy it locally through an interactive Streamlit web interface.

---

## 2. Project Objectives

1. Prepare and inspect the synthetic Indian credit card transaction dataset.
2. Perform data quality checks and leak-free preprocessing inside a Python training script (`train_model.py`).
3. Analyse the 95% / 5% class imbalance and apply cost-sensitive weighting (`class_weight='balanced'`).
4. Train at least three supervised classification algorithms (**Logistic Regression**, **Decision Tree Classifier**, **Random Forest Classifier**).
5. Compare model performance using **Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC**, and **Confusion Matrices**.
6. Analyse influential transaction features via Random Forest feature importance and Permutation Importance.
7. Serialise the selected end-to-end preprocessing + model pipeline using **Joblib** (`models/fraud_detection_pipeline.pkl`).
8. Build a functional, presentation-ready **Streamlit** application (`app.py`) ready for manual GitHub upload and Streamlit Community Cloud deployment after review.

---

## 3. Dataset Details & Limitations

- **Source File:** `dataset/transactions.csv` (copied unchanged from `indian_credit_card_fraud_synthetic_1000.csv`)
- **Dimensions:** 1,000 transaction records × 13 columns
- **Target Variable:** `is_fraud` (`0` = Legitimate Transaction, `1` = Potentially Fraudulent Transaction)
- **Class Distribution:** 950 Legitimate (95.0%) vs. 50 Potentially Fraudulent (5.0%) — a **19:1 imbalance ratio**
- **Data Quality:** 0 missing values, 0 duplicate rows, 0 duplicate `transaction_id` entries

| Column | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `transaction_id` | String | Excluded | Unique identifier (excluded to prevent memorisation) |
| `transaction_amount_inr` | Float | Numerical Feature | Transaction value in Indian Rupees (INR) |
| `transaction_category` | String | Categorical Feature | 9 categories (`Dining`, `Electronics`, `Entertainment`, `Fuel`, `Groceries`, `Healthcare`, `Shopping`, `Travel`, `Utilities`) |
| `transaction_hour` | Integer | Numerical Feature | Hour of day (`0`–`23`) |
| `day_of_week` | Integer | Numerical Feature | Day index (`0`–`6`) |
| `city` | String | Categorical Feature | 12 Indian cities (`Ahmedabad`, `Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Jaipur`, `Kolkata`, `Lucknow`, `Mumbai`, `Navi Mumbai`, `Pune`, `Thane`) |
| `payment_channel` | String | Categorical Feature | 4 channels (`Contactless`, `Mobile Banking`, `Online`, `POS`) |
| `distance_from_home_km` | Float | Numerical Feature | Distance from cardholder home address in km |
| `transactions_last_24h` | Integer | Numerical Feature | Number of transactions in preceding 24 hours |
| `average_spend_last_30d_inr` | Float | Numerical Feature | Cardholder 30-day average spend in INR |
| `international_transaction` | Binary (`0`/`1`) | Numerical Feature | Whether transaction occurred internationally |
| `card_present` | Binary (`0`/`1`) | Numerical Feature | Whether physical card was present |
| `is_fraud` | Binary (`0`/`1`) | Target | Fraud label (`0` = Legitimate, `1` = Potentially Fraudulent) |

### Dataset Limitations
- Completely synthetic 1,000-row academic dataset with only 50 positive examples (40 in training, 10 in testing).
- Lacks real-world cardholder sequence/velocity histories, device fingerprints, and merchant risk profiles.
- Does not represent live Indian banking fraud rates or distributions.

---

## 4. Technologies Used & TransactIQ Pages

- **Language:** Python 3.14
- **Data & Numerics:** Pandas, NumPy
- **Visualisation:** Plotly (interactive UI charts), Matplotlib & Seaborn (`outputs/` training figures)
- **Machine Learning & Serialisation:** Scikit-Learn, Joblib
- **Web Interface:** Streamlit (`app.py` — custom dark-navy fintech SaaS UI)

### TransactIQ Platform Sections
1. **Overview (`Transaction Intelligence Dashboard`):** Dynamic KPI cards from `dataset/transactions.csv` (`1,000` total, `950` legitimate, `50` fraud, `5.00%` rate) and 6 interactive Plotly visualizations.
2. **Fraud Detection (`Analyse a Transaction`):** Balanced two-column form with validation, sample presets, reset button, session-state persistence, and real-time inference via `models/fraud_detection_pipeline.pkl`.
3. **Transaction Explorer:** Search by `transaction_id`, multi-filter by city/category/channel/fraud status/amount range, and sort columns on the synthetic dataset.
4. **Analytics (`Transaction Analytics`):** Interactive fraud distribution across Indian cities, categories, channels, hours, amount comparison, international transactions, and card-present flags.
5. **Model Intelligence:** Genuine persisted evaluation metrics loaded from `outputs/model_evaluation_results.json` (comparison table, interactive confusion matrix, ROC curve, and feature importance).
6. **About TransactIQ:** Academic project metadata, stack, algorithms, and prototype disclaimer.

---

## 5. Data Preprocessing & Class Imbalance Handling

- **Train-Test Split:** Stratified 80/20 split (`test_size=0.20`, `random_state=42`, `stratify=y`) yielding **800 training records** (760 legitimate, 40 fraud) and **200 testing records** (190 legitimate, 10 fraud).
- **Leak-Free `ColumnTransformer` Pipeline:**
  - **Numerical Pipeline (8 features):** `SimpleImputer(strategy='median')` → `StandardScaler()`
  - **Categorical Pipeline (3 features):** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`
  - Fitted exclusively on `X_train` inside each Scikit-Learn `Pipeline`.
- **Class Imbalance Discussion:** Because 95% of transactions are legitimate, a naive all-zero classifier gets 95% accuracy while catching 0% of fraud. All three models use `class_weight='balanced'` so minority-class errors are weighted inversely proportional to class frequency.

---

## 6. Machine Learning Algorithms & Model Comparison

Three Scikit-Learn classifiers were trained on the identical 800-record training split and evaluated on the 200-record held-out test split in `train_model.py`:

| Algorithm | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`class_weight='balanced'`, `max_iter=1000`) | 0.7150 | 0.0727 | 0.4000 | 0.1231 | 0.5316 |
| **Decision Tree** (`class_weight='balanced'`, `max_depth=4`, `min_samples_leaf=5`) | **0.8150** | **0.1143** | **0.4000** | **0.1778** | **0.6279** |
| **Random Forest** (`class_weight='balanced'`, `n_estimators=200`, `max_depth=4`, `min_samples_leaf=5`) | 0.8150 | 0.0645 | 0.2000 | 0.0976 | 0.5858 |

### Evaluation Metrics Explained
- **Accuracy:** Overall proportion of correct predictions (insufficient alone under 19:1 imbalance).
- **Precision (`TP / (TP + FP)`):** Share of flagged transactions that are genuinely fraudulent (controls false alarms).
- **Recall (`TP / (TP + FN)`):** Share of actual fraudulent transactions caught by the model (critical to minimise missed fraud losses).
- **F1-score:** Harmonic mean balancing Precision and Recall.
- **ROC-AUC:** Threshold-independent ranking capability across all classification thresholds.

### Selected Final Model
The regularized **Decision Tree Classifier (`max_depth=4, min_samples_leaf=5, class_weight='balanced'`)** was selected because it achieved the **highest F1-score (0.1778)**, **highest ROC-AUC (0.6279)**, **highest Precision (0.1143)**, and **tied highest Fraud Recall (0.4000)** on the test split (TN=159, FP=31, FN=6, TP=4), outperforming Logistic Regression (51 FP) and Random Forest (only 0.2000 Recall) without relying on accuracy alone.

---

## 7. Project Folder Structure

```text
CASE STUDY  187/
│
├── dataset/
│   └── transactions.csv
│
├── models/
│   └── fraud_detection_pipeline.pkl
│
├── outputs/
│   ├── class_distribution.png
│   ├── transaction_amount_distribution.png
│   ├── fraud_by_category.png
│   ├── fraud_by_city.png
│   ├── fraud_by_hour.png
│   ├── fraud_by_payment_channel.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── model_evaluation_results.json
│
├── screenshots/
│   ├── main_dashboard.png
│   ├── legitimate_prediction.png
│   ├── fraud_prediction.png
│   └── model_comparison.png
│
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 8. Installation & Local Execution Instructions

### Step 1: Activate Virtual Environment (or Install Dependencies)
```bash
source .venv/bin/activate
# Or install into your environment:
pip install -r requirements.txt
```

### Step 2: Run the Training & Evaluation Script
```bash
python train_model.py
```
This script runs data cleaning, generates all EDA, evaluation, and feature-importance plots in `outputs/`, prints model metrics, and saves `models/fraud_detection_pipeline.pkl`.

### Step 3: Run the Streamlit Web Application
```bash
python -m streamlit run app.py
```

---

## 9. Model Saving, Loading & Sample Predictions

The complete preprocessing + classification `Pipeline` is saved with `joblib.dump()` to `models/fraud_detection_pipeline.pkl` and loaded at runtime in `app.py` via `joblib.load()` without retraining.

Verified predictions from the reloaded Joblib pipeline:
- **Sample 1 (Legitimate Pattern):** ₹880.50, `Groceries`, 14:00, `Mumbai`, `POS`, 6.5 km from home, 2 tx in 24h, ₹1,200.00 avg spend, domestic, card present → **`0 = Legitimate Transaction`** (Model estimated fraud probability: **21.35%**).
- **Sample 2 (Fraud-Risk Pattern):** ₹12,500.00, `Electronics`, 02:00, `Pune`, `Online`, 48.0 km from home, 6 tx in 24h, ₹850.00 avg spend, international, card not present → **`1 = Potentially Fraudulent Transaction`** (Model estimated fraud probability: **80.85%**).

*(Model probabilities reflect `class_weight='balanced'` estimates on a small synthetic dataset, not calibrated real-world fraud probabilities.)*

---

## 10. Limitations & Future Improvements

### Current Limitations
- Small synthetic dataset (1,000 rows, 50 fraud records in total, 10 in test) limits generalisation and causes high metric variance.
- `class_weight='balanced'` shifts predicted probabilities upward relative to the 5% base rate.
- No real-time cardholder velocity aggregates or external fraud rules.

### Future Scope
- Train on larger, chronologically ordered datasets with engineered spend-ratio and velocity features.
- Apply probability calibration (`CalibratedClassifierCV`) and business-cost threshold optimisation.
- Evaluate gradient-boosted models (e.g., XGBoost, LightGBM) with cross-validated hyperparameter tuning.

---

## 11. Deployment Readiness

All source code, dependencies (`requirements.txt`), trained pipeline (`models/fraud_detection_pipeline.pkl`), documentation, and `.gitignore` use portable paths and require no external databases or API secrets. This project is **ready for manual GitHub repository upload and Streamlit Community Cloud deployment after review**.
