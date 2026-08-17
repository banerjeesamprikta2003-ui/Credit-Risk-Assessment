# Credit Risk Assessment & Delinquency Prediction

> **An end-to-end machine learning project for identifying customers at risk of credit delinquency, explaining model predictions with SHAP, and translating insights into an actionable collections strategy.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-red)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## Project Overview

Credit delinquency is an important risk-management problem for banks and lending institutions. If customers who are likely to miss future payments can be identified early, the collections team can intervene through repayment reminders, counselling, payment-plan support, or closer account monitoring.

This project develops an **end-to-end credit-risk classification workflow** to predict whether a customer is likely to have a delinquent account.

The project covers:

- Exploratory Data Analysis (EDA)
- Data-quality assessment
- Missing-value treatment
- Categorical-data cleaning
- Feature engineering
- Class-imbalance handling
- Logistic Regression
- Random Forest
- XGBoost
- Stratified cross-validation
- ROC-AUC and classification metrics
- SHAP explainability
- Business recommendations
- Responsible-AI considerations
- AI-enabled collections strategy design

The project was completed as part of the **Forage GenAI Powered Data Analytics Job Simulation**, with the business case framed around improving the collections strategy for **Geldium**.

---

## Business Problem

The central question of the project is:

> **Can customer financial behaviour and account characteristics be used to identify customers at elevated risk of delinquency early enough for the collections team to intervene?**

The analysis also addresses several supporting questions:

1. What data-quality issues could affect the reliability of a delinquency model?
2. Which customer characteristics are associated with higher risk?
3. How should missing financial information be handled?
4. How should the class imbalance between delinquent and non-delinquent customers be addressed?
5. Which classification model performs best?
6. Can individual predictions be explained to business users?
7. How can model insights be converted into a practical collections strategy?
8. What fairness and responsible-AI controls are required before operational use?

---

## Dataset

### Source

The dataset was provided as part of the **Forage GenAI Powered Data Analytics Job Simulation**.

### Dataset Size

- **500 customer records**
- **19 original variables**
- Binary target variable: `Delinquent_Account`

### Target Distribution

| Class | Meaning | Records | Share |
|---|---|---:|---:|
| 0 | Non-delinquent | 420 | 84% |
| 1 | Delinquent | 80 | 16% |

The dataset is therefore **imbalanced**, with approximately **5.25 non-delinquent customers for every delinquent customer**.

### Main Variables

| Category | Variables |
|---|---|
| Customer profile | `Age`, `Employment_Status`, `Location` |
| Financial position | `Income`, `Credit_Score`, `Credit_Utilization`, `Loan_Balance`, `Debt_to_Income_Ratio` |
| Account characteristics | `Account_Tenure`, `Credit_Card_Type` |
| Payment behaviour | `Missed_Payments`, `Month_1` to `Month_6` |
| Target | `Delinquent_Account` |
| Identifier | `Customer_ID` |

The monthly payment-history variables record whether payments were **On-time, Late, or Missed**.

---

## Data Quality Assessment

EDA identified several issues that needed to be handled before modelling.

### Missing Values

| Variable | Missing Values | Missing % |
|---|---:|---:|
| `Income` | 39 | 7.8% |
| `Loan_Balance` | 29 | 5.8% |
| `Credit_Score` | 2 | 0.4% |

### Inconsistent Employment Labels

`Employment_Status` contained inconsistent labels such as:

- `EMP`
- `Employed`
- `employed`
- `retired`
- `Self-employed`
- `Unemployed`

These labels were standardized before model training.

### Credit Utilization Anomalies

A small number of customers had `Credit_Utilization > 1.0`, indicating reported utilization above 100%.

Instead of simply deleting these records:

1. an `over_limit` indicator was created, and
2. the modelling value of `Credit_Utilization` was capped at `1.0`.

This retains the information that a customer exceeded the credit limit while preventing extreme values from dominating the model.

---

## Exploratory Data Analysis

EDA was used both to understand customer risk patterns and to assess whether the dataset contained useful predictive signal.

### Weak Linear Relationships

Most numerical features showed only weak Pearson correlations with delinquency.

Approximate correlations with `Delinquent_Account` were:

| Variable | Correlation |
|---|---:|
| Income | 0.045 |
| Credit Score | 0.035 |
| Debt-to-Income Ratio | 0.034 |
| Credit Utilization | 0.034 |
| Age | 0.023 |
| Missed Payments | -0.026 |
| Account Tenure | -0.040 |

This was important because variables such as credit utilization, missed payments, and credit score would normally be expected to show clearer relationships with credit risk.

### Counterintuitive Patterns

EDA also revealed that:

- delinquent customers had slightly higher average credit scores,
- delinquent customers had slightly higher average income,
- delinquency did not increase consistently with the number of missed payments,
- several expected credit-risk relationships were weak or non-monotonic.

These findings suggested that the dataset is **small and noisy**, which later became important when interpreting test-set performance.

---

## Data Preprocessing

### 1. Remove Identifier

`Customer_ID` was removed because it is a unique identifier rather than a meaningful predictive feature.

### 2. Standardize Employment Status

Employment-status labels were converted to a consistent format and duplicate spellings were merged.

### 3. Missing-Value Imputation

Different imputation strategies were used depending on the variable.

#### Income

Missing income values were filled using the **median income within each employment-status group**.

This was preferred over a global mean because income is often skewed and varies by employment type.

#### Loan Balance

Missing loan balances were filled using the **median loan balance within each credit-card-type group**.

#### Credit Score

Only two values were missing, so **median imputation** was used.

### 4. Missingness Indicators

Two additional features were created:

- `Income_missing`
- `LoanBalance_missing`

These retain information about whether the original financial value was missing.

---

## Feature Engineering

Several additional features were created.

### `over_limit`

Binary indicator equal to 1 when the original credit utilization exceeded 100%.

### `Total_Missed_Months`

Counts the number of `Missed` payment records across `Month_1` to `Month_6`.

### `Total_Late_Months`

Counts the number of `Late` payment records across `Month_1` to `Month_6`.

### Credit Utilization Capping

`Credit_Utilization` was capped at `1.0`, while the `over_limit` indicator retained the information that the account had exceeded its available credit.

---

## Categorical Encoding

Categorical variables were converted into numerical values using `LabelEncoder` in the current implementation.

This made the variables usable by the selected classification models.

> **Production improvement:** nominal variables such as location and employment status should ideally be handled using a `ColumnTransformer` with one-hot encoding rather than assigning arbitrary numerical order.

---

## Train-Test Strategy

The data was split into:

- **80% training data**
- **20% testing data**

The split used:

- `random_state=42` for reproducibility
- stratification using the target variable

The untouched test set contained:

- 84 non-delinquent customers
- 16 delinquent customers

---

## Handling Class Imbalance

Two imbalance-handling approaches were explored.

### Class-Weighted Models

The initial modelling notebook used class weighting to give greater importance to the minority delinquent class.

### SMOTE

The improved modelling notebook used **SMOTE — Synthetic Minority Over-sampling Technique**.

Before SMOTE:

| Class | Training Records |
|---|---:|
| Non-delinquent | 336 |
| Delinquent | 64 |

After SMOTE:

| Class | Training Records |
|---|---:|
| Non-delinquent | 336 |
| Delinquent | 336 |

The final test set was **not oversampled**.

---

## Models Used

Three models were compared.

### Logistic Regression

Used as the interpretable baseline.

**Why it was included:**

- appropriate for binary classification,
- easy to explain using coefficients,
- widely used as a baseline in credit-risk problems,
- helps determine whether more complex models actually add value.

### Random Forest

Used to capture nonlinear relationships and feature interactions.

**Why it was included:**

- suitable for tabular data,
- handles nonlinear relationships,
- relatively robust,
- provides feature-importance estimates.

### XGBoost

Used as the main gradient-boosting model.

**Why it was included:**

- strong algorithm for structured/tabular data,
- captures nonlinear interactions,
- works well with complex feature relationships,
- integrates naturally with SHAP for model explainability.

---

## Evaluation Metrics

Because the dataset is imbalanced, **accuracy alone is not a reliable metric**.

The project evaluates:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

For a delinquency-detection use case, **recall for the delinquent class is especially important**, because a false negative means the model fails to identify a genuinely high-risk customer.

---

## Cross-Validation Results

The improved notebook applied 10-fold stratified cross-validation to the SMOTE-resampled training data.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.783 | 0.797 | 0.768 | 0.780 | 0.855 |
| Random Forest | 0.873 | 0.879 | **0.869** | 0.872 | 0.947 |
| XGBoost | **0.875** | **0.889** | 0.863 | **0.873** | **0.949** |

XGBoost produced the strongest overall cross-validation results, closely followed by Random Forest.

### Validation Caution

In the current experimental notebook, SMOTE is applied **before** cross-validation.

This can make cross-validation performance optimistic because synthetic observations generated from the same training records can appear across different folds.

A production-quality version should apply SMOTE **inside an `imblearn` pipeline**, so oversampling occurs separately within each training fold.

---

## Holdout Test Results

Performance on the untouched 20% test set was much weaker.

| Model | Accuracy | Delinquent Precision | Delinquent Recall | Delinquent F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.76 | **0.21** | **0.19** | **0.20** | **0.469** |
| Random Forest | **0.79** | 0.14 | 0.06 | 0.09 | 0.442 |
| XGBoost | 0.77 | 0.18 | 0.12 | 0.15 | 0.422 |

### Interpretation

The overall accuracy appears reasonably high because **84% of test customers are non-delinquent**.

However:

- minority-class recall remained low,
- ROC-AUC stayed below 0.50,
- the models did not generalize strongly to unseen data.

Therefore, the current model should be treated as a **learning and analytical prototype rather than a production-ready credit decision model**.

This result is consistent with the EDA, which showed weak and sometimes counterintuitive relationships between the available features and delinquency.

An important learning from this project is that **better algorithms cannot compensate for weak predictive signal in the underlying data**.

---

## SHAP Explainability

SHAP — **SHapley Additive exPlanations** — was used with XGBoost to explain model behaviour.

Three SHAP visualizations were used:

1. **Beeswarm plot** — global direction and impact of features
2. **Feature-importance bar plot** — average absolute SHAP contribution
3. **Waterfall plot** — explanation of an individual customer prediction

### Global SHAP Drivers

The most influential variables in the fitted XGBoost model included:

1. Income
2. Age
3. Credit Utilization
4. Credit Score
5. Account Tenure
6. Debt-to-Income Ratio
7. Loan Balance
8. Monthly payment-history variables

The project report recorded average absolute SHAP importance of approximately:

- **Income: 0.32**
- **Age: 0.29**
- **Credit Utilization: 0.29**

### Individual Prediction Example

For one customer, the SHAP waterfall explanation showed:

**Factors increasing predicted delinquency risk**

- Missed Payments: `+0.22`
- Credit Utilization: `+0.14`
- Location: `+0.12`

**Factors decreasing predicted delinquency risk**

- Account Tenure: `-0.45`
- Credit Card Type: `-0.32`
- Loan Balance: `-0.17`
- Age: `-0.14`

This demonstrates how explainability can help analysts understand *why* the model produced a particular risk score instead of treating the model as a black box.

---

## Business Recommendations

The modelling and SHAP analysis were translated into an actionable collections strategy.

### Early Credit Utilization Monitoring

A proposed intervention is to identify customers whose credit utilization exceeds approximately **80%** and trigger proactive support such as:

- repayment reminders,
- financial counselling,
- account monitoring,
- repayment-plan assistance,
- credit exposure review where appropriate.

### Payment-History Monitoring

Customers with repeated late or missed payments can be prioritized for early contact before repayment problems become more severe.

### New-Customer Monitoring

Shorter account tenure appeared as an influential feature in the fitted model, suggesting that newer customers may require closer monitoring until a longer repayment history is available.

### Pilot Strategy

The project proposes testing interventions through a time-bound pilot rather than immediately automating high-impact financial decisions.

Possible pilot objectives include:

- improving collections-team prioritization,
- increasing early customer engagement,
- reducing delinquency among targeted customers,
- measuring whether interventions actually improve repayment behaviour.

---

## Proposed AI-Enabled Collections Workflow

The management presentation extends the predictive model into a proposed decision-support workflow:

**Customer Data → Risk Model → Risk Score → Explainability → Human Review → Targeted Intervention → Outcome Monitoring**

The proposed system would:

1. ingest customer financial and payment information,
2. estimate delinquency risk,
3. use SHAP to explain the main drivers,
4. allow human agents to review the recommendation,
5. trigger appropriate supportive outreach,
6. monitor outcomes and use feedback to improve future decisions.

The project **proposes** this AI-enabled workflow; it does not claim that a fully autonomous production agent was deployed.

---

## Responsible AI Considerations

Credit-risk models can affect access to financial services, so model performance alone is not enough.

### Fairness

Model performance should be monitored across relevant customer groups to identify disproportionate errors.

### Proxy Variables

Variables such as location may indirectly encode sensitive socioeconomic information and should be reviewed carefully before production use.

### Explainability

SHAP provides transparent feature-level explanations for both global and individual predictions.

### Human Oversight

The model should support analysts rather than make irreversible financial decisions without review.

### Supportive Interventions

Risk scores should be used to enable early assistance and responsible collections rather than automatically trigger punitive treatment.

---

## Tools & Technologies

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| scikit-learn | Preprocessing, modelling, validation, metrics |
| imbalanced-learn | SMOTE |
| XGBoost | Gradient-boosting classification |
| SHAP | Model explainability |
| Jupyter Notebook | Interactive model development |
| Excel / openpyxl | Dataset storage and reading |
| PowerPoint | Management presentation |
| Word / PDF | Analytical and business reporting |

---

## Project Workflow

```text
Raw Customer Data
        |
        v
Exploratory Data Analysis
        |
        v
Data Quality Assessment
        |
        v
Categorical Cleaning
        |
        v
Missing-Value Imputation
        |
        v
Feature Engineering
        |
        v
Train-Test Split
        |
        v
Class-Imbalance Handling
        |
        v
Logistic Regression
Random Forest
XGBoost
        |
        v
Model Evaluation
        |
        v
SHAP Explainability
        |
        v
Business Recommendations
        |
        v
Responsible AI & Collections Strategy
```

---

## Repository Structure

```text
Credit Risk assessment/
│
├── Delinquency_prediction_dataset.xlsx
│
├── EDA.py
│
├── Models.ipynb
├── Models_better.ipynb
│
├── Models.html
│
├── SHAP Analysis.docx
├── SHAP Analysis.pdf
│
├── Task2 Modelling.pdf
│
├── Management_Presentation.pptx
│
├── Updated_Business_Summary_Report.pdf
│
├── Updated_Dataset_Description_Guide.pdf
│
├── EDA_Example_Answer.docx
├── Imputation_Guide_Handout.docx
│
└── supporting templates and reference files
```

### Core Files

- **`EDA.py`** — exploratory analysis, missing-value checks, correlations, anomalies, and imputation logic
- **`Models.ipynb`** — initial model-development notebook
- **`Models_better.ipynb`** — improved modelling workflow with SMOTE and stratified cross-validation
- **`SHAP Analysis.pdf`** — global and local model-explainability interpretation
- **`Updated_Business_Summary_Report.pdf`** — final business insights and collections recommendations
- **`Management_Presentation.pptx`** — management-facing AI collections-strategy presentation
- **`Updated_Dataset_Description_Guide.pdf`** — dataset and column definitions

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 4. Install the required libraries

```bash
pip install pandas numpy matplotlib scikit-learn xgboost imbalanced-learn shap openpyxl jupyter
```

### 5. Update the dataset path if required

The current notebooks were developed using a local Windows path.

For a GitHub-ready version, replace the absolute path with a relative path such as:

```python
df = pd.read_excel("Delinquency_prediction_dataset.xlsx")
```

### 6. Run the analysis

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
Models_better.ipynb
```

For the initial EDA workflow, run:

```bash
python EDA.py
```

---

## Key Project Learnings

This project demonstrates several practical data-science lessons:

- imbalanced classification requires more than accuracy,
- preprocessing decisions should reflect business context,
- missingness itself can contain useful information,
- feature engineering can convert raw payment history into clearer behavioural indicators,
- cross-validation must be designed carefully when using oversampling,
- model explainability is especially important in financial applications,
- strong training performance does not guarantee generalization,
- weak data signal cannot be fixed simply by using a more complex model,
- business recommendations should be tied to measurable operational actions,
- credit-risk models require fairness checks and human oversight.

---

## Limitations

The current project has several important limitations.

### Small Dataset

Only 500 customer observations are available.

### Weak Predictive Signal

EDA and holdout testing indicate that the available variables do not strongly separate delinquent and non-delinquent customers.

### Class Imbalance

Only 16% of observations belong to the delinquent class.

### SMOTE and Cross-Validation Design

The current improved notebook applies SMOTE before cross-validation, which can produce optimistic CV estimates.

### Label Encoding

Nominal categorical variables are label-encoded, which may introduce artificial ordering.

### Logistic Regression Scaling

The notebook produced convergence warnings, suggesting that numerical scaling should be added for Logistic Regression.

### No Hyperparameter Optimization

The project uses manually chosen model parameters rather than systematic tuning.

### No Probability Calibration or Threshold Optimization

The default classification threshold is used even though a credit-risk use case may require a recall-focused operating threshold.

### Prototype Dataset

The dataset is appropriate for learning and workflow demonstration but is too small for a real-world production credit-risk system.

---

## Future Improvements

A stronger next version could include:

1. Use a larger and more realistic credit-risk dataset.
2. Build an `imblearn` pipeline so SMOTE happens inside each CV training fold.
3. Use `ColumnTransformer` with one-hot encoding for nominal categories.
4. Standardize numerical features for Logistic Regression.
5. Tune hyperparameters using stratified cross-validation.
6. Optimize the classification threshold based on business costs.
7. Add Precision-Recall AUC, which is useful for imbalanced classification.
8. Calibrate predicted probabilities.
9. Test temporal validation if dated customer histories become available.
10. Add fairness metrics across appropriate customer groups.
11. Monitor model drift and performance after deployment.
12. Build a lightweight API or dashboard for risk scoring and SHAP explanations.

---

## Final Conclusion

The project successfully demonstrates the **complete analytical workflow** of a credit-risk problem: from raw customer data and data-quality assessment to modelling, explainability, business recommendations, and responsible-AI considerations.

Although XGBoost and Random Forest showed strong performance on the resampled training data, performance on the untouched test set revealed that the available dataset contains limited predictive signal.

This is an important result rather than simply a modelling failure: it demonstrates why a data scientist must validate whether a model genuinely generalizes before recommending deployment.

The final outcome of the project is therefore not only a classifier, but a broader **credit-risk decision-support framework** that combines:

- machine learning,
- explainability,
- business strategy,
- human oversight, and
- responsible AI.

---

## Author

**Samprikta Banerjee**

Completed as part of the **Forage GenAI Powered Data Analytics Job Simulation**  
**Certificate of Completion: August 4, 2026**

---

## Disclaimer

This project is intended for **educational and portfolio purposes**. The dataset and results should not be used to make real lending or collections decisions without substantially stronger validation, fairness testing, governance, and production controls.
