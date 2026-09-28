# CreditGuard — Calibrated & Explainable Credit Default Prediction

An end-to-end machine-learning project for credit-default risk modelling,
with emphasis on leakage-safe validation, class imbalance, calibrated
probabilities, explainability and risk-based customer prioritization.

## Project Motivation

The project began as a 500-customer credit-risk job simulation.
An audit of the original workflow identified weak predictive signal and
validation issues, including preprocessing before splitting and SMOTE
before cross-validation.

I therefore rebuilt the modelling framework on the UCI Default of Credit
Card Clients dataset containing 30,000 customers, focusing on a more
rigorous and reproducible ML workflow.

## Problem

Predict whether a credit-card customer will default in the next month
using demographic, credit-limit, repayment-history, bill and payment data.

## Dataset

- 30,000 customers
- 23 original explanatory variables
- Binary next-month default target
- Six months of repayment status
- Six months of bill amounts
- Six months of payment amounts

Source: UCI Default of Credit Card Clients dataset.

## Pipeline

Raw data
→ Data audit
→ Domain-based feature engineering
→ Stratified train/test split
→ Leakage-safe preprocessing
→ Model benchmarking
→ Class-imbalance experiments
→ Hyperparameter tuning
→ Probability calibration
→ Threshold optimization
→ Final held-out evaluation
→ SHAP explainability
→ Subgroup diagnostics
→ Risk-decile / lift analysis

## Feature Engineering

Behavioural features included:

- Number of delayed months
- Maximum delay severity
- Recent delay severity
- Average bill amount
- Average payment amount
- Bill/payment volatility
- Average and maximum utilization proxies
- Payment-to-bill ratio
- Number of zero-payment months
- Recent bill and payment changes

## Models

Compared:

- DummyClassifier
- Logistic Regression
- Random Forest
- XGBoost

Class imbalance strategies:

- No adjustment
- Class weighting
- SMOTE inside CV folds

Class weighting was retained because it produced better/comparable
minority-class performance without requiring synthetic observations.

## Validation

- Stratified train/test split
- 5-fold stratified cross-validation
- Final test set held out from model selection
- Primary metrics:
  - ROC-AUC
  - PR-AUC
  - Precision
  - Recall
  - F1

## Final Model

Selected model: XGBoost

Probability calibration: Sigmoid

Decision threshold: 0.3153

### Held-Out Test Results

| Metric | Score |
|---|---:|
| Accuracy | 0.7953 |
| Precision | 0.5358 |
| Recall | 0.5584 |
| F1 | 0.5469 |
| ROC-AUC | 0.7828 |
| PR-AUC | 0.5632 |
| Brier Score | 0.1348 |

Probability calibration reduced the Brier score substantially while
preserving ranking performance.

## Threshold Optimization

At the default threshold of 0.50:

- Precision: 0.6472
- Recall: 0.3843
- F1: 0.4823

At the CV-selected threshold of 0.3153:

- Precision: 0.5358
- Recall: 0.5584
- F1: 0.5469

The lower operating threshold improved default detection at the expected
cost of additional false positives.

## Explainability

TreeSHAP was applied after model selection.

The strongest global drivers included:

1. Maximum delay severity
2. Number of delayed months
3. Recent repayment status
4. Maximum utilization proxy
5. Credit limit

The model primarily relied on repayment distress, credit utilization,
credit exposure and payment behaviour.

SHAP results describe model behaviour and should not be interpreted as
causal effects.

## Business Prioritization

Risk-ranking analysis showed:

- Top 10% highest-risk customers captured 31.73% of observed defaults
- Top 10% lift: 3.17×
- Top 20% highest-risk customers captured 51.09% of observed defaults
- Top 20% lift: 2.55×

This demonstrates how predicted risk could support limited-capacity
manual review or collections prioritization.

## Robustness and Fairness Diagnostics

Performance was examined across sex, education, marital-status and age
groups using:

- Recall
- False-positive rate
- False-negative rate
- ROC-AUC
- PR-AUC

Major subgroups showed broadly comparable performance, while very small
groups were treated as insufficient for reliable conclusions.

These are diagnostic checks rather than proof of fairness.

## Key Lessons

- Accuracy alone is misleading in imbalanced credit-risk problems.
- Leakage-safe validation can materially change apparent model quality.
- SMOTE should not be applied automatically.
- Probability quality and ranking quality are different problems.
- The classification threshold is a business decision, not necessarily 0.5.
- Explainability should follow validation, not substitute for it.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn,
SHAP, Matplotlib, Jupyter, Git.
