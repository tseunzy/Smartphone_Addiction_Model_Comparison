# Smartphone Addiction Prediction

A supervised machine learning project that predicts whether a smartphone
user is addicted based on their daily behavioral patterns. Six classification
models are trained, evaluated side-by-side, and the top two are fine-tuned
with GridSearchCV to find the best performing approach.

---

## Problem Statement

Smartphone addiction is a growing concern affecting sleep, productivity,
and mental health. This project builds a binary classifier that flags
at-risk users using measurable usage data — no surveys or self-reporting
needed beyond the initial dataset.

---

## Dataset

**File:** `Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv`  
**Rows:** 7,500 users  
**Target:** `addicted_label` — 0 (Not Addicted) / 1 (Addicted)

### Features & Description


1. `daily_screen_time_hours` | Total screen time per day 
2. `social_media_hours` | Hours on social media 
3. `gaming_hours` | Hours spent gaming 
4. `work_study_hours` | Hours on productive tasks 
5. `sleep_hours` | Hours of sleep per night 
6. `notifications_per_day` | Notifications received daily 
7. `app_opens_per_day` | Number of app launches per day 
8. `weekend_screen_time` | Screen time on weekends 
9. `stress_level` | Self-reported stress: Low / Medium / High 
10. `academic_work_impact` | Phone impact on academics: Yes / No 

---

## Models Compared

1. Logistic Regression | Linear baseline 
2. Decision Tree | Tree-based 
3. Support Vector Machine (RBF) | Kernel-based 
4. K-Nearest Neighbors | Distance-based 
5. Random Forest | Ensemble (bagging) 
6. Gradient Boosting | Ensemble (boosting)

---

## Workflow

1. **Load & Inspect** — shape, dtypes, null check, class distribution
2. **Preprocessing** — encode `stress_level` and `academic_work_impact`,
   drop ID/redundant columns, 80/20 stratified split, StandardScaler
3. **Train all 6 models** on scaled data
4. **Evaluate** — Accuracy, Precision, Recall, F1, ROC AUC
5. **Visualize** — Confusion matrices (2×3 grid), ROC curves overlay
6. **Hyperparameter tuning** — GridSearchCV on
   Random Forest and Gradient Boosting
7. **Final prediction** — best model scores a new sample user

---

## Evaluation Metrics

- **Accuracy** — overall correct predictions
- **Precision** — how many predicted-addicted users truly are addicted
- **Recall** — how many actual addicted users we correctly caught
- **F1 Score** — balance of precision and recall (primary metric)
- **ROC AUC** — class separability across all thresholds

---

## Key Findings

- Tree-based ensemble models (Random Forest, Gradient Boosting) outperform
  linear and distance-based models on this dataset
- `daily_screen_time_hours`, `app_opens_per_day`, and `social_media_hours`
  are the strongest predictors
- Hyperparameter tuning via GridSearchCV further improves the top models

---

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
