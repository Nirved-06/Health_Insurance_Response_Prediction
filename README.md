# Health Insurance Interest Response Prediction

A **Practical Machine Learning (PML)** project that predicts whether a customer will be interested in a recommended health insurance policy, so the sales team can call the most promising customers first.

> **Task:** binary classification: `Response` (1 = interested, 0 = not interested)
> **Data:** 50,882 customers, 14 columns (`train_Df64byy.csv`)
> **Best model:** Gradient Boosting, ROC-AUC **0.804** on the held-out test set

---

## Table of Contents
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Business Impact](#business-impact)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Author](#author)

---

## Business Problem
An insurance company cannot call every customer: calling is slow and expensive, and only about **24%** of customers are interested. The model assigns every customer a probability of interest so that the call list can be **ranked** and the budget spent where it matters most.

## Dataset

| Feature | Description |
|---|---|
| `ID` | Customer ID (dropped before modelling) |
| `City_Code`, `Region_Code` | Customer's city / region |
| `Accomodation_Type` | Owned or Rented house |
| `Reco_Insurance_Type` | Individual or Joint policy |
| `Upper_Age`, `Lower_Age` | Oldest and youngest person on the policy |
| `Is_Spouse` | Whether the applicants are married |
| `Health Indicator` | Health score (X1 to X9); 23% missing |
| `Holding_Policy_Duration`, `Holding_Policy_Type` | Existing policy details; 40% missing (customer has no policy) |
| `Reco_Policy_Cat` | Recommended policy category |
| `Reco_Policy_Premium` | Price of the recommended policy |
| **`Response`** | **Target:** 1 = interested, 0 = not interested |

The target is **imbalanced** (76% not interested vs 24% interested), so accuracy alone is misleading. ROC-AUC is used as the main metric.

> **Note:** the dataset is not included in this repository. Place the CSV at `data/health_insurance_survey.csv` (the path used in the notebook), or change the path in the `pd.read_csv(...)` cell.

## Approach

1. **Data understanding & EDA:** class balance, interest rate per policy category.
2. **Cleaning:** missing policy columns filled with `0` (no existing policy), missing `Health Indicator` set to a separate `X0` category, 821 extreme premiums capped with the IQR rule, categorical text encoded to numbers.
3. **Feature engineering:** `Region_Code` has 5,000+ values, so it is converted into two count features (`Region_Count`, `Region_Cat_Count`). `Region_Cat_Count` is the strongest feature.
4. **Split:** 80/20 stratified train-test split (40,705 / 10,177 rows).
5. **Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (`class_weight='balanced'`), plus GridSearch tuning of Gradient Boosting.
6. **Neural networks (Keras):** three ANNs, from a simple baseline to an improved model with class weights, one-hot encoding of `Reco_Policy_Cat`, dropout and early stopping.
7. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, ROC curve and a call-ranking (lift) analysis.

## Results

Test-set performance (10,177 customers):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.679 | 0.413 | 0.807 | 0.547 | 0.769 |
| Decision Tree | 0.703 | 0.437 | 0.812 | 0.568 | 0.785 |
| Random Forest | 0.712 | 0.445 | 0.803 | 0.572 | 0.796 |
| **Gradient Boosting** | **0.717** | **0.450** | 0.814 | **0.580** | **0.804** |
| GB (tuned) | 0.716 | 0.449 | 0.811 | 0.578 | 0.804 |
| ANN (Model 3) | 0.706 | 0.439 | **0.821** | 0.572 | 0.799 |

![Model comparison](images/model_comparison.png)

**Key findings**
- Gradient Boosting is the best model, but the ANN (Model 3) is almost identical (0.799 vs 0.804 ROC-AUC).
- Cross-validated ROC-AUC (5-fold): Decision Tree 0.773, Random Forest 0.783, Gradient Boosting 0.790, which matches the test results.
- Grid search did not improve the score, so the default configuration was already close to optimal.
- ANN Model 1 overfits when trained too long; ANN Model 2 stays at about 76% accuracy, which is the same as always predicting "not interested". ANN Model 3 fixes this with class weights, one-hot encoding and early stopping on validation loss.

![ANN Model 3 confusion matrix and ROC curve](images/roc_confusion_ann3.png)

## Business Impact

Ranking customers by predicted probability and calling only the top of the list:

| Customers called | Interested customers reached | Interested among those called |
|---|---|---|
| Top 10% | 25.0% | 60.1% |
| Top 20% | 44.6% | 53.5% |
| Top 30% | 62.9% | 50.3% |
| Top 50% | 87.1% | 41.8% |

Calling the top 20% reaches about **45% of all interested customers**, and about **54%** of the people called are interested, compared with 24% when calling at random.

![Targeting lift](images/targeting_lift.png)

## Project Structure

```
health-insurance-response/
├── Main.ipynb                 # Full analysis: EDA, cleaning, ML models, ANNs
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── health_insurance_survey.csv   # not committed; add your own copy
└── images/
    ├── model_comparison.png
    ├── roc_confusion_ann3.png
    └── targeting_lift.png
```

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
mkdir data   # then copy the CSV to data/health_insurance_survey.csv

# 5. Run the notebook
jupyter notebook Main.ipynb
```

Run all cells from top to bottom. The ANN section takes a few minutes on CPU.

## Limitations
- The target is **interest**, not an actual purchase, so real conversion may differ.
- The IQR premium cap and the region count features were calculated on the full dataset before the train-test split. For production they should be fitted on training data only (for example inside a scikit-learn `Pipeline`) and recalculated for every new batch of customers.
- ANN Models 1 and 2 were judged only by their loss and accuracy curves, so they are not in the metric table above.
- Precision is moderate (about 0.45) because the model is tuned to catch interested customers (recall about 0.81).

## Future Work
- Add income, claim history and past-contact data.
- Add probability calibration and choose the decision threshold from call cost and policy value.
- Explain predictions with SHAP / permutation importance.
- Wrap preprocessing and model in a single `Pipeline` and serve it with a small API or app.

## Author
**Jessy**, Final-year B.E./B.Tech student, Thakur College of Engineering and Technology, Mumbai
Practical Machine Learning (PML) course project
