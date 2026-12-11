<p align="center">
  <img src="images/banner.png" alt="Health Insurance Interest Prediction" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-0.804-0F8B8D" alt="ROC-AUC 0.804">
</p>

<p align="center">
  A <b>Practical Machine Learning (PML)</b> project that predicts whether a customer will be interested in a health insurance policy, so the sales team can call the most promising people first.
</p>

---

## 📑 Table of Contents
1. [Business Problem](#-business-problem)
2. [Highlights](#-highlights)
3. [Dataset](#-dataset)
4. [Exploratory Data Analysis](#-exploratory-data-analysis)
5. [Data Preparation & Feature Engineering](#-data-preparation--feature-engineering)
6. [Models](#-models)
7. [Results](#-results)
8. [Neural Network Experiments](#-neural-network-experiments)
9. [Business Impact](#-business-impact)
10. [Project Structure](#-project-structure)
11. [Getting Started](#-getting-started)
12. [Limitations & Future Work](#-limitations--future-work)
13. [Author](#-author)

---

## 🎯 Business Problem

An insurance company cannot call every customer: calling is slow and expensive, and only about **24%** of customers are interested. The goal is to build a classifier that predicts `Response` (**1 = interested, 0 = not interested**) and gives each customer a **probability**, so the call list can be ranked and the budget spent where it matters most.

## ✨ Highlights

| | |
|---|---|
| 🏆 **Best model** | Gradient Boosting, **ROC-AUC 0.804** on the test set |
| 📞 **Recall** | Finds about **81%** of interested customers |
| 📈 **Targeting** | Calling the **top 20%** reaches **45%** of all interested customers (54% of those called are interested vs 24% at random) |
| 🧠 **Models compared** | 4 classical ML models, 1 tuned model, 3 neural networks |
| 🧩 **Key feature idea** | Region code turned into count features, the strongest signal in the data |

---

## 🗂 Dataset

**50,882 customers, 14 columns** (`train_Df64byy.csv`). Each row is one customer.

| Feature | Description |
|---|---|
| `ID` | Customer ID (dropped before modelling) |
| `City_Code`, `Region_Code` | Customer's city / region |
| `Accomodation_Type` | Owned or Rented house |
| `Reco_Insurance_Type` | Individual or Joint policy |
| `Upper_Age`, `Lower_Age` | Oldest and youngest person on the policy |
| `Is_Spouse` | Whether the applicants are married |
| `Health Indicator` | Health score (X1 to X9); **23% missing** |
| `Holding_Policy_Duration`, `Holding_Policy_Type` | Existing policy details; **40% missing** (customer has no policy) |
| `Reco_Policy_Cat` | Recommended policy category |
| `Reco_Policy_Premium` | Price of the recommended policy |
| **`Response`** | **Target:** 1 = interested, 0 = not interested |

> **Note:** the dataset is not included in this repository. Place the CSV at `data/health_insurance_survey.csv` (the path used in the notebook) or change the path in the `pd.read_csv(...)` cell.

---

## 🔍 Exploratory Data Analysis

### The target is imbalanced
Only about one customer in four is interested. A model that always says "not interested" would be 76% accurate and useless, so **ROC-AUC, recall and F1** are used instead of accuracy.

<p align="center">
  <img src="images/eda_class_balance.png" alt="Class balance" width="45%">
</p>

### Interest depends strongly on the policy category
Category 1 is almost 0% interested, while category 15 is about 47%. This is why the category is treated as a **category, not a quantity**, in the neural network.

<p align="center">
  <img src="images/eda_policy_category.png" alt="Interest rate by policy category" width="85%">
</p>

---

## 🛠 Data Preparation & Feature Engineering

| Step | Treatment | Why |
|---|---|---|
| Missing policy data | Fill with `0` ("14+" becomes 15) | Missing means the customer has no existing policy |
| Missing health score | Separate category `X0` | Keeps the "unknown" information |
| Outliers | Cap 821 premiums at Q3 + 1.5 × IQR | Stops extreme values dominating |
| Encoding & scaling | Binary → 0/1, `StandardScaler` for linear / neural models | Models need numeric, comparable inputs |
| **Feature engineering** | `Region_Count`, `Region_Cat_Count`; drop `ID`, `Region_Code` | 5,000+ region values carry no numeric meaning, but their counts do |

`Region_Cat_Count` (customers with the same region **and** policy category) became the **strongest feature**:

<p align="center">
  <img src="images/eda_region_cat_count.png" alt="Interest rate vs Region_Cat_Count" width="50%">
</p>

The final model uses **13 features**: 11 original columns plus 2 count features. Data was split **80/20, stratified** (40,705 train / 10,177 test).

---

## 🤖 Models

| Model | Family | Main settings |
|---|---|---|
| Logistic Regression | Linear baseline | `class_weight='balanced'`, scaled inputs |
| Decision Tree | Single tree | `max_depth=6`, balanced |
| Random Forest | Bagging | 200 trees, `max_depth=12`, balanced |
| Gradient Boosting | Boosting | `HistGradientBoosting`, 300 iterations, lr 0.05, balanced |
| GB (tuned) | Boosting | Grid search: lr 0.05, 200 iterations, 63 leaf nodes |
| ANN Models 1 to 3 | Neural networks | See [Neural Network Experiments](#-neural-network-experiments) |

---

## 📊 Results

Test-set performance (10,177 customers):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.679 | 0.413 | 0.807 | 0.547 | 0.769 |
| Decision Tree | 0.703 | 0.437 | 0.812 | 0.568 | 0.785 |
| Random Forest | 0.712 | 0.445 | 0.803 | 0.572 | 0.796 |
| **Gradient Boosting** | **0.717** | **0.450** | 0.814 | **0.580** | **0.804** |
| GB (tuned) | 0.716 | 0.449 | 0.811 | 0.578 | 0.804 |
| ANN (Model 3) | 0.706 | 0.439 | **0.821** | 0.572 | 0.799 |

<p align="center">
  <img src="images/model_comparison.png" alt="Model comparison" width="90%">
</p>

**What the results say**
- 🌳 Tree models beat Logistic Regression (0.804 vs 0.769 ROC-AUC): label-like columns such as the policy category suit tree splits.
- ✅ 5-fold cross-validated ROC-AUC (Decision Tree 0.773, Random Forest 0.783, Gradient Boosting 0.790) matches the test ranking.
- ⚙️ Grid search gave no gain, so the default Gradient Boosting was already near its best.
- ⚖️ Accuracy is below the 76% "always no" guess on purpose: class weights trade accuracy for catching more interested customers.

---

## 🧠 Neural Network Experiments

| | Model 1: Baseline | Model 2: Advanced | Model 3: Improved |
|---|---|---|---|
| Layers | 64-32-16 | 32-16 | 64-32-16 |
| Regularisation | None | L2, BatchNorm, Dropout | Dropout 0.2 |
| Inputs | 13 scaled | 13 (unscaled) | 34 scaled (one-hot policy category) |
| Class weights | No | No | **Yes** |
| Stopping | None | On training loss | **On validation loss** |
| Outcome | Overfits | Stuck at ~76% accuracy | **ROC-AUC 0.799, recall 0.82** |

**Model 1 overfits** when trained too long (training loss falls while validation loss rises), and **Model 2** stays at 76.2% accuracy, the same as always predicting "not interested":

<p align="center">
  <img src="images/ann1_overfitting.png" alt="ANN 1 overfitting" width="38%">
  &nbsp;&nbsp;
  <img src="images/ann2_loss.png" alt="ANN 2 loss" width="38%">
</p>
<p align="center"><i>Left: Model 1 after extended training. Right: Model 2 loss.</i></p>

**Model 3** fixes this with class weights, one-hot encoding of `Reco_Policy_Cat` and early stopping on validation loss:

<p align="center">
  <img src="images/ann3_training_curves.png" alt="ANN 3 training curves" width="90%">
</p>

<p align="center">
  <img src="images/roc_confusion_ann3.png" alt="ANN 3 confusion matrix and ROC curve" width="90%">
</p>

The ANN and Gradient Boosting ROC curves almost overlap, so the neural network matches, but does not beat, the simpler tree model.

---

## 💼 Business Impact

Customers were ranked by predicted probability and only the top of the list was "called":

| Customers called | Interested customers reached | Interested among those called | Lift vs random (24%) |
|---|---|---|---|
| Top 10% | 25.0% | 60.1% | 2.5× |
| **Top 20%** | **44.6%** | **53.5%** | **2.2×** |
| Top 30% | 62.9% | 50.3% | 2.1× |
| Top 50% | 87.1% | 41.8% | 1.7× |

<p align="center">
  <img src="images/targeting_lift.png" alt="Targeting lift" width="70%">
</p>

---

## 📁 Project Structure

```
health-insurance-response/
├── Main.ipynb                      # EDA, cleaning, ML models, ANNs
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── health_insurance_survey.csv # not committed; add your own copy
└── images/                         # figures used in this README
```

## 🚀 Getting Started

```bash
# 1. Clone
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# 2. Virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
mkdir data                        # copy the CSV to data/health_insurance_survey.csv

# 5. Run
jupyter notebook Main.ipynb
```

Run all cells from top to bottom. The ANN section takes a few minutes on CPU.

## ⚠️ Limitations & Future Work

**Limitations**
- The target is *interest*, not an actual purchase.
- The premium cap and region counts were computed on the full dataset before the split; for production, fit them on training data only (for example in a scikit-learn `Pipeline`) and recompute counts for each new batch.
- ANN Models 1 and 2 were judged by curves only, so they are not in the metrics table.
- Precision is moderate (about 0.45) because the models favour recall.

**Future work**
- Add income, claim history and past-contact features.
- Calibrate probabilities and choose the call cut-off from call cost and policy value.
- Explain predictions with SHAP or permutation importance.
- Wrap preprocessing and model in one `Pipeline` and serve it through a small app or API.

## 👩‍💻 Author

**Jessy**: Final-year B.E./B.Tech student, Thakur College of Engineering and Technology, Mumbai
Practical Machine Learning (PML) course project

⭐ If you found this useful, consider starring the repository.
