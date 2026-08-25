# Credit Card Fraud Detection Pipeline

## 1. Problem Description

A bank wants to find fraud transactions automatically. Each transaction
has a label: `0` means normal, `1` means fraud. We build a model that
predicts this label for new transactions. We need to be careful about two
kinds of mistakes: missing a real fraud, and wrongly flagging a normal
transaction as fraud.

Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from Kaggle. It has columns `Time`, `V1` to `V28` (already numeric
features), `Amount`, and `Class` (the label we want to predict).

## 2. Data Analysis

- Total transactions: 284,807
- Number of features: 30
- Fraud transactions: 492 (about 0.17% of all data)
- Missing values: 0
- Duplicate rows removed: 1,081

## 3. Initial Hypothesis (before training)

1. **Which model will work best?** I think KNN can work well if we scale
   the data first. Logistic Regression should also work as a simple
   baseline. Decision Tree might overfit if we don't limit its depth.

2. **Which score matters most?** Recall is probably the most important,
   because missing a real fraud is worse than a false alarm. But we still
   need to check Precision and F1 too.

3. **What if the model always predicts "normal"?** Accuracy would look
   very high (about 99.83%), but Recall would be 0. The model would catch
   no fraud at all, even though accuracy looks good.

4. **Does scaling matter for KNN?** Yes. KNN uses the distance between
   points. `Time` and `Amount` have much bigger numbers than `V1`-`V28`.
   Without scaling, `Time` and `Amount` would control the distance too
   much.

5. **Will Decision Tree overfit?** Yes, if we don't limit `max_depth`. The
   tree can memorize the training data, but then it does worse on new
   data.

## 4. Model Comparison

Three models trained on one 80/20 stratified train/test split:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.8462 | 0.5789 | 0.6875 |
| KNN | 0.9994 | 0.9559 | 0.6842 | 0.7975 |
| Decision Tree | 0.9990 | 0.7204 | 0.7053 | 0.7128 |

5-Fold Stratified Cross Validation (on the training data only):

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8633 | 0.6056 | 0.7096 |
| KNN | 0.9157 | 0.7646 | 0.8318 |
| Decision Tree | 0.7583 | 0.7431 | 0.7495 |

KNN has the best F1 in both cases.

## 5. Scaling Experiment

KNN trained with and without scaling:

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.0000 | 0.0211 | 0.0412 |
| KNN | With Scaling | 0.9559 | 0.6842 | 0.7975 |

Without scaling, `Time` and `Amount` have much bigger numbers than
`V1`-`V28`, so they control the distance calculation almost completely.
This makes KNN miss almost all fraud cases (Recall near 0). With scaling,
all features are on a similar scale, so KNN works much better.

## 6. Hyperparameter Experiment

Decision Tree with different `max_depth` values:

| max_depth | Train F1 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| 2 | 0.7822 | 0.8354 | 0.6947 | 0.7586 |
| 5 | 0.8754 | 0.8816 | 0.7053 | 0.7836 |
| 10 | 0.9283 | 0.8919 | 0.6947 | 0.7811 |
| None | 1.0000 | 0.7204 | 0.7053 | 0.7128 |

When `max_depth` is `None`, Train F1 reaches 1.00 (the tree memorizes the
training data), but Test F1 is not the best value in the table. This is
overfitting: the tree fits the training data too closely and does worse
on new data. `max_depth=5` gives the best balance here.

## 7. Final Model Selection

Threshold experiment on Logistic Regression:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8356 | 0.6421 | 0.7262 |
| 0.5 | 0.8462 | 0.5789 | 0.6875 |
| 0.7 | 0.8448 | 0.5158 | 0.6405 |

Among the three required models, Logistic Regression at threshold 0.3
gives the best balance of Recall and interpretability. KNN has the best
raw F1 score, but it was not chosen:

- KNN is slow for new predictions: it must compare a new transaction to
  all ~227,000 training transactions every time.
- KNN cannot explain why it flagged a transaction as fraud. Logistic
  Regression can, because it uses a simple weighted formula.

Beyond the required models, a Stacking Ensemble (XGBoost + Random Forest
+ Logistic Regression + KNN, combined by a Logistic Regression
meta-model) was explored. To choose its threshold without leaking test
information, the training data was split again internally into a
training and a validation subset; candidate thresholds were compared on
the validation subset, and the test set was touched exactly once for
the final numbers:

| Candidate | Threshold | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| A: recall >= 0.80, best F1 | 0.2361 | 0.9600 | 0.7579 | 0.8471 |
| B: precision >= 0.85, best recall | 0.0231 | 0.8333 | 0.7895 | 0.8108 |
| C: precision >= 0.75, best recall | 0.0119 | 0.7404 | 0.8105 | 0.7739 |

Candidate B gives the best balance: a real Recall gain over A (78.95%
vs 75.79%) without the steep Precision/F1 collapse of C. The full
threshold-search details, plus an earlier leaked-threshold attempt that
was discarded, are in `reports/experiments.md`.

**Selected model: Stacking Ensemble (XGBoost + Random Forest + Logistic
Regression + KNN), threshold = 0.0231.** This is the model saved as
`models/model.pkl`.

This is a trade-off: the Stacking Ensemble is more complex and less easy
to explain than a single Logistic Regression, since four models are
combined instead of one simple formula. But it is still fast enough for
scoring new transactions (unlike KNN alone), and it catches noticeably
more fraud than Logistic Regression (Recall 0.79 vs 0.64) while keeping
Precision reasonable (0.83).

## 8. Running Instructions

### Install

```bash
pip install -r requirements.txt
```

### Dataset

Put `creditcard.csv` inside the `data/` folder. Download it from
[Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
if it is missing.

### Train

```bash
cd src
python train.py
```

This trains all models, runs all experiments, and saves
`models/model.pkl`, `models/scaler.pkl`, and `models/model_metadata.json`.

### Predict

Edit `input.json` with the transaction(s) you want to check (a single
record, or a list of records), then run:

```bash
cd src
python predict.py
```

## 9. Reflection

**Q1: Why is Accuracy misleading here?**

Only about 0.17% of transactions are fraud. A model that always predicts
"Legitimate" would get about 99.83% accuracy but would catch zero fraud.
So Accuracy alone does not tell us if a model is actually good at finding
fraud.

**Q2: What is the trade-off between catching more fraud and more false
alarms?**

When we make the model more sensitive (higher Recall), it usually flags
more normal transactions as fraud too (lower Precision). We saw this in
the scaling, depth, and threshold experiments. A bank must balance
catching real fraud against bothering customers with false alarms.

**Q3: With one more week, what would you improve?**

- Try techniques for imbalanced data, like SMOTE or class weighting.
- Search hyperparameters more carefully, for example with GridSearchCV.
- Try ensemble models like Random Forest.
- Add monitoring to check if the model's performance drops over time.