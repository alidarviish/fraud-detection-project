# Credit Card Fraud Detection Pipeline

Detecting fraudulent credit card transactions in a dataset where only **0.17%** of
transactions are fraud.

| | |
|---|---|
| **Final model** | Stacking ensemble (XGBoost + Random Forest + Logistic Regression + KNN, with a Logistic Regression meta-model) |
| **Decision threshold** | 0.0231, chosen on a validation split, not on the test set |
| **Test results** | Precision **0.83** · Recall **0.79** · F1 **0.81** |
| **Baseline** (Logistic Regression, threshold 0.3) | Precision 0.84 · Recall 0.64 · F1 0.73 |

## Project Structure

```
fraud-detection-project/
├── src/
│   ├── data_prep.py       # loading, cleaning, splitting and scaling the data
│   ├── train.py           # trains the model and saves it to models/
│   └── predict.py         # scores the transactions in input.json
├── models/                # model.pkl, scaler.pkl, model_metadata.json
├── reports/
│   └── experiments.md     # full threshold-search write-up
├── input.json             # example transaction(s) for prediction
└── requirements.txt
```

The dataset is not included; see [Running Instructions](#8-running-instructions).

## 1. Problem Description

A bank wants to catch fraudulent transactions automatically. Each transaction
in the dataset is labeled `0` (normal) or `1` (fraud), and the goal is to
train a model that predicts this label for new transactions. Two kinds of
mistakes matter here: missing a real fraud case, and flagging a normal
transaction as fraud when it isn't.

Dataset: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
from Kaggle — `Time`, `V1` through `V28` (already numeric, PCA-transformed),
`Amount`, and `Class` as the label.

## 2. Data Analysis

- 284,807 transactions total, 30 features
- Only 492 are fraud — about 0.17% of the data
- No missing values
- 1,081 duplicate rows, removed before training

That 0.17% is the whole challenge of this project. Almost everything below
comes back to dealing with that imbalance one way or another.

## 3. Initial Hypothesis

Before training anything, here's what I expected:

- KNN should do well once the data is scaled, since it depends on distance
  between points. Logistic Regression is a solid simple baseline. Decision
  Tree will probably overfit if I don't limit its depth.
- Recall matters more than Precision here, because missing an actual fraud
  is worse than a false alarm — but Precision and F1 still need to be
  checked, a model that flags everything isn't useful either.
- With data this imbalanced, Accuracy is basically useless on its own. A
  model that always predicts "Legitimate" would score ~99.83% accuracy while
  catching zero fraud.
- Scaling should matter a lot for KNN specifically, since `Time` and
  `Amount` are on a completely different numeric scale than `V1`-`V28` and
  would otherwise dominate the distance calculation.
- Decision Tree will overfit without a `max_depth` limit — it can just
  memorize the training set.

## 4. Model Comparison

Three models, one 80/20 stratified train/test split:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.8462 | 0.5789 | 0.6875 |
| KNN | 0.9994 | 0.9559 | 0.6842 | 0.7975 |
| Decision Tree | 0.9990 | 0.7204 | 0.7053 | 0.7128 |

And with 5-fold stratified cross-validation on the training data:

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8633 | 0.6056 | 0.7096 |
| KNN | 0.9157 | 0.7646 | 0.8318 |
| Decision Tree | 0.7583 | 0.7431 | 0.7495 |

KNN comes out on top on F1 both times.

## 5. Scaling Experiment

Ran KNN with and without scaling to check the hypothesis from section 3:

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.0000 | 0.0211 | 0.0412 |
| KNN | With Scaling | 0.9559 | 0.6842 | 0.7975 |

Confirmed — without scaling, `Time` and `Amount` swamp the distance
calculation and KNN misses almost every fraud case (Recall near 0). Scaling
fixes that completely.

## 6. Hyperparameter Experiment

Decision Tree across a few `max_depth` values:

| max_depth | Train F1 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| 2 | 0.7822 | 0.8354 | 0.6947 | 0.7586 |
| 5 | 0.8754 | 0.8816 | 0.7053 | 0.7836 |
| 10 | 0.9283 | 0.8919 | 0.6947 | 0.7811 |
| None | 1.0000 | 0.7204 | 0.7053 | 0.7128 |

`max_depth=None` gets Train F1 to a perfect 1.00, but that's the tree just
memorizing the training data — Test F1 is actually the worst in the table.
`max_depth=5` is the sweet spot.

## 7. Final Model Selection

Threshold sweep on Logistic Regression:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8356 | 0.6421 | 0.7262 |
| 0.5 | 0.8462 | 0.5789 | 0.6875 |
| 0.7 | 0.8448 | 0.5158 | 0.6405 |

Of the three required models, Logistic Regression at threshold 0.3 is what I
went with. KNN technically has the higher F1, but it's not practical here:
it has to compare a new transaction against all ~227,000 training rows every
single time, and it can't explain *why* it flagged something the way a
weighted formula can.

I also went beyond the three required models and tried a Stacking Ensemble
(XGBoost + Random Forest + Logistic Regression + KNN, with a Logistic
Regression meta-model on top). Picking a threshold for this one took an
extra step to avoid leaking test information: I split the training data
again internally into a train/validation subset, compared candidate
thresholds on that validation subset, and only touched the test set once at
the very end for the final numbers.

| Candidate | Threshold | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| A: recall >= 0.80, best F1 | 0.2361 | 0.9600 | 0.7579 | 0.8471 |
| B: precision >= 0.85, best recall | 0.0231 | 0.8333 | 0.7895 | 0.8108 |
| C: precision >= 0.75, best recall | 0.0119 | 0.7404 | 0.8105 | 0.7739 |

I went with Candidate B. It picks up a real recall gain over A (78.95% vs
75.79%) without precision falling off a cliff the way it does at C. The full
threshold-search writeup, including an earlier attempt that turned out to be
leaking test information, is in `reports/experiments.md` if you want the
details.

**Selected model: the Stacking Ensemble (XGBoost + Random Forest + Logistic
Regression + KNN), threshold = 0.0231** — saved as `models/model.pkl`.

It's a harder model to explain than a plain Logistic Regression, since it's
four models feeding into a fifth one instead of one clean formula. But it's
still fast enough to score transactions in real time, and it catches
noticeably more fraud than Logistic Regression alone (Recall 0.79 vs 0.64)
while keeping Precision at a reasonable 0.83.

## 8. Running Instructions

```bash
pip install -r requirements.txt
```

Download `creditcard.csv` from
[Kaggle: mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and put it in the `data/` folder.

Train:

```bash
cd src
python train.py
```

This saves `models/model.pkl`, `models/scaler.pkl`, and
`models/model_metadata.json`.

Predict: edit `input.json` with the transaction(s) you want to check, then:

```bash
cd src
python predict.py
```

## 9. Reflection

Accuracy is misleading here because fraud makes up only ~0.17% of the data
— a model that just predicts "Legitimate" every time would still hit
~99.83% accuracy while catching literally zero fraud. So accuracy alone
tells you nothing about whether the model is actually doing its job.

There's also a real trade-off between catching more fraud and generating
more false alarms. Every experiment above shows the same pattern: push
Recall up and Precision comes down, because the model starts flagging more
normal transactions along the way. In practice a bank has to decide how much
of that trade-off it's willing to accept.

With more time, I'd want to try SMOTE or other imbalanced-data techniques
more seriously, run a proper GridSearchCV instead of the light tuning I did,
and add some kind of monitoring to catch performance drift once the model's
actually deployed.
