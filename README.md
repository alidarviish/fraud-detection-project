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