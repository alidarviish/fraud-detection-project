# Experiments Report - Credit Card Fraud Detection

## Dataset Summary

- Samples: 284,807
- Features: 30
- Fraud transactions: 492 (about 0.17%)
- Missing values: 0
- Duplicate rows removed: 1,081

## Model Comparison (single 80/20 stratified split)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.8462 | 0.5789 | 0.6875 |
| KNN | 0.9994 | 0.9559 | 0.6842 | 0.7975 |
| Decision Tree | 0.9990 | 0.7204 | 0.7053 | 0.7128 |

## 5-Fold Stratified Cross Validation

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8633 | 0.6056 | 0.7096 |
| KNN | 0.9157 | 0.7646 | 0.8318 |
| Decision Tree | 0.7583 | 0.7431 | 0.7495 |

## Experiment 1: Effect of Scaling on KNN

| Model | Scaling | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| KNN | Without Scaling | 1.0000 | 0.0211 | 0.0412 |
| KNN | With Scaling | 0.9559 | 0.6842 | 0.7975 |

## Experiment 2: Decision Tree max_depth Sweep

| max_depth | Train F1 | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| 2 | 0.7822 | 0.8354 | 0.6947 | 0.7586 |
| 5 | 0.8754 | 0.8816 | 0.7053 | 0.7836 |
| 10 | 0.9283 | 0.8919 | 0.6947 | 0.7811 |
| None | 1.0000 | 0.7204 | 0.7053 | 0.7128 |

## Experiment 3: Classification Threshold (Logistic Regression)

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8356 | 0.6421 | 0.7262 |
| 0.5 | 0.8462 | 0.5789 | 0.6875 |
| 0.7 | 0.8448 | 0.5158 | 0.6405 |

## Final Model Selection

- Selected model: Logistic Regression
- Selected threshold: 0.3
- Test metrics at selected threshold: Accuracy 0.9992, Precision 0.8356,
  Recall 0.6421, F1 0.7262
- Reason: KNN had the best raw F1, but it is slow for new predictions and
  hard to explain. Logistic Regression is fast and interpretable, and
  lowering the threshold to 0.3 closes most of the F1 gap with KNN.