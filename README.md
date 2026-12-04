# CT107-3-3-TXSA – Group 13

Text Analytics and Sentiment Analysis group assignment.

## Files

| File | Description |
|---|---|
| `PartB_Kaemon.ipynb` | Part B code: EDA, pre-processing, 4 models, hyperparameter tuning |
| `Tweets.csv` | Part B dataset |

## Part B – Supervised Text Classification

**Dataset:** Twitter US Airline Sentiment (Kaggle, Crowdflower)
- 14,640 tweets, 3 classes: negative 62.7%, neutral 21.2%, positive 16.1%
- The classes are imbalanced, so **macro F1** is the main evaluation metric
- After removing duplicates and empty tweets: 14,407 tweets
- Train / test split: 80 / 20, stratified (11,525 / 2,882)

**Pre-processing:** lowercase, HTML unescape, remove @mentions and URLs, expand negations (didn't → did not), letters only, remove stop words but keep *not / no / nor*, Porter stemming, TF-IDF (unigrams + bigrams, min_df=2, 13,559 features)

**Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest

### Results

| Model | Macro F1 before tuning | Macro F1 after tuning | Accuracy after tuning |
|---|---|---|---|
| **Linear SVM** | 0.713 | **0.736** | **0.800** |
| Logistic Regression | 0.700 | 0.724 | 0.773 |
| Random Forest | 0.692 | 0.719 | 0.770 |
| Naive Bayes | 0.515 | 0.695 | 0.772 |

### Best hyperparameters

Tuned on the training set with 5-fold stratified cross-validation, scored by macro F1.

| Model | Search | Best parameters |
|---|---|---|
| Naive Bayes | GridSearchCV (10 combinations) | alpha=0.5, fit_prior=False |
| Logistic Regression | GridSearchCV (8) | C=1, class_weight='balanced' |
| Linear SVM | GridSearchCV (8) | C=0.1, class_weight='balanced' |
| Random Forest | RandomizedSearchCV (15 of 162) | n_estimators=100, max_depth=None, min_samples_split=5, max_features='log2', class_weight='balanced' |

### Per-class F1 after tuning

| Model | negative | neutral | positive |
|---|---|---|---|
| Naive Bayes | 0.862 | 0.543 | 0.680 |
| Logistic Regression | 0.852 | 0.610 | 0.710 |
| Linear SVM | 0.877 | 0.611 | 0.718 |
| Random Forest | 0.853 | 0.619 | 0.685 |

### Key findings (for Q4)

1. Linear SVM is the best model overall (highest macro F1 and accuracy) and is best on negative and positive tweets. Random Forest is slightly better on neutral tweets (F1 0.619 vs 0.611).
2. All models do best on negative and worst on neutral. Neutral tweets are most often misclassified as negative (e.g. 205 of 609 for Linear SVM), because the two classes share similar vocabulary.
3. All four models chose settings that correct the class imbalance (`class_weight='balanced'` or `fit_prior=False`). Naive Bayes improved the most (+0.18 macro F1) because, before tuning, it predicted almost every tweet as negative.

## Part B writing tasks

| Section | Owner |
|---|---|
| Code, Q1.2, Q2.1, Q2.3, Q3.2 | Kaemon |
| Q1.1 Dataset + literature review | TBC |
| Q2.2 Evaluation metrics + Q3.1 Hyperparameters | TBC |
| Q4 Critical analysis + report merging | TBC |
