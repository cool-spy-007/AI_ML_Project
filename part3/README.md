# Part 3 — Advanced Modeling: Ensembles, Tuning, and Full ML Pipeline

Builds on the train/test split and scaled features produced in Part 2 to train,
tune, and serialize ensemble classifiers for predicting Attrition.

## Files in this submission
```
part3_ensembles.ipynb   Notebook with ensemble, pipeline, tuning, and serialization code
best_model.pkl          Serialized, tuned Random Forest pipeline (joblib)
model_summary.csv       Final summary comparison table (also reproduced below)
requirements.txt
```
(Depends on `X_train.csv`, `X_test.csv`, `y_clf_train.csv`, `y_clf_test.csv`,
`X_train_scaled.npy`, `X_test_scaled.npy` produced by `part2_models.ipynb`.)

## What was done, and what was found

**Task 1 — Unconstrained Decision Tree** (`max_depth=None`): train accuracy ≈
1.00, test accuracy ≈ 0.75 — a train/test gap of ≈ 0.25, a textbook sign of
**overfitting**. Decision trees are high-variance models because they fit the
training data **greedily**: at each node they pick the locally-best split
without ever revisiting or correcting earlier decisions, so a fully-grown tree
can carve out a leaf for nearly every training row, including its noise.

**Task 2 — Controlled Decision Tree** (`max_depth=5, min_samples_split=20`):
train accuracy ≈ 0.89, test accuracy ≈ 0.81 — a much smaller ≈ 0.08 gap.
`max_depth` limits how deep the tree can grow (reduces variance at some cost to
bias); `min_samples_split=20` prevents splitting a node with fewer than 20
samples, avoiding splits driven by noise in small subgroups. The controlled
tree generalizes clearly better than the unconstrained one.

**Task 3 — Gini vs Entropy** (`max_depth=5` for both): test accuracy 0.816
(Gini) vs 0.823 (Entropy) — very close, as expected since both are similar
impurity measures.
- Gini impurity = 1 − Σ pᵢ²
- Entropy = −Σ pᵢ · log2(pᵢ)
- A node with **Gini = 0** is perfectly pure: every sample in that node belongs
  to the same class.

**Task 4 — Random Forest** (`n_estimators=100, max_depth=10`): train accuracy ≈
0.98, test accuracy ≈ 0.88, **AUC ≈ 0.71**. Top-5 features by importance:
`OverTime_Yes`, `Age`, `TotalWorkingYears`, `DailyRate`, `MonthlyRate`.

Random Forest feature importance is the **average reduction in Gini impurity**
contributed by a feature, averaged across every split that uses it, across all
trees. This differs from a linear-regression coefficient, which is a single
global linear weight; importance instead reflects how useful a feature was for
splitting data at many different points across many different trees, and says
nothing about the direction of the relationship.

**Bagging concept:** Each tree trains on a bootstrap sample (drawn with
replacement) of the training data, and at every split only a random subset of
≈ √(number of features) features is considered. Because each tree sees
different data and different feature subsets, individual trees' errors are
only weakly correlated; averaging their predictions cancels out much of this
uncorrelated error, reducing overall variance compared to any single deep tree.

**Task 4a — Gradient Boosting** (`n_estimators=100, learning_rate=0.1,
max_depth=3`): train accuracy ≈ 0.96, test accuracy ≈ 0.88, **AUC ≈ 0.80** —
the best single-model AUC in this project.

**Task 4b — Feature ablation study:** The 5 lowest-importance Random Forest
features (mostly rare JobRole dummy columns) were removed and a second Random
Forest with identical hyperparameters was trained without them.
- Full-feature AUC: **0.714**
- Reduced-feature AUC: **0.752**
AUC **improved slightly** without these features, suggesting they were
genuinely close to uninformative noise rather than contributing signal. In
production, dropping them would **lower inference cost and maintenance
burden** (fewer features to collect, validate, and monitor for drift) with no
real accuracy penalty here — an easy trade-off to accept.

**Task 5 — 5-fold cross-validated AUC comparison**
(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring='roc_auc'`)

| Model | CV Mean AUC | CV Std AUC |
|---|---|---|
| Logistic Regression | 0.850 | 0.028 |
| Decision Tree (depth=5) | 0.723 | 0.035 |
| Random Forest | 0.816 | 0.020 |
| Gradient Boosting | 0.832 | 0.017 |

Cross-validation gives a more reliable generalization estimate than a single
train-test split because it averages performance over multiple different
train/validation partitions — this reduces the risk that one "lucky" or
"unlucky" split makes a model look better or worse than it really is, and the
standard deviation across folds quantifies how stable that estimate is.

**Task 6 — GridSearchCV hyperparameter tuning**
Pipeline: `make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
RandomForestClassifier(random_state=42))`. Grid:
`n_estimators ∈ {50,100,200} × max_depth ∈ {5,10,None} × min_samples_leaf ∈ {1,5}`
= **18 configurations × 5 folds = 90 total fits**.

- Best params: `max_depth=None, min_samples_leaf=1, n_estimators=200`
- Best CV AUC: **0.826**

Exhaustive Grid Search guarantees the best combination *within the specified
grid* is found, but its cost grows multiplicatively with the number of
hyperparameters and values, making it expensive for large grids. Randomized
Search instead samples a fixed number of random combinations, scaling much
better to large search spaces at the cost of no longer guaranteeing the single
best combination is tested — a reasonable trade-off when the grid is large or
compute is limited.

**Task 6b — Manual learning curve** (best pipeline re-fit on 20%/40%/60%/80%/100%
of the training data):

| Training fraction | Training AUC | Test AUC |
|---|---|---|
| 0.2 | 1.000 | 0.760 |
| 0.4 | 1.000 | 0.767 |
| 0.6 | 1.000 | 0.744 |
| 0.8 | 1.000 | 0.750 |
| 1.0 | 1.000 | 0.739 |

(i) Training AUC stays at ≈ 1.0 throughout — expected for a high-variance
ensemble that can fit even small subsets almost perfectly. (ii) Test AUC does
**not** show a clear rising trend toward 100% — it hovers in the 0.74–0.77
range without steady improvement. (iii) **Conclusion:** the model is currently
**capacity/feature-limited rather than data-limited** — collecting more rows
of this same kind would likely help only marginally; better features or a
different model choice would move the needle more.

**Serialization:** The best pipeline (`best_params_`) was saved with
`joblib.dump(best_pipeline, 'best_model.pkl')`. A reload-and-predict block
(`joblib.load('best_model.pkl')` + `.predict()` on two hand-crafted test rows)
runs with no errors — see the notebook's final cells.

## Summary comparison table (`model_summary.csv`)

| Model | CV Mean AUC | CV Std AUC | Test AUC |
|---|---|---|---|
| Logistic Regression | 0.850 | 0.028 | 0.768 |
| Decision Tree (depth=5) | 0.723 | 0.035 | 0.607 |
| Random Forest | 0.816 | 0.020 | 0.714 |
| Gradient Boosting | 0.832 | 0.017 | **0.796** |
| Tuned Random Forest (GridSearchCV) | 0.826 | — | 0.739 |

**Recommendation: Gradient Boosting.** It has the highest test-set AUC (0.796)
and the second-highest, most-stable cross-validated AUC (0.832 ± 0.017).
Logistic Regression is a strong, simpler runner-up with the best CV mean AUC
and full interpretability via coefficients — a reasonable lower-maintenance
alternative if the client values explainability over the last few points of
AUC. The plain Decision Tree underperforms both and is not recommended as a
standalone production model.

## Acceptance criteria checklist
- [x] Notebook runs top-to-bottom without errors and produces all model outputs.
- [x] Constrained vs unconstrained decision tree train/test gap comparison above.
- [x] Gini and Entropy formulas written out above.
- [x] Top-5 feature importance scores reported and explained.
- [x] GridSearchCV result table (best params + best score) printed/reported.
- [x] `best_model.pkl` present in this submission.
- [x] Reload-and-predict code block runs without errors.
- [x] Summary comparison table present with final model recommendation.
- [x] GradientBoostingClassifier trained and included in the CV comparison.
- [x] 5 lowest-importance features identified; ablation model trained; both
      AUCs reported and interpreted; production trade-off discussed.
- [x] Pipeline trained at 5 training-fraction points; training/test AUC
      reported; data-limited vs capacity-limited conclusion stated.

## How to run
```bash
pip install -r requirements.txt
# Run part2_models.ipynb first to generate the intermediate artifacts, then:
jupyter notebook part3_ensembles.ipynb
```
