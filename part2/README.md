# Part 2 — Supervised Machine Learning Model: Build, Train, and Evaluate

Builds on the cleaned dataset from Part 1 (`data/cleaned_data.csv`) to produce
one regression model and one classification model on the IBM HR Attrition data.

## Files in this submission
```
part2_models.ipynb    Notebook with all preprocessing, training, and evaluation code
data/cleaned_data.csv Input dataset (from Part 1)
requirements.txt
```

## Label definitions
- **Feature matrix X:** all columns except the targets and ID/constant columns.
  `EmployeeNumber`, `EmployeeCount`, `StandardHours`, `Over18` are dropped —
  they are either unique identifiers or have zero variance and carry no signal.
- **Regression label `y_reg`:** `MonthlyIncome` (continuous).
- **Classification label `y_clf`:** `Attrition` (already a natural binary
  column: Yes/No → 1/0). We used this natural label rather than binarizing
  `y_reg`, since Attrition is the real business question of interest for this
  dataset.

## What was done, and what was found

**Task 2 — Encoding:**
- `BusinessTravel` has a natural order (Non-Travel < Travel_Rarely <
  Travel_Frequently), so it is **label-encoded** preserving that order.
- Department, EducationField, Gender, JobRole, MaritalStatus, and OverTime have
  no natural order, so they are **one-hot encoded** with `drop_first=True` to
  avoid multicollinearity. One-hot encoding avoids the false-ordinal-
  relationship problem label encoding would introduce here — e.g. numbering
  JobRole 0–8 would wrongly imply "Sales Executive" is mathematically greater
  than "Manager".

**Task 3 — Leak-free split and scaling:**
`train_test_split(X, y, test_size=0.2, random_state=42)`, then
`StandardScaler` **fit only on `X_train`** (`scaler.fit(X_train)`), transformed
onto both `X_train` and `X_test`. Fitting the scaler on the full dataset before
splitting would constitute **data leakage** — the scaler's mean/std would
encode information from the test set into values the model trains on, making
test performance look artificially better than it would on genuinely unseen
future data.

**Task 4 — Regression: Linear Regression**
- MSE ≈ 1.37M, R² ≈ 0.937.
- Top-3 features by |coefficient|: `JobLevel`, `JobRole_Manager`,
  `JobRole_Research Director`.
- A large **positive** coefficient means a one-standard-deviation increase in
  that scaled feature is associated with a proportional dollar **increase** in
  predicted MonthlyIncome, holding other features constant; a large
  **negative** coefficient means the opposite.

**Ridge Regression (alpha=1.0) comparison**

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 1,367,048 | 0.9375 |
| Ridge (alpha=1.0) | 1,365,106 | 0.9375 |

`alpha` controls the strength of the L2 penalty added to the OLS loss,
shrinking coefficients toward zero. The two models are nearly identical here
because the features aren't heavily collinear; Ridge would diverge more from
OLS (producing a flatter, more stable coefficient profile) if strong
multicollinearity were present.

**Task 5 — Classification: Logistic Regression**
- Training class balance: Attrition=Yes is ≈ 16.8% of the training set, below
  the 35% threshold, so imbalance is addressed with **`class_weight='balanced'`**
  in the LogisticRegression constructor (chosen over SMOTE for simplicity, and
  to avoid synthesizing artificial rows for a linear model).
- Confusion matrix and full `classification_report` are printed in the
  notebook.
- ROC curve plotted with AUC annotated on the plot; **AUC ≈ 0.77**.
- Precision = TP / (TP + FP); Recall = TP / (TP + FN).
- **Recall matters more for this task**: a false negative (missing a real
  leaver) costs HR the chance to intervene, which is worse than a false
  positive (extra attention on a stable employee).
- AUC ≈ 0.77 means the model does a reasonably good — though imperfect — job
  of ranking a randomly-chosen leaver above a randomly-chosen stayer.

**Task 5b — Decision-threshold sensitivity (0.30–0.70)**

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.228 | 0.795 | 0.354 |
| 0.40 | 0.271 | 0.744 | 0.397 |
| 0.50 | 0.250 | 0.590 | 0.351 |
| 0.60 | 0.299 | 0.513 | 0.377 |
| 0.70 | 0.417 | 0.513 | **0.460** |

F1 is maximised at **threshold = 0.70** on this test set. Since recall is the
priority metric for attrition prediction, in practice we would actually
**lower** the threshold below 0.5 to catch more true leavers, accepting more
false positives as the cost of doing so — the F1-optimal threshold and the
business-priority threshold point in different directions here, and recall
takes precedence for this task.

**Task 6 — Regularization experiment (C=0.01 vs C=1.0)**

| Model | Precision | Recall | AUC |
|---|---|---|---|
| C=1.0 (baseline) | 0.250 | 0.590 | 0.768 |
| C=0.01 (strong regularization) | 0.313 | 0.667 | 0.787 |

`C` is the inverse of the L2 regularization strength (smaller `C` = stronger
penalty on large coefficients). Reducing `C` to 0.01 pushed the model toward
simpler, smaller-magnitude coefficients; on this dataset the strongly-
regularized model achieved a slightly **higher** AUC and recall than the
baseline — evidence the baseline was mildly overfitting.

**Task 7 — Bootstrap confidence interval for the AUC difference**
500 bootstrap resamples of the test set (`np.random.choice(..., replace=True)`)
were used to compute the AUC difference (C=1.0 minus C=0.01) per resample.

- Mean AUC difference: **≈ -0.018**
- 95% CI (2.5th/97.5th percentile): **≈ [-0.045, 0.011]**
- The interval **includes zero**, so the apparent edge of the more-regularized
  model seen in Task 6 is **not statistically reliable** — it falls within the
  range expected from ordinary sampling variability at this test-set size, and
  we cannot confidently claim one regularization strength beats the other based
  on this test set alone.

## Acceptance criteria checklist
- [x] Notebook runs top-to-bottom without errors on `cleaned_data.csv`.
- [x] MSE, R², Ridge vs OLS comparison table, and coefficient interpretation
      present above.
- [x] Confusion matrix, classification report, ROC curve plot, and AUC value
      produced.
- [x] Class imbalance handling demonstrated (`class_weight='balanced'`,
      before/after class counts printed in the notebook).
- [x] All written interpretations (coefficients, Precision/Recall formulas,
      AUC meaning, `C` parameter) included above.
- [x] `predict_proba()` used; precision/recall/F1 computed and printed at 5
      thresholds; F1-maximising threshold identified; domain-appropriate
      threshold choice justified.
- [x] 500 bootstrap samples drawn with `np.random.choice`; mean AUC difference
      and 95% CI reported and interpreted.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook part2_models.ipynb
# Run All — requires data/cleaned_data.csv (from Part 1) in the same folder
```
