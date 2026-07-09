# Part 1 — Data Acquisition, Cleaning, and Exploratory Analysis

**Dataset:** IBM HR Analytics Employee Attrition & Performance (Kaggle:
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
1,470 employee records, 35 columns. A copy is included at
`data/IBM_Attrition_raw.csv` so the notebook runs without any manual download
step.

**Why this dataset:** it's a realistic HR business problem (who is at risk of
leaving), has a healthy mix of numeric and categorical features, a genuine
class-imbalance problem (attrition rate ≈ 16%), and a natural continuous target
(MonthlyIncome) that Part 2 uses for regression.

## Files in this submission
```
part1_eda.ipynb            Notebook with all cleaning, EDA, and visualization code
data/IBM_Attrition_raw.csv Raw dataset
data/cleaned_data.csv      Cleaned dataset produced by this notebook (feeds Parts 2–3)
plots/                     PNG exports of all required visualizations
requirements.txt
```

## What was done, and what was found

**Task 1 — Load:** Loaded with `pd.read_csv()`; printed head, dtypes, and shape
(1470, 35).

**Task 2 — Null value analysis:** Every column is 0% null (`df.isnull().sum()` /
`(df.isnull().sum()/df.shape[0])*100`). No column exceeds the 20% threshold, so
none were dropped. We chose the **median** (over the mean) as our fill rule of
choice because several numeric columns (MonthlyIncome, YearsSinceLastPromotion,
YearsAtCompany) are strongly right-skewed — the mean would be pulled upward by
extreme high earners/long-tenured staff, while the median better represents a
"typical" employee.

**Task 3 — Duplicate detection:** `df.duplicated().sum()` = 0; 0 rows removed
via `df.drop_duplicates()`; null percentages unchanged (they were already 0%).

**Task 4 — Data type correction:** Every column already had the dtype pandas
would naturally infer, so nothing needed correcting for real. To demonstrate the
required workflow, we simulated a common messy-export scenario — a
comma-formatted numeric string (`"5,993"`) — and recovered it with
`pd.to_numeric(str.replace(',',''), errors='coerce')`, with zero coercion
failures. All object/text columns (BusinessTravel, Department, EducationField,
Gender, JobRole, MaritalStatus, OverTime, Attrition, Over18) were converted to
`category` dtype; exact before/after memory usage (via
`df.memory_usage(deep=True).sum()`) is printed in the notebook.

**Task 5 — Descriptive statistics and skewness:** `df.describe()` computed for
all numeric columns. The most skewed column is **YearsSinceLastPromotion**
(skew ≈ +1.98). Its **positive** skew means most employees were promoted
recently (mass near 0) with a long right tail of employees who haven't been
promoted in many years. Because the mean is pulled upward by this tail,
**mean-imputation would overstate the typical time since promotion** — the
median is the safer central-tendency statistic here.

**Task 6 — IQR outlier detection:**
- `MonthlyIncome`: Q1=2911, Q3=8379, IQR=5468, bounds=(-5291, 16581) →
  **114** rows outside bounds.
- `YearsAtCompany`: Q1=3, Q3=9, IQR=6, bounds=(-6, 18) → **104** rows outside
  bounds.
- Outliers are **not dropped**. Both sets represent genuine, high-signal
  employees (senior earners; long-tenured staff) rather than data errors, so we
  **retain** them for Part 2 and rely on `StandardScaler` (rather than min-max
  scaling) so they don't dominate distance-based computations downstream.

**Task 7 — Visualizations** (all saved in `plots/`):
- *Line plot* of sorted MonthlyIncome by row index, titled and axis-labeled.
- *Bar chart* of mean MonthlyIncome by Department.
- *Histogram* of YearsSinceLastPromotion (bins=20): heavily right-skewed, a
  spike near 0 with a long thin tail — confirms the skewness finding above.
- *Scatter plot* of TotalWorkingYears vs MonthlyIncome: a clear **positive**,
  moderate-to-strong relationship (Pearson r ≈ 0.77) — more years worked
  associates with higher pay, consistent with seniority-based progression.
- *Box plot* of MonthlyIncome by Department: Sales has both the highest median
  and widest spread; Human Resources has the lowest median.
- *Correlation heat map* of all numeric columns (`sns.heatmap`, annotated).

**Task 8 — Correlation heat map / highest pair:** The strongest correlation is
between **YearsAtCompany** and **YearsWithCurrManager** (r ≈ 0.77+). This is
unlikely to be directly causal — a plausible alternative explanation is a
confounding third variable, **overall tenure/seniority**: employees who've been
at the company longer also naturally accumulate more years under their current
manager (manager changes are relatively rare), so both variables are driven by
the same underlying factor rather than one causing the other.

**Task 8a — Mean vs median for the two most-skewed columns:** Both
`YearsSinceLastPromotion` and `PerformanceRating` are positively skewed, so the
median was chosen as the imputation statistic for both (exact mean/median
values printed side-by-side in the notebook); `isnull().sum()` confirms 0 nulls
remain in either column.

**Task 8b — Spearman vs Pearson:** The three column pairs with the largest
|Spearman − Pearson| difference are printed in the notebook. Where
|Spearman| > |Pearson| the relationship is monotonic-but-non-linear and
Spearman should guide Part 2 feature selection for that pair; otherwise the
relationship is approximately linear and Pearson is an adequate guide.

**Task 8c — Grouped aggregation:** Grouping MonthlyIncome by JobRole,
**Manager** has the highest mean income and **Research Director** the highest
within-group standard deviation. High within-group std means JobRole alone is
insufficient to reliably predict an individual's income within a group; other
features are still needed. The ratio of highest-to-lowest group mean is
**≈ 6.5x**, large enough to indicate JobRole carries real predictive signal
despite the within-group noise.

**Output:** cleaned dataset saved to `data/cleaned_data.csv` via
`df.to_csv('cleaned_data.csv', index=False)`, shape (1470, 35), used by
Parts 2 and 3.

## Acceptance criteria checklist
- [x] Notebook runs top-to-bottom without errors.
- [x] Null percentage table printed for every column.
- [x] All five visualization types produced and visible.
- [x] Correlation heat map produced.
- [x] `cleaned_data.csv` present in `data/`.
- [x] README documents dataset justification, skewness interpretation, both IQR
      analyses, scatter/box plot interpretation, and the heat-map
      alternative-explanation reasoning (all above).
- [x] Mean and median printed for the two highest-skewness columns;
      imputation choice justified by skew direction; `isnull().sum()` confirms
      no nulls remain.
- [x] Spearman matrix computed; top-3 |Spearman − Pearson| pairs identified and
      interpreted.
- [x] `groupby().agg(['mean','std','count'])` computed; highest-mean/std groups
      identified; within-group variance implication and mean ratio discussed.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook part1_eda.ipynb
# Run All — no manual download needed, data/IBM_Attrition_raw.csv is included
```
