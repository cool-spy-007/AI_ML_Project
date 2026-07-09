\# IBM Employee Attrition — End-to-End Data Science Project



Dataset: IBM HR Analytics Employee Attrition \& Performance (Kaggle:

https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)



This project is split into four parts, each in its own subfolder with its

own notebook and README:



| Part | Notebook | Folder |

|---|---|---|

| 1 — Data Cleaning \& EDA | part1\_eda.ipynb | \[part1/](part1/) |

| 2 — Regression \& Classification Models | part2\_models.ipynb | \[part2/](part2/) |

| 3 — Ensembles, Tuning, Pipeline | part3\_ensembles.ipynb | \[part3/](part3/) |

| 4 — LLM-Powered Model Explanation | part4\_llm\_feature.ipynb | \[part4/](part4/) |



Run the notebooks in order (1 → 2 → 3 → 4); each part consumes files produced by the previous one.



\## How to run any part

1\. Open Command Prompt and `cd` into that part's folder, e.g. `cd part1`

2\. `pip install -r requirements.txt`

3\. `python -m notebook <notebook\_name>.ipynb`

4\. In Jupyter: Cell → Run All



Part 4 additionally requires an API key — see `part4/README.md` for the

`.env` setup instructions.

