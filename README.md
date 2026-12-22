# Regression and Hypothesis Testing on Medical Insurance Charges

A Probability and Statistics project. It asks which personal factors are related to the medical charges
billed to an insured person, using five hypothesis tests and a multiple linear regression on 1,338 records.
The analysis was done in Minitab and cross-checked in Python.

## Main results

| Question | Test | Result | Decision at 5% |
|---|---|---|---|
| Is smoking related to gender? | Chi-square | 7.766, p = 0.005 | Associated, but weakly |
| Do smokers have higher charges? | Mann-Whitney U | W = 573,983, p < 0.001 | Yes |
| Do charges differ by region? | Kruskal-Wallis | H = 4.73, p = 0.192 | No significant difference |
| Does mean BMI differ by gender? | Two-sample t (Welch) | T = -1.70, p = 0.090 | No significant difference |
| Do age, BMI and children track charges? | Pearson correlation | r = 0.299, 0.198, 0.068 | Yes, all three |

The regression explains 75.1% of the variation in charges. A smoker is charged about US$23,849 more a year than a
non-smoker with the same profile. The residuals are skewed and their spread is uneven, so prediction intervals need care.
These are associations in observational data, not proof of cause.

## Files

| File | What it is |
|---|---|
| `PS Project Report.pdf` | The full report; start here |
| `PS Project Presentation.pptx` | 16 slides |
| `PS Project.md` | Source of the report, written in Obsidian; some images show only there |
| `insurance.csv` | The dataset |
| `Pasted image *.png` | Minitab output used by `PS Project.md` |

## How to run it

**In Minitab:** open `insurance.csv` and follow the steps in the report. The report calls the `sex` column `gender`.

**In Python** (3.11 or newer), to check the results:

    python -m pip install pandas scipy statsmodels

Save this as `check.py` next to `insurance.csv`, then run `python check.py`:

```python
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

df = pd.read_csv("insurance.csv")
yes, no = df[df.smoker == "yes"].charges, df[df.smoker == "no"].charges
print("Chi-square:    ", stats.chi2_contingency(pd.crosstab(df.sex, df.smoker), correction=False)[:2])
print("Mann-Whitney:  ", stats.mannwhitneyu(no, yes))
print("Kruskal-Wallis:", stats.kruskal(*[g.charges for _, g in df.groupby("region")]))
print("Welch t:       ", stats.ttest_ind(df[df.sex == "female"].bmi, df[df.sex == "male"].bmi, equal_var=False))
for c in ("age", "bmi", "children"):
    print("Pearson", c, stats.pearsonr(df[c], df.charges))
print(smf.ols("charges ~ age + bmi + children + sex + smoker + region", df).fit().summary())
```

SciPy reports the Mann-Whitney result as U = 7,403. Minitab reports W = 573,983. They are the same test: U = W - 1064 x 1065 / 2.

## Data source

Medical Cost Personal dataset, from *Machine Learning with R* by Brett Lantz, also on Kaggle as `insurance.csv`.
