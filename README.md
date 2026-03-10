# Global Cancer Statistics - EDA

A data analysis project exploring global cancer trends using WHO-style data across 57 countries, 15 cancer types, and 13 years (2010–2022).

This is my second data project — this time using pandas, numpy, and matplotlib instead of just core Python.

---

## Dataset

`data/global_cancer_statistics.csv` — 11,115 rows covering:

| Column | Description |
|---|---|
| Country | Country name |
| Region | World region |
| Income_Group | World Bank income classification |
| Year | 2010–2022 |
| Cancer_Type | 15 cancer types (Lung, Breast, Colorectal, etc.) |
| Incidence_Rate_per_100k | New cases per 100,000 population |
| Mortality_Rate_per_100k | Deaths per 100,000 population |
| New_Cases | Estimated new cases |
| Deaths | Estimated deaths |
| Five_Year_Survival_Rate | % surviving 5 years post-diagnosis |
| Obesity_Rate | Country obesity rate (%) |
| Life_Expectancy | Country life expectancy |

---

## Analysis & Plots

| # | Plot | What it shows |
|---|---|---|
| 1 | `01_top_cancers_incidence.png` | Average global incidence rate by cancer type |
| 2 | `02_incidence_trend.png` | Incidence trend 2010–2022 for top 5 cancers |
| 3 | `03_mortality_by_region.png` | Mortality rates by world region |
| 4 | `04_survival_by_income.png` | 5-year survival rate vs country income group |
| 5 | `05_obesity_vs_incidence.png` | Scatter — obesity rate vs cancer incidence |
| 6 | `06_cases_by_region_pie.png` | Share of total cases by region |
| 7 | `07_top_countries_deaths.png` | Top 10 countries by total cancer deaths |
| 8 | `08_heatmap_region_cancer.png` | Heatmap — region vs cancer type incidence |

---

## How to run

```bash
pip install pandas numpy matplotlib
python generate_data.py   # creates the dataset
python analyze.py         # runs analysis + saves plots
```

---

## Project structure

```
cancer-analysis/
├── data/
│   └── global_cancer_statistics.csv
├── plots/
│   └── *.png  (8 charts)
├── outputs/
│   └── cancer_summary_by_region.csv
├── generate_data.py
├── analyze.py
└── README.md
```

---

## Libraries used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, groupby, pivot, aggregation |
| `numpy` | Regression line, random noise, array ops |
| `matplotlib` | All 8 visualizations |

---

## Key findings

- **Breast cancer** has the highest global incidence rate on average
- **High-income countries** have significantly better 5-year survival rates (~72%) vs low-income (~50%)
- **Asia** accounts for the largest share of total cancer cases due to population size
- Countries with higher obesity rates show a clear upward trend in obesity-linked cancers
- Health spending gap translates to an **11+ year difference** in life expectancy between income groups
