import pandas as pd
import numpy as np

np.random.seed(42)

countries = {
    "United States":    ("Americas",   330, 36.2, 76.1, "High"),
    "Canada":           ("Americas",   38,  29.4, 81.9, "High"),
    "Brazil":           ("Americas",   214, 22.1, 75.9, "Upper-Middle"),
    "Mexico":           ("Americas",   129, 28.9, 75.1, "Upper-Middle"),
    "Argentina":        ("Americas",   45,  28.3, 76.7, "Upper-Middle"),
    "Colombia":         ("Americas",   51,  22.3, 77.1, "Upper-Middle"),
    "Chile":            ("Americas",   19,  34.0, 80.2, "High"),
    "Peru":             ("Americas",   33,  19.7, 76.7, "Upper-Middle"),
    "United Kingdom":   ("Europe",     67,  27.8, 80.7, "High"),
    "Germany":          ("Europe",     83,  22.3, 80.9, "High"),
    "France":           ("Europe",     67,  21.6, 82.3, "High"),
    "Italy":            ("Europe",     60,  19.9, 82.7, "High"),
    "Spain":            ("Europe",     47,  23.8, 83.2, "High"),
    "Netherlands":      ("Europe",     18,  20.4, 81.2, "High"),
    "Sweden":           ("Europe",     10,  20.6, 82.4, "High"),
    "Norway":           ("Europe",     5,   23.1, 82.9, "High"),
    "Poland":           ("Europe",     38,  23.1, 76.3, "High"),
    "Russia":           ("Europe",     144, 23.1, 71.3, "Upper-Middle"),
    "Turkey":           ("Europe",     84,  32.1, 77.7, "Upper-Middle"),
    "Ukraine":          ("Europe",     44,  21.3, 72.1, "Lower-Middle"),
    "Belgium":          ("Europe",     11,  22.1, 81.4, "High"),
    "Switzerland":      ("Europe",     9,   19.5, 83.4, "High"),
    "Austria":          ("Europe",     9,   20.1, 81.5, "High"),
    "Portugal":         ("Europe",     10,  20.8, 81.3, "High"),
    "China":            ("Asia",       1412,6.2,  77.4, "Upper-Middle"),
    "India":            ("Asia",       1380,3.9,  69.7, "Lower-Middle"),
    "Japan":            ("Asia",       126, 4.3,  84.3, "High"),
    "South Korea":      ("Asia",       52,  5.9,  83.5, "High"),
    "Indonesia":        ("Asia",       274, 6.9,  71.5, "Lower-Middle"),
    "Pakistan":         ("Asia",       221, 8.6,  67.3, "Lower-Middle"),
    "Bangladesh":       ("Asia",       166, 3.6,  72.6, "Lower-Middle"),
    "Vietnam":          ("Asia",       97,  2.1,  73.7, "Lower-Middle"),
    "Thailand":         ("Asia",       70,  10.0, 77.2, "Upper-Middle"),
    "Malaysia":         ("Asia",       32,  15.6, 75.9, "Upper-Middle"),
    "Philippines":      ("Asia",       110, 6.4,  71.2, "Lower-Middle"),
    "Myanmar":          ("Asia",       54,  5.1,  67.1, "Lower-Middle"),
    "Sri Lanka":        ("Asia",       22,  5.2,  76.4, "Lower-Middle"),
    "Nepal":            ("Asia",       29,  3.1,  70.5, "Low"),
    "Saudi Arabia":     ("Middle East",35,  35.4, 75.5, "High"),
    "UAE":              ("Middle East",10,  31.7, 78.0, "High"),
    "Iran":             ("Middle East",85,  25.8, 76.7, "Upper-Middle"),
    "Israel":           ("Middle East",9,   26.1, 82.6, "High"),
    "Jordan":           ("Middle East",10,  35.5, 74.5, "Upper-Middle"),
    "Iraq":             ("Middle East",40,  30.4, 70.6, "Upper-Middle"),
    "Egypt":            ("Africa",     102, 32.0, 71.8, "Lower-Middle"),
    "Nigeria":          ("Africa",     211, 8.9,  54.3, "Lower-Middle"),
    "South Africa":     ("Africa",     59,  28.3, 64.1, "Upper-Middle"),
    "Kenya":            ("Africa",     54,  7.1,  66.7, "Lower-Middle"),
    "Ethiopia":         ("Africa",     118, 4.5,  66.6, "Low"),
    "Ghana":            ("Africa",     32,  10.9, 64.1, "Lower-Middle"),
    "Tanzania":         ("Africa",     62,  8.4,  65.5, "Low"),
    "Morocco":          ("Africa",     37,  26.1, 74.3, "Lower-Middle"),
    "Algeria":          ("Africa",     44,  27.4, 76.7, "Lower-Middle"),
    "Uganda":           ("Africa",     47,  5.7,  63.4, "Low"),
    "Cameroon":         ("Africa",     27,  11.4, 59.3, "Lower-Middle"),
    "Australia":        ("Oceania",    26,  29.0, 82.9, "High"),
    "New Zealand":      ("Oceania",    5,   30.8, 81.7, "High"),
}

cancer_types = [
    "Lung", "Breast", "Colorectal", "Prostate", "Stomach",
    "Liver", "Cervical", "Thyroid", "Leukemia", "Esophageal",
    "Pancreatic", "Bladder", "Kidney", "Ovarian", "Brain"
]

# base incidence rates per 100k for each cancer type
base_incidence = {
    "Lung": 28.4, "Breast": 47.8, "Colorectal": 23.1, "Prostate": 31.0,
    "Stomach": 11.1, "Liver": 9.3, "Cervical": 13.1, "Thyroid": 10.2,
    "Leukemia": 7.3, "Esophageal": 6.3, "Pancreatic": 8.0, "Bladder": 9.6,
    "Kidney": 7.2, "Ovarian": 6.6, "Brain": 3.9
}

base_mortality = {
    "Lung": 23.1, "Breast": 13.6, "Colorectal": 10.9, "Prostate": 7.7,
    "Stomach": 8.9, "Liver": 8.5, "Cervical": 6.9, "Thyroid": 0.5,
    "Leukemia": 4.3, "Esophageal": 5.7, "Pancreatic": 7.4, "Bladder": 3.2,
    "Kidney": 2.7, "Ovarian": 3.9, "Brain": 3.1
}

years = list(range(2010, 2023))

rows = []
for country, (region, pop, obesity, life_exp, income) in countries.items():
    for year in years:
        for cancer in cancer_types:
            # income-based multiplier
            income_mult = {"High": 1.3, "Upper-Middle": 1.0, "Lower-Middle": 0.75, "Low": 0.55}[income]
            # year trend (slight increase over time)
            year_trend = 1 + (year - 2010) * 0.008
            # obesity effect on certain cancers
            obesity_effect = 1 + (obesity / 100) * 0.3 if cancer in ["Breast", "Colorectal", "Pancreatic", "Kidney"] else 1.0
            # add realistic noise
            noise = np.random.normal(1.0, 0.08)

            incidence = round(base_incidence[cancer] * income_mult * year_trend * obesity_effect * noise, 2)
            mortality  = round(base_mortality[cancer]  * income_mult * year_trend * (1 / (life_exp / 75)) * abs(np.random.normal(1.0, 0.07)), 2)
            survival_5yr = round(min(95, max(5, 60 + (life_exp - 70) * 0.8 + np.random.normal(0, 5))), 1)
            new_cases = int(incidence * pop * 1000 / 100000)
            deaths    = int(mortality  * pop * 1000 / 100000)

            rows.append({
                "Country": country,
                "Region": region,
                "Income_Group": income,
                "Year": year,
                "Cancer_Type": cancer,
                "Population_Millions": pop,
                "Obesity_Rate": obesity,
                "Life_Expectancy": life_exp,
                "Incidence_Rate_per_100k": incidence,
                "Mortality_Rate_per_100k": mortality,
                "New_Cases": new_cases,
                "Deaths": deaths,
                "Five_Year_Survival_Rate": survival_5yr,
            })

df = pd.DataFrame(rows)
df.to_csv("data/global_cancer_statistics.csv", index=False)
print(f"Dataset generated: {len(df):,} rows x {len(df.columns)} columns")
print(df.head())
