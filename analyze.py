import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
#  Global Cancer Statistics - EDA & Analysis
#  Dataset: WHO-style cancer data across 57 countries,
#           15 cancer types, years 2010–2022
#
#  using pandas + numpy + matplotlib
#  -- Harshit
# ─────────────────────────────────────────────────────────

DATA_FILE  = "data/global_cancer_statistics.csv"
PLOTS_DIR  = "plots"
OUTPUT_DIR = "outputs"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f0f0f",
    "axes.facecolor":   "#1a1a1a",
    "axes.edgecolor":   "#444",
    "axes.labelcolor":  "#cccccc",
    "xtick.color":      "#aaaaaa",
    "ytick.color":      "#aaaaaa",
    "text.color":       "#eeeeee",
    "grid.color":       "#2a2a2a",
    "grid.linestyle":   "--",
    "font.family":      "monospace",
})

COLORS = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6",
          "#1abc9c","#e67e22","#e91e63","#00bcd4","#8bc34a",
          "#ff5722","#607d8b","#795548","#ffc107","#673ab7"]


# ── 1. LOAD & QUICK LOOK ──────────────────────────────────

def load_and_preview(filepath):
    df = pd.read_csv(filepath)

    print("\n" + "="*55)
    print("  DATASET OVERVIEW")
    print("="*55)
    print(f"  Shape           : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Countries       : {df['Country'].nunique()}")
    print(f"  Cancer types    : {df['Cancer_Type'].nunique()}")
    print(f"  Years covered   : {df['Year'].min()} – {df['Year'].max()}")
    print(f"  Regions         : {df['Region'].nunique()}")
    print(f"  Missing values  : {df.isnull().sum().sum()}")
    print("\n  Column dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"    {col:<35} {dtype}")

    print("\n  Numeric summary (key columns):")
    print(df[["Incidence_Rate_per_100k","Mortality_Rate_per_100k",
              "Five_Year_Survival_Rate","New_Cases","Deaths"]].describe().round(2).to_string())
    return df


# ── 2. TOP CANCER TYPES BY GLOBAL INCIDENCE ──────────────

def plot_top_cancers_by_incidence(df):
    avg = (df.groupby("Cancer_Type")["Incidence_Rate_per_100k"]
             .mean()
             .sort_values(ascending=True))

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(avg.index, avg.values, color=COLORS[:len(avg)], edgecolor="#111", linewidth=0.5)

    for bar, val in zip(bars, avg.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}", va="center", fontsize=8.5, color="#ddd")

    ax.set_xlabel("Avg Incidence Rate (per 100k population)")
    ax.set_title("Average Global Incidence Rate by Cancer Type\n(2010–2022, all countries)", fontsize=13, pad=12)
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/01_top_cancers_incidence.png", dpi=150)
    plt.close()
    print("  [saved] 01_top_cancers_incidence.png")


# ── 3. INCIDENCE TREND OVER YEARS ─────────────────────────

def plot_incidence_trend(df):
    top5 = (df.groupby("Cancer_Type")["New_Cases"]
              .sum()
              .nlargest(5)
              .index.tolist())

    yearly = (df[df["Cancer_Type"].isin(top5)]
                .groupby(["Year","Cancer_Type"])["Incidence_Rate_per_100k"]
                .mean()
                .reset_index())

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, cancer in enumerate(top5):
        sub = yearly[yearly["Cancer_Type"] == cancer]
        ax.plot(sub["Year"], sub["Incidence_Rate_per_100k"],
                marker="o", markersize=4, label=cancer,
                color=COLORS[i], linewidth=2)

    ax.set_xlabel("Year")
    ax.set_ylabel("Avg Incidence Rate (per 100k)")
    ax.set_title("Incidence Rate Trend — Top 5 Cancers (2010–2022)", fontsize=13, pad=12)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(alpha=0.4)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/02_incidence_trend.png", dpi=150)
    plt.close()
    print("  [saved] 02_incidence_trend.png")


# ── 4. MORTALITY RATE BY REGION ───────────────────────────

def plot_mortality_by_region(df):
    region_mort = (df.groupby(["Region","Cancer_Type"])["Mortality_Rate_per_100k"]
                     .mean()
                     .reset_index())

    top5_cancers = (df.groupby("Cancer_Type")["Deaths"]
                      .sum()
                      .nlargest(5)
                      .index.tolist())

    pivot = (region_mort[region_mort["Cancer_Type"].isin(top5_cancers)]
               .pivot(index="Region", columns="Cancer_Type", values="Mortality_Rate_per_100k"))

    fig, ax = plt.subplots(figsize=(12, 6))
    x     = np.arange(len(pivot.index))
    width = 0.15

    for i, col in enumerate(pivot.columns):
        ax.bar(x + i * width, pivot[col], width, label=col,
               color=COLORS[i], edgecolor="#111", linewidth=0.5)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(pivot.index, rotation=20, ha="right")
    ax.set_ylabel("Avg Mortality Rate (per 100k)")
    ax.set_title("Mortality Rate by Region — Top 5 Cancers", fontsize=13, pad=12)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/03_mortality_by_region.png", dpi=150)
    plt.close()
    print("  [saved] 03_mortality_by_region.png")


# ── 5. SURVIVAL RATE vs INCOME GROUP ─────────────────────

def plot_survival_by_income(df):
    order  = ["Low", "Lower-Middle", "Upper-Middle", "High"]
    income = (df.groupby("Income_Group")["Five_Year_Survival_Rate"]
                .mean()
                .reindex(order))

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = ["#e74c3c","#e67e22","#3498db","#2ecc71"]
    bars = ax.bar(income.index, income.values, color=bar_colors,
                  edgecolor="#111", linewidth=0.6, width=0.5)

    for bar, val in zip(bars, income.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=10, color="#eee")

    ax.set_ylabel("Avg 5-Year Survival Rate (%)")
    ax.set_title("5-Year Cancer Survival Rate by Country Income Group", fontsize=13, pad=12)
    ax.set_ylim(0, 85)
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/04_survival_by_income.png", dpi=150)
    plt.close()
    print("  [saved] 04_survival_by_income.png")


# ── 6. OBESITY vs CANCER INCIDENCE SCATTER ───────────────

def plot_obesity_vs_incidence(df):
    # focus on cancers known to be obesity-linked
    linked = ["Breast", "Colorectal", "Pancreatic", "Kidney"]
    sub = (df[df["Cancer_Type"].isin(linked)]
             .groupby("Country")[["Obesity_Rate","Incidence_Rate_per_100k"]]
             .mean()
             .reset_index())

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(sub["Obesity_Rate"], sub["Incidence_Rate_per_100k"],
               color="#e74c3c", alpha=0.7, s=60, edgecolors="#111", linewidth=0.5)

    # simple numpy regression line
    m, b = np.polyfit(sub["Obesity_Rate"], sub["Incidence_Rate_per_100k"], 1)
    x_line = np.linspace(sub["Obesity_Rate"].min(), sub["Obesity_Rate"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="#f39c12", linewidth=2, linestyle="--", label="Trend line")

    # label a few outliers
    for _, row in sub.nlargest(4, "Incidence_Rate_per_100k").iterrows():
        ax.annotate(row["Country"], (row["Obesity_Rate"], row["Incidence_Rate_per_100k"]),
                    fontsize=7.5, color="#aaa", xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Obesity Rate (%)")
    ax.set_ylabel("Avg Incidence Rate per 100k (obesity-linked cancers)")
    ax.set_title("Obesity Rate vs Cancer Incidence\n(Breast, Colorectal, Pancreatic, Kidney)", fontsize=12, pad=12)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/05_obesity_vs_incidence.png", dpi=150)
    plt.close()
    print("  [saved] 05_obesity_vs_incidence.png")


# ── 7. TOTAL NEW CASES BY REGION (PIE) ───────────────────

def plot_cases_by_region_pie(df):
    region_cases = df.groupby("Region")["New_Cases"].sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        region_cases.values,
        labels=region_cases.index,
        autopct="%1.1f%%",
        colors=COLORS[:len(region_cases)],
        startangle=140,
        pctdistance=0.82,
        wedgeprops=dict(edgecolor="#111", linewidth=1.2)
    )
    for t in texts:      t.set_fontsize(10)
    for t in autotexts:  t.set_fontsize(9); t.set_color("#eee")

    ax.set_title("Share of Total Cancer Cases by Region (2010–2022)", fontsize=13, pad=16)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/06_cases_by_region_pie.png", dpi=150)
    plt.close()
    print("  [saved] 06_cases_by_region_pie.png")


# ── 8. TOP 10 COUNTRIES — TOTAL DEATHS ───────────────────

def plot_top_countries_deaths(df):
    country_deaths = (df.groupby("Country")["Deaths"]
                        .sum()
                        .nlargest(10)
                        .sort_values())

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(country_deaths.index, country_deaths.values,
                   color=COLORS[:10][::-1], edgecolor="#111", linewidth=0.5)

    for bar, val in zip(bars, country_deaths.values):
        ax.text(val + 500, bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=8.5, color="#ddd")

    ax.set_xlabel("Total Cancer Deaths (2010–2022)")
    ax.set_title("Top 10 Countries by Total Cancer Deaths", fontsize=13, pad=12)
    ax.grid(axis="x", alpha=0.4)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/07_top_countries_deaths.png", dpi=150)
    plt.close()
    print("  [saved] 07_top_countries_deaths.png")


# ── 9. HEATMAP — INCIDENCE BY REGION & CANCER TYPE ───────

def plot_heatmap_region_cancer(df):
    pivot = (df.groupby(["Region","Cancer_Type"])["Incidence_Rate_per_100k"]
               .mean()
               .unstack()
               .round(1))

    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=7.5, color="black" if val > pivot.values.max()*0.6 else "white")

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Incidence Rate per 100k", fontsize=9)
    ax.set_title("Cancer Incidence Rate Heatmap — Region vs Cancer Type", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/08_heatmap_region_cancer.png", dpi=150)
    plt.close()
    print("  [saved] 08_heatmap_region_cancer.png")


# ── 10. SAVE SUMMARY CSV ─────────────────────────────────

def save_summary(df):
    summary = (df.groupby(["Region","Cancer_Type"])
                 .agg(
                     Avg_Incidence   = ("Incidence_Rate_per_100k", "mean"),
                     Avg_Mortality   = ("Mortality_Rate_per_100k", "mean"),
                     Avg_Survival_5yr= ("Five_Year_Survival_Rate", "mean"),
                     Total_New_Cases = ("New_Cases", "sum"),
                     Total_Deaths    = ("Deaths", "sum"),
                 )
                 .round(2)
                 .reset_index())

    summary.to_csv(f"{OUTPUT_DIR}/cancer_summary_by_region.csv", index=False)
    print(f"\n  Summary saved → {OUTPUT_DIR}/cancer_summary_by_region.csv")
    print(f"  Rows in summary: {len(summary)}")


# ── MAIN ─────────────────────────────────────────────────

def main():
    print("\nLoading dataset...")
    df = load_and_preview(DATA_FILE)

    print("\nGenerating plots...")
    plot_top_cancers_by_incidence(df)
    plot_incidence_trend(df)
    plot_mortality_by_region(df)
    plot_survival_by_income(df)
    plot_obesity_vs_incidence(df)
    plot_cases_by_region_pie(df)
    plot_top_countries_deaths(df)
    plot_heatmap_region_cancer(df)

    save_summary(df)

    print("\n" + "="*55)
    print("  All done! Check the plots/ and outputs/ folders.")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
