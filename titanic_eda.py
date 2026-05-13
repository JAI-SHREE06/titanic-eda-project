# ============================================================
#   TITANIC DATASET - EXPLORATORY DATA ANALYSIS (EDA)
#   Step-by-step Python code for college assignment
# ============================================================

# Fix for Windows Unicode encoding error
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ----------------------------------------------------------------------------------
# STEP 1: Import Required Libraries
# ----------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

print("[OK] Step 1 done: Libraries imported")


# ----------------------------------------------------------------------------------
# STEP 2: Load the Dataset
# ----------------------------------------------------------------------------------
# Option A – load from seaborn (no download needed)
df = sns.load_dataset("titanic")

# Option B – load from a CSV file (if you have it downloaded)
# df = pd.read_csv("titanic.csv")

print("[OK] Step 2 done: Dataset loaded")
print(f"   Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")


# ----------------------------------------------------------------------------------
# STEP 3: Initial Data Inspection
# ----------------------------------------------------------------------------------
print("------ First 5 rows ------")
print(df.head(), "\n")

print("------ Dataset Info ------")
print(df.info(), "\n")

print("------ Statistical Summary ------")
print(df.describe(), "\n")

print("[OK] Step 3 done: Data inspected")


# ----------------------------------------------------------------------------------
# STEP 4: Check for Missing Values
# ----------------------------------------------------------------------------------
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing %", ascending=False)

print("------ Missing Values ------")
print(missing_df, "\n")

# Visualize missing values
plt.figure(figsize=(8, 4))
sns.barplot(x=missing_df.index, y=missing_df["Missing %"], palette="Reds_r")
plt.title("Missing Data by Column (%)")
plt.ylabel("Missing %")
plt.xlabel("Column")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("plot1_missing_values.png", dpi=150)
plt.show()

print("[OK] Step 4 done: Missing values checked ->> plot1_missing_values.png saved")


# ----------------------------------------------------------------------------------
# STEP 5: Handle Missing Values
# ----------------------------------------------------------------------------------
# Age: fill with median (robust to outliers)
df["age"].fillna(df["age"].median(), inplace=True)

# Embarked: fill with mode (most frequent port)
df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)

# Deck: too many missing (77%) — drop column
df.drop(columns=["deck"], inplace=True)

print("[OK] Step 5 done: Missing values handled")
print(f"   Remaining nulls: {df.isnull().sum().sum()}\n")


# ----------------------------------------------------------------------------------
# STEP 6: Univariate Analysis
#   (Analyze each variable individually)
# ----------------------------------------------------------------------------------

# --- 6a. Survival count ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.countplot(x="survived", data=df, palette=["#D85A30", "#1D9E75"], ax=axes[0])
axes[0].set_title("Survival Count")
axes[0].set_xticklabels(["Did not survive", "Survived"])
axes[0].set_xlabel("")

survival_pct = df["survived"].value_counts(normalize=True) * 100
axes[1].pie(
    survival_pct,
    labels=["Did not survive", "Survived"],
    autopct="%1.1f%%",
    colors=["#D85A30", "#1D9E75"],
    startangle=90,
)
axes[1].set_title("Survival Proportion")

plt.suptitle("Univariate: Survival Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plot2_survival_distribution.png", dpi=150)
plt.show()

# --- 6b. Age distribution ---
plt.figure(figsize=(10, 5))
sns.histplot(df["age"], bins=30, kde=True, color="#185FA5")
plt.axvline(df["age"].mean(), color="red", linestyle="--", label=f"Mean: {df['age'].mean():.1f}")
plt.axvline(df["age"].median(), color="green", linestyle="--", label=f"Median: {df['age'].median():.1f}")
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.legend()
plt.tight_layout()
plt.savefig("plot3_age_distribution.png", dpi=150)
plt.show()

# --- 6c. Fare distribution (log scale) ---
plt.figure(figsize=(10, 5))
sns.histplot(df["fare"], bins=40, kde=True, color="#534AB7", log_scale=(False, False))
plt.title("Fare Distribution (right-skewed)")
plt.xlabel("Fare (GBP)")
plt.tight_layout()
plt.savefig("plot4_fare_distribution.png", dpi=150)
plt.show()

print("[OK] Step 6 done: Univariate analysis complete ->> plots 2-4 saved")


# ----------------------------------------------------------------------------------
# STEP 7: Bivariate Analysis
#   (Compare two variables — survival vs others)
# ----------------------------------------------------------------------------------

# --- 7a. Survival by Gender ---
plt.figure(figsize=(8, 5))
sns.countplot(x="sex", hue="survived", data=df, palette=["#D85A30", "#1D9E75"])
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig("plot5_survival_by_gender.png", dpi=150)
plt.show()

gender_survival = df.groupby("sex")["survived"].mean() * 100
print("------ Survival Rate by Gender ------")
print(gender_survival.round(1), "\n")

# --- 7b. Survival by Passenger Class ---
plt.figure(figsize=(8, 5))
sns.countplot(x="pclass", hue="survived", data=df, palette=["#D85A30", "#1D9E75"])
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig("plot6_survival_by_class.png", dpi=150)
plt.show()

class_survival = df.groupby("pclass")["survived"].mean() * 100
print("------ Survival Rate by Class ------")
print(class_survival.round(1), "\n")

# --- 7c. Age vs Survival (violin plot) ---
plt.figure(figsize=(8, 5))
sns.violinplot(x="survived", y="age", data=df, palette=["#D85A30", "#1D9E75"])
plt.title("Age Distribution by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig("plot7_age_vs_survival.png", dpi=150)
plt.show()

# --- 7d. Fare vs Survival (box plot) ---
plt.figure(figsize=(8, 5))
sns.boxplot(x="survived", y="fare", data=df, palette=["#D85A30", "#1D9E75"])
plt.title("Fare Distribution by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Fare (GBP)")
plt.tight_layout()
plt.savefig("plot8_fare_vs_survival.png", dpi=150)
plt.show()

print("[OK] Step 7 done: Bivariate analysis complete ->> plots 5-8 saved")


# ----------------------------------------------------------------------------------
# STEP 8: Multivariate Analysis
# ----------------------------------------------------------------------------------

# --- 8a. Gender + Class heatmap (survival rate) ---
pivot = df.pivot_table(values="survived", index="sex", columns="pclass", aggfunc="mean") * 100

plt.figure(figsize=(7, 4))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", linewidths=0.5, cbar_kws={"label": "Survival %"})
plt.title("Survival Rate (%) by Gender & Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Gender")
plt.tight_layout()
plt.savefig("plot9_heatmap_gender_class.png", dpi=150)
plt.show()

# --- 8b. Age vs Fare scatter (colored by survival) ---
plt.figure(figsize=(9, 6))
colors = df["survived"].map({0: "#D85A30", 1: "#1D9E75"})
plt.scatter(df["age"], df["fare"], c=colors, alpha=0.5, edgecolors="none", s=30)
plt.title("Age vs Fare — colored by Survival")
plt.xlabel("Age")
plt.ylabel("Fare (GBP)")
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#D85A30", markersize=8, label="Did not survive"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#1D9E75", markersize=8, label="Survived"),
]
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.savefig("plot10_age_fare_scatter.png", dpi=150)
plt.show()

print("[OK] Step 8 done: Multivariate analysis complete ->> plots 9-10 saved")


# ----------------------------------------------------------------------------------
# STEP 9: Correlation Analysis
# ----------------------------------------------------------------------------------
# Select numeric columns
numeric_df = df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].copy()

corr = numeric_df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, linewidths=0.5, square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title("Correlation Matrix — Numeric Features")
plt.tight_layout()
plt.savefig("plot11_correlation_matrix.png", dpi=150)
plt.show()

print("------ Top Correlations with Survival ------")
print(corr["survived"].drop("survived").sort_values(ascending=False).round(3), "\n")
print("[OK] Step 9 done: Correlation matrix saved ->> plot11")


# ----------------------------------------------------------------------------------
# STEP 10: Statistical Testing
# ----------------------------------------------------------------------------------

# Chi-square test: Gender vs Survival
contingency = pd.crosstab(df["sex"], df["survived"])
chi2, p_gender, dof, _ = stats.chi2_contingency(contingency)
print("------ Chi-Square Test: Gender vs Survival ------")
print(f"   X² = {chi2:.2f}, p-value = {p_gender:.4f}")
print(f"   {'[OK] Significant' if p_gender < 0.05 else '[NO] Not significant'} (alpha = 0.05)\n")

# Chi-square test: Class vs Survival
contingency2 = pd.crosstab(df["pclass"], df["survived"])
chi2_c, p_class, dof2, _ = stats.chi2_contingency(contingency2)
print("------ Chi-Square Test: Class vs Survival ------")
print(f"   X² = {chi2_c:.2f}, p-value = {p_class:.4f}")
print(f"   {'[OK] Significant' if p_class < 0.05 else '[NO] Not significant'} (alpha = 0.05)\n")

# T-test: Age (survived vs not survived)
survived_ages = df[df["survived"] == 1]["age"]
not_survived_ages = df[df["survived"] == 0]["age"]
t_stat, p_age = stats.ttest_ind(survived_ages, not_survived_ages)
print("------ T-Test: Age (Survived vs Not Survived) ------")
print(f"   t = {t_stat:.2f}, p-value = {p_age:.4f}")
print(f"   {'[OK] Significant' if p_age < 0.05 else '[NO] Not significant'} (alpha = 0.05)\n")

print("[OK] Step 10 done: Statistical tests complete")


# ----------------------------------------------------------------------------------
# STEP 11: Summary of Findings
# ----------------------------------------------------------------------------------
print("\n" + "="*55)
print("  SUMMARY OF KEY FINDINGS")
print("="*55)
print(f"  Total passengers     : {len(df)}")
print(f"  Overall survival rate: {df['survived'].mean()*100:.1f}%")
print(f"  Female survival rate : {df[df['sex']=='female']['survived'].mean()*100:.1f}%")
print(f"  Male survival rate   : {df[df['sex']=='male']['survived'].mean()*100:.1f}%")
print(f"  1st class survival   : {df[df['pclass']==1]['survived'].mean()*100:.1f}%")
print(f"  2nd class survival   : {df[df['pclass']==2]['survived'].mean()*100:.1f}%")
print(f"  3rd class survival   : {df[df['pclass']==3]['survived'].mean()*100:.1f}%")
print(f"  Avg age (survived)   : {survived_ages.mean():.1f} years")
print(f"  Avg age (not surv.)  : {not_survived_ages.mean():.1f} years")
print("="*55)
print("\n[OK] EDA complete! All 11 plots saved as PNG files.")