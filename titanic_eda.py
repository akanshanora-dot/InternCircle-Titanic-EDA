
import pandas as pd
from pathlib import Path

# Create the project output folder
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Load the dataset
df = pd.read_csv("titanic.csv")

print("=" * 50)
print("TITANIC EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 2. Explore the dataset
print("\n1. FIRST FIVE ROWS")
print(df.head())

print("\n2. DATASET INFORMATION")
df.info()

print("\n3. STATISTICAL SUMMARY")
print(df.describe(include="all").to_string())

print("\n4. DATASET SHAPE")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

print("\n5. MISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

print("\n6. DUPLICATE ROWS")
print(df.duplicated().sum())

# 3. Clean the dataset
cleaned_df = df.copy()

# Remove duplicate rows
cleaned_df = cleaned_df.drop_duplicates()

# Fill missing numerical values with their median
for column in cleaned_df.select_dtypes(include="number").columns:
    if cleaned_df[column].isnull().any():
        cleaned_df[column] = cleaned_df[column].fillna(
            cleaned_df[column].median()
        )

# Fill missing text values with the most frequent value
for column in cleaned_df.select_dtypes(include="object").columns:
    if cleaned_df[column].isnull().any():
        mode_values = cleaned_df[column].mode()
        if not mode_values.empty:
            cleaned_df[column] = cleaned_df[column].fillna(
                mode_values.iloc[0]
            )
        else:
            cleaned_df[column] = cleaned_df[column].fillna("Unknown")

# 4. Grouping and aggregation analysis
print("\n7. SURVIVAL COUNTS")
print(cleaned_df["Survived"].value_counts().sort_index())

print("\n8. SURVIVAL RATE BY GENDER")
print(
    cleaned_df.groupby("Sex")["Survived"]
    .agg(["count", "mean"])
    .rename(columns={"count": "Passengers", "mean": "Survival_Rate"})
)

print("\n9. SURVIVAL RATE BY PASSENGER CLASS")
print(
    cleaned_df.groupby("Pclass")["Survived"]
    .agg(["count", "mean"])
    .rename(columns={"count": "Passengers", "mean": "Survival_Rate"})
)

print("\n10. AVERAGE AGE BY PASSENGER CLASS")
print(cleaned_df.groupby("Pclass")["Age"].mean())
# Survival rate by age group
cleaned_df["Age_Group"] = pd.cut(
    cleaned_df["Age"],
    bins=[0, 12, 18, 35, 60, float("inf")],
    labels=["Child (0-12)", "Teen (13-18)",
            "Adult (19-35)", "Middle-aged (36-60)",
            "Senior (60+)"],
    include_lowest=True
)

age_summary = (
    cleaned_df.groupby("Age_Group", observed=False)["Survived"]
    .agg(["count", "mean"])
    .reset_index()
)

age_summary.columns = ["Age_Group", "Passengers", "Survival_Rate"]
age_summary["Survival_Rate"] = (
    age_summary["Survival_Rate"] * 100
).round(2)

print("\nSURVIVAL RATE BY AGE GROUP")
print(age_summary)

age_summary.to_csv(
    OUTPUT_DIR / "survival_by_age.csv",
    index=False
)

# 5. Save output files
cleaned_df.to_csv(OUTPUT_DIR / "titanic_cleaned.csv", index=False)

missing_summary = pd.DataFrame({
    "Missing_Before": df.isnull().sum(),
    "Missing_After": cleaned_df.isnull().sum()
})
missing_summary.to_csv(OUTPUT_DIR / "missing_values_report.csv")

gender_summary = (
    cleaned_df.groupby("Sex")["Survived"]
    .agg(["count", "mean"])
    .reset_index()
)
gender_summary.to_csv(OUTPUT_DIR / "survival_by_gender.csv", index=False)

class_summary = (
    cleaned_df.groupby("Pclass")["Survived"]
    .agg(["count", "mean"])
    .reset_index()
)
class_summary.to_csv(OUTPUT_DIR / "survival_by_class.csv", index=False)

print("\n11. MISSING VALUES AFTER CLEANING")
print(cleaned_df.isnull().sum())

print("\nAnalysis completed successfully!")
print("Output files saved in the output folder.")
