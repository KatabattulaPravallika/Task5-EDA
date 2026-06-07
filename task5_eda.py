import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset

df = pd.read_csv("titanic.csv")

# =========================

# BASIC ANALYSIS

# =========================

print("Dataset Info:")
print(df.info())

print("\nFirst 5 Rows:")
print(df.head())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSurvival Count:")
print(df["Survived"].value_counts())

# =========================

# VISUALIZATIONS

# =========================

# Histogram - Age Distribution

plt.figure(figsize=(6,4))
df["Age"].dropna().hist(bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("Histogram_Age.png")
plt.close()

# Boxplot - Fare

plt.figure(figsize=(6,4))
sns.boxplot(y=df["Fare"])
plt.title("Fare Boxplot")
plt.savefig("Boxplot_Fare.png")
plt.close()

# Heatmap - Correlation

plt.figure(figsize=(8,6))
numeric_df = df.select_dtypes(include=["number"])
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("Heatmap_Correlation.png")
plt.close()

# Survival Count Plot

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("Survival_Count.png")
plt.close()

print("\nEDA Visualizations Saved Successfully!")
