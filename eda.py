# Task 2 - Exploratory Data Analysis (EDA)
# Dataset: Titanic Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/Titanic-Dataset.csv")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

print("\nDataset Shape:", df.shape)

# -----------------------------
# Basic Information
# -----------------------------
print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Summary Statistics
# -----------------------------
print("\nSummary Statistics:")
print(df.describe())

print("\nMedian Values:")
print(df.median(numeric_only=True))

# -----------------------------
# Data Cleaning
# -----------------------------
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

# -----------------------------
# Histograms
# -----------------------------
numeric_cols = df.select_dtypes(include=np.number).columns

df[numeric_cols].hist(
    figsize=(12, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Histograms of Numeric Features")
plt.tight_layout()
plt.show()

# -----------------------------
# Boxplots
# -----------------------------
plt.figure(figsize=(12, 6))

for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, (len(numeric_cols)//2)+1, i)
    sns.boxplot(y=df[col])
    plt.title(col)

plt.tight_layout()
plt.show()

# -----------------------------
# Correlation Matrix
# -----------------------------
plt.figure(figsize=(10, 8))

corr = df[numeric_cols].corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")
plt.show()

# -----------------------------
# Pairplot
# -----------------------------
sns.pairplot(
    df[numeric_cols],
    diag_kind="hist"
)

plt.show()

# -----------------------------
# Survival Analysis
# -----------------------------
plt.figure(figsize=(6, 4))

sns.countplot(
    x="Survived",
    data=df
)

plt.title("Survival Count")
plt.show()

# -----------------------------
# Survival by Gender
# -----------------------------
plt.figure(figsize=(6, 4))

sns.countplot(
    x="Sex",
    hue="Survived",
    data=df
)

plt.title("Survival by Gender")
plt.show()

# -----------------------------
# Survival by Passenger Class
# -----------------------------
plt.figure(figsize=(6, 4))

sns.countplot(
    x="Pclass",
    hue="Survived",
    data=df
)

plt.title("Survival by Passenger Class")
plt.show()

# -----------------------------
# Age Distribution
# -----------------------------
plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age"],
    kde=True,
    bins=30
)

plt.title("Age Distribution")
plt.show()

# -----------------------------
# Fare Distribution
# -----------------------------
plt.figure(figsize=(8, 5))

sns.histplot(
    df["Fare"],
    kde=True,
    bins=30
)

plt.title("Fare Distribution")
plt.show()

# -----------------------------
# Conclusions
# -----------------------------
print("\nEDA INSIGHTS")
print("-" * 50)
print("1. Females had a higher survival rate.")
print("2. First-class passengers survived more often.")
print("3. Fare distribution is right-skewed.")
print("4. Age distribution is approximately normal.")
print("5. Some outliers are present in Fare.")
print("6. Passenger class shows correlation with survival.")
