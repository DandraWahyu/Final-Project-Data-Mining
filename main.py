# ===============================
# FINAL PROJECT DATA SCIENCE
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder

# 1. LOAD DATASET
df = pd.read_csv("data.csv")

print("=== DATASET SUMMARY ===")
print(df.info())
print("\nJumlah data:", df.shape[0])
print("Jumlah kolom:", df.shape[1])

# 2. DATA EXPLORATION PLAN
print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe(include="all"))

# 3. EXPLORATORY DATA ANALYSIS
df.hist(figsize=(10, 8))
plt.tight_layout()
plt.show()

# Correlation heatmap (numerik)
plt.figure()
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 4. DATA CLEANING
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

# Numerik → mean
for col in df.select_dtypes(include=np.number):
    df[col] = df[col].fillna(df[col].mean())

# Kategorikal → mode
for col in df.select_dtypes(include="object"):
    df[col] = df[col].fillna(df[col].mode()[0])

# Encoding categorical
encoder = LabelEncoder()
for col in df.select_dtypes(include="object"):
    df[col] = encoder.fit_transform(df[col])

# 5. KEY FINDINGS (contoh output)
print("\n=== KEY INSIGHTS ===")
print("- Tidak ada missing value setelah cleaning")
print("- Terdapat korelasi antar variabel numerik (lihat heatmap)")

# 6. HYPOTHESIS FORMULATION
"""
H1: Terdapat perbedaan rata-rata antara variabel A dan B
H2: Variabel X berpengaruh terhadap variabel Y
H3: Terdapat korelasi signifikan antar dua variabel numerik
"""

# 7. HYPOTHESIS TESTING
x = df["StudyHours"]
y = df["FinalScore"]

corr, p_value = stats.pearsonr(x, y)

print("\n=== HYPOTHESIS TESTING ===")
print("Correlation (StudyHours vs FinalScore):", corr)
print("P-value:", p_value)

if p_value < 0.05:
    print("H0 ditolak → Jam belajar berpengaruh signifikan terhadap nilai akhir")
else:
    print("H0 gagal ditolak → Tidak terdapat pengaruh signifikan")

# 8. CONCLUSION & NEXT STEPS
print("\n=== CONCLUSION ===")
print("Dataset siap digunakan untuk Machine Learning.")
print("Next step: feature selection & model training.")
