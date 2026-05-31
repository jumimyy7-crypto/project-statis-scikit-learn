# ============================================================
# STUDI KASUS: PREDIKSI HARGA JUAL RUMAH
# Dataset: California Housing (sklearn)
# Model: Linear Regression
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. LOAD DATASET
# ============================================================
data = fetch_california_housing(as_frame=True)

df = data.frame
df.rename(columns={"MedHouseVal": "HargaRumah"}, inplace=True)

print("=" * 50)
print("INFO DATASET")
print("=" * 50)
print(f"Jumlah data       : {len(df)}")
print(f"Jumlah parameter  : {len(df.columns) - 1}")
print(f"Nama kolom        :\n{df.columns.tolist()}")
print()
print(df.head())
print()
print(df.describe())

# ============================================================
# 2. CEK MISSING VALUE
# ============================================================
print("\nMissing values:")
print(df.isnull().sum())

# ============================================================
# 3. PISAH FITUR DAN TARGET
# ============================================================
X = df.drop("HargaRumah", axis=1)
y = df["HargaRumah"]

# ============================================================
# 4. SPLIT DATA (80% train, 20% test)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nData train : {len(X_train)} baris")
print(f"Data test  : {len(X_test)} baris")

# ============================================================
# 5. NORMALISASI / SCALING
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ============================================================
# 6. TRAINING MODEL
# ============================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\nModel selesai dilatih!")
print(f"Intercept : {model.intercept_:.4f}")

koefisien = pd.DataFrame({
    "Fitur"     : X.columns,
    "Koefisien" : model.coef_
}).sort_values("Koefisien", ascending=False)

print("\nKoefisien tiap fitur:")
print(koefisien.to_string(index=False))

# ============================================================
# 7. PREDIKSI
# ============================================================
y_pred = model.predict(X_test_scaled)

# ============================================================
# 8. EVALUASI MODEL
# ============================================================
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("HASIL EVALUASI MODEL")
print("=" * 50)
print(f"R² Score  : {r2:.4f}  → model menjelaskan {r2*100:.2f}% variansi harga")
print(f"MAE       : {mae:.4f} (rata-rata error absolut)")
print(f"RMSE      : {rmse:.4f} (root mean squared error)")

# ============================================================
# 9. VISUALISASI
# ============================================================

# --- Plot 1: Actual vs Predicted ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color="steelblue", edgecolors="none")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         "r--", lw=2, label="Prediksi Sempurna")
plt.xlabel("Harga Aktual (×$100k)")
plt.ylabel("Harga Prediksi (×$100k)")
plt.title("Actual vs Predicted — Harga Rumah")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

# --- Plot 2: Distribusi Residual ---
residuals = y_test - y_pred
plt.figure(figsize=(8, 5))
sns.histplot(residuals, kde=True, color="coral", bins=50)
plt.axvline(0, color="black", linestyle="--")
plt.xlabel("Residual (Aktual - Prediksi)")
plt.title("Distribusi Residual")
plt.tight_layout()
plt.savefig("distribusi_residual.png", dpi=150)
plt.show()

# --- Plot 3: Koefisien Fitur ---
plt.figure(figsize=(8, 5))
sns.barplot(data=koefisien, x="Koefisien", y="Fitur", palette="coolwarm")
plt.axvline(0, color="black", linestyle="--")
plt.title("Pengaruh Tiap Fitur terhadap Harga Rumah")
plt.tight_layout()
plt.savefig("koefisien_fitur.png", dpi=150)
plt.show()

# ============================================================
# 10. CONTOH PREDIKSI MANUAL
# ============================================================
print("\n" + "=" * 50)
print("CONTOH PREDIKSI MANUAL")
print("=" * 50)

# Ambil 5 data test pertama
contoh = X_test.iloc[:5]
contoh_scaled = scaler.transform(contoh)
prediksi = model.predict(contoh_scaled)

hasil = contoh.copy()
hasil["Harga Aktual"]  = y_test.iloc[:5].values
hasil["Harga Prediksi"] = prediksi.round(4)
print(hasil[["Harga Aktual", "Harga Prediksi"]].to_string())
