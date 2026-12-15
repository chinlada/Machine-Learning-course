import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


file_path = "household_power_consumption.txt"
df = pd.read_csv(file_path, sep=";", low_memory=False, na_values=["?"])

features = ["Global_active_power", "Voltage"]
print(f"จำนวนข้อมูลทั้งหมดก่อนคัดกรอง: {len(df):,} แถว")


df_valid = df[features].dropna().copy()
for col in features:
  df_valid[col] = df_valid[col].astype(float)

df_sample = df_valid.sample(n=50000, random_state=42).copy()
print(f"จำนวนข้อมูลหลังสุ่มใช้งาน: {len(df_sample):,} แถว")


scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_sample[features])


inertias = []
sil_scores = []
k_range = range(2, 7)

for k_test in k_range:
  km_test = KMeans(n_clusters=k_test, n_init=10, random_state=42)
  labels_test = km_test.fit_predict(X_scaled)
  inertias.append(km_test.inertia_)
  sil_scores.append(
      silhouette_score(X_scaled, labels_test, sample_size=10000, random_state=42)
  )

print("\n--- ผลการทดสอบค่า k (ช่วง 2 - 6) ---")
for k_val, ine, sil in zip(k_range, inertias, sil_scores):
  print(f"k = {k_val} | Inertia = {ine:,.2f} | Silhouette = {sil:.4f}")


k = 3
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
df_sample["Cluster"] = kmeans.fit_predict(X_scaled)


final_inertia = kmeans.inertia_
final_silhouette = silhouette_score(
    X_scaled, df_sample["Cluster"], sample_size=10000, random_state=42
)

print("\n--- สรุปผลการประเมินโมเดล (k = 3) ---")
print(f"Inertia (SSE): {final_inertia:,.2f}")
print(f"Silhouette Score (sample 10,000): {final_silhouette:.4f}")

cluster_summary = df_sample.groupby("Cluster").agg(
    count=("Cluster", "count"),
    mean_power=("Global_active_power", "mean"),
    std_power=("Global_active_power", "std"),
    mean_voltage=("Voltage", "mean"),
    std_voltage=("Voltage", "std"),
)
cluster_summary["percentage"] = (
    cluster_summary["count"] / len(df_sample)
) * 100

print("\n--- สรุปค่าสถิติแต่ละกลุ่ม ---")
print(cluster_summary.round(4))


cluster_summary.round(4).to_csv("cluster_summary.csv")


fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))


axes[0].plot(list(k_range), inertias, marker="o", linewidth=2)
axes[0].axvline(
    x=k, color="red", linestyle="--", label=f"Selected k = {k}"
)
axes[0].set_title("Elbow Method (Inertia vs k)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (SSE)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)


scatter = axes[1].scatter(
    df_sample["Global_active_power"],
    df_sample["Voltage"],
    c=df_sample["Cluster"],
    cmap="viridis",
    s=8,
    alpha=0.7,
)
plt.colorbar(scatter, ax=axes[1], label="Cluster")
axes[1].set_title("K-Means Clustering: Electricity Usage")
axes[1].set_xlabel("Global_active_power")
axes[1].set_ylabel("Voltage")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Figure_1.png", dpi=300)
plt.show()
