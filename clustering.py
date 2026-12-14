import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    low_memory=False,
)
df = df.sample(n=50000, random_state=42)
 
col_x = "Global_active_power"
col_y = "Voltage"

data = df[[col_x, col_y]].copy()
data[col_x] = pd.to_numeric(data[col_x], errors="coerce")
data[col_y] = pd.to_numeric(data[col_y], errors="coerce")
data = data.dropna()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
data["Cluster"] = kmeans.fit_predict(scaled_data)

print(data.groupby("Cluster")[[col_x, col_y]].mean())

plt.figure(figsize=(8, 5))
plt.scatter(data[col_x], data[col_y], c=data["Cluster"], cmap="viridis", alpha=0.5)
plt.xlabel(col_x)
plt.ylabel(col_y)
plt.title("K-Means Clustering: Electricity Usage")
plt.colorbar(label="Cluster")
plt.tight_layout()
plt.show()