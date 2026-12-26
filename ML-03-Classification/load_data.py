from pathlib import Path
import pandas as pd

DATA_FILE = Path("data/network_traffic.csv")
OUT_FILE = Path("result_csv/01_data_summary.csv")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

print("Rows, Cols:", df.shape)
print("Columns:", list(df.columns))
print(df.head(3))

summary = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values,
    "missing": df.isna().sum().values,
    "nunique": df.nunique(dropna=True).values,
})
summary.to_csv(OUT_FILE, index=False)
print("Saved to:", OUT_FILE)
