from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib

DATA_FILE = Path("data/network_traffic.csv")
OUT_DIR = Path("model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

target_col = "attack_detected"
drop_cols = [c for c in ["session_id"] if c in df.columns]

X = df.drop(columns=[target_col] + drop_cols)
y = df[target_col]

num_cols = X.select_dtypes(exclude=["object", "category", "string"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

print("Train shape:", X_train_proc.shape, "| Test shape:", X_test_proc.shape)
print("Target distribution (train):\n", y_train.value_counts(normalize=True).round(4))

joblib.dump({
    "preprocessor": preprocessor,
    "X_train": X_train_proc,
    "X_test": X_test_proc,
    "y_train": y_train.to_numpy(),
    "y_test": y_test.to_numpy(),
    "feature_names": preprocessor.get_feature_names_out().tolist(),
}, OUT_DIR / "preprocessed_data.joblib")

print("Saved to:", OUT_DIR / "preprocessed_data.joblib")
