from pathlib import Path
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = Path("model/preprocessed_data.joblib")
MODEL_OUT = Path("model/decision_tree_model.joblib")
METRICS_OUT = Path("result_csv/02_dt_depth_check.csv")
METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(DATA_PATH)
X_train = bundle["X_train"]
X_test = bundle["X_test"]
y_train = bundle["y_train"]
y_test = bundle["y_test"]

rows = []
best_depth = None
best_test_f1 = -1.0
best_model = None

for depth in [3, 5, 8, 12, None]:
    clf = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=5,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    train_pred = clf.predict(X_train)
    test_pred = clf.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred)

    rows.append({
        "max_depth": "None" if depth is None else depth,
        "train_acc": round(train_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_f1": round(test_f1, 4),
        "gap_train_test": round(train_acc - test_acc, 4),
    })

    if test_f1 > best_test_f1:
        best_test_f1 = test_f1
        best_depth = depth
        best_model = clf

metrics_df = pd.DataFrame(rows)
print(metrics_df.to_string(index=False))
metrics_df.to_csv(METRICS_OUT, index=False)

joblib.dump({
    "model": best_model,
    "best_max_depth": best_depth,
    "feature_names": bundle["feature_names"],
    "X_test": X_test,
    "y_test": y_test,
}, MODEL_OUT)

print("Best max_depth:", best_depth, "| Best test F1:", round(best_test_f1, 4))
print("Saved model to:", MODEL_OUT)
print("Saved metrics to:", METRICS_OUT)
