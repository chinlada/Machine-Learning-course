from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from sklearn.tree import plot_tree

MODEL_PATH = Path("model/decision_tree_model.joblib")
CSV_OUT = Path("result_csv/03_dt_evaluation.csv")
FEAT_OUT = Path("result_csv/04_dt_feature_importance.csv")
CM_OUT = Path("result_plot/01_confusion_matrix.png")
TREE_OUT = Path("result_plot/02_decision_tree_top3.png")

CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
CM_OUT.parent.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]
feature_names = bundle["feature_names"]

y_pred = model.predict(X_test)

metrics = pd.DataFrame([{
    "best_max_depth": bundle["best_max_depth"],
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
    "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
    "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
}])
metrics.to_csv(CSV_OUT, index=False)

print("=== Evaluation Metrics ===")
print(metrics.to_string(index=False))
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))

feat_df = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)
feat_df.to_csv(FEAT_OUT, index=False)
print("=== Top 5 Important Features ===")
print(feat_df.head(5).to_string(index=False))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title(f"Decision Tree Confusion Matrix (max_depth={bundle['best_max_depth']})")
plt.tight_layout()
plt.savefig(CM_OUT, dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(20, 9))
plot_tree(
    model,
    max_depth=3,
    feature_names=feature_names,
    class_names=["Normal", "Attack"],
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax,
)
ax.set_title("Decision Tree Structure (Top 3 Levels)")
plt.tight_layout()
plt.savefig(TREE_OUT, dpi=200)
plt.close(fig)

print("Saved:", CSV_OUT, "|", FEAT_OUT, "|", CM_OUT, "|", TREE_OUT)
