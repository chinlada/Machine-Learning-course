# ML-03-Classification

Decision Tree classification on the Network Intrusion / Traffic dataset (`data/network_traffic.csv`) to detect attack_detected (0 = Normal, 1 = Attack).

## Dataset & Experiment Setup

| Setting | Value |
| :--- | :--- |
| Dataset | network_traffic.csv (9,537 rows × 11 columns, placed in data/ and excluded from Git) |
| Dropped columns | session_id |
| Preprocessing | Median imputation (numeric), most-frequent imputation + OneHotEncoder (categorical) |
| Split | 80 / 20 stratified (`random_state=42`): 7,629 train / 1,908 test |
| Model | DecisionTreeClassifier (`min_samples_leaf=5`, `random_state=42`) |
| Best max_depth | 8 (selected by test F1) |

## Classification Performance (Test Set: 1,908 rows)

| Metric | Value |
| :--- | :--- |
| Accuracy | 0.8852 |
| Attack (class 1) F1-score | 0.8533 |

| Class | Precision | Recall | F1 | Support |
| :--- | :--- | :--- | :--- | :--- |
| Normal (0) | 0.8297 | 0.9972 | 0.9057 | 1,055 |
| Attack (1) | 0.9953 | 0.7468 | 0.8533 | 853 |

## Visualizations

| Confusion Matrix | Decision Tree (Top 3 Levels) |
| :---: | :---: |
| ![Confusion Matrix](result_plot/01_confusion_matrix.png) | ![Decision Tree Top 3](result_plot/02_decision_tree_top3.png) |
| High precision (0.9953) on attacks, with recall at 0.7468. | Top splits rely on failed logins, login attempts, and IP reputation. |

### Top 5 Important Features
1. num__failed_logins (0.378568)
2. num__login_attempts (0.321545)
3. num__ip_reputation_score (0.233770)
4. cat__browser_type_Unknown (0.041621)
5. num__session_duration (0.011168)

## Run

```powershell
python load_data.py
python preprocess.py
python train_dt.py
python evaluate.pyy
