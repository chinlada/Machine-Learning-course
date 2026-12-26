# ML-03-Classification

Decision Tree classification on the Network Intrusion / Traffic dataset (`data/network_traffic.csv`) to detect attack_detected (0 = Normal, 1 = Attack).

## Setup & Results
- Rows × Columns: 9,537 × 11 (`session_id` dropped)
- Train / Test split: 7,629 / 1,908 (80/20 stratified, `random_state=42`)
- Best `max_depth`: 8 (`min_samples_leaf=5`)
- Accuracy: 0.8852 | Attack (class 1) F1-score: 0.8533
- Top features: `num__failed_logins`, `num__login_attempts`, num__ip_reputation_score

## Run
```powershell
python load_data.py
python preprocess.py
python train_dt.py
python evaluate.py
