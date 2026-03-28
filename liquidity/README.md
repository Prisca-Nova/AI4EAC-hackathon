# Liquidity Stress Prediction

Predict which mobile money customers will experience financial stress in the 30 days following the observation date.

## Task

Binary classification. Output calibrated probabilities for each customer in the test set.

## Evaluation

- **60% Log Loss** — penalises confident wrong predictions
- **40% ROC-AUC** — measures ranking quality
- Final score: `0.6 × LogLoss + 0.4 × (1 − AUC)`

## Data

Place files in `data/` (gitignored):

| File | Description |
|------|-------------|
| `Train.csv` | Labelled training data |
| `Test.csv` | 30,000 customer snapshots to predict |
| `data_dictionary.csv` | Full feature descriptions |

Features cover 6 months of transaction history (M1 = most recent, M6 = oldest): paybill, merchant payments, bank transfers, P2P sends/receives, deposits, withdrawals, and daily average balances. Plus customer profile fields.

## Running the Pipeline

```bash
pip install -r requirements.txt

# Place Train.csv and Test.csv in liquidity/data/
# Then run:
python src/pipeline.py
```

Outputs `submissions/submission.csv` with columns: `ID | TargetLogLoss | TargetRAUC`

## Submission Format

```
ID,TargetLogLoss,TargetRAUC
ID_XYZ4AL,0.45,0.45
ID_XTLAUX,0.32,0.32
```

Both target columns must contain identical probability values.

## Approach

- **Model:** LightGBM with 5-fold stratified cross-validation
- **Feature engineering:** 64 engineered features on top of 182 raw (trends, ratios, balance metrics, cash-flow signals)
- **Class imbalance:** handled via `scale_pos_weight`
- See `src/pipeline.py` for the full implementation
