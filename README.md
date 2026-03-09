# ✈️ US Flight Delay Prediction (2025)

**MSIN0097 Predictive Analytics — Individual Coursework 2025-26**

**Code Repository:** [https://github.com/anonymous-student/flight-delay-prediction](https://github.com/anonymous-student/flight-delay-prediction)
## Problem

Binary classification: predict whether a US domestic flight will arrive **≥ 15 minutes late** (`ARR_DEL15 = 1`) using only pre-departure information.

## Dataset

- **Source**: Bureau of Transportation Statistics (BTS), 2025 domestic flights
- **Download**: [BTS Marketing Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoession_VQ=FGJ&QO_fu146_guvf=OQ) — select **January 2025**, **Domestic** flights only, and download all default columns (26 fields including `ARR_DEL15`, `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `CRS_ELAPSED_TIME`, `DISTANCE`, `DAY_OF_WEEK`, etc.)
- **Size**: 539,747 rows × 26 columns
- **Target**: `ARR_DEL15` (binary: 0 = on-time, 1 = delayed ≥ 15 min)

## Repository Structure

```
predictive_coursework/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies (pinned versions)
├── flight_delay_prediction.ipynb      # Main analysis notebook
├── report.md                          # 2,000-word report (Markdown source)
├── report.html                        # Report (HTML for PDF conversion)
└── 2025 US Flight Delay (BTS).csv     # Raw dataset (not tracked in git)
```

## Setup & Reproduction

**Python version**: Tested on **Python 3.11**. Compatible with Python 3.9+.

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place dataset
# Download from BTS (see Dataset section above) and save as:
#   "2025 US Flight Delay (BTS).csv" in this directory

# 4. Run the notebook
jupyter lab flight_delay_prediction.ipynb
```

**Expected runtime**: The notebook processes 539,747 rows with 5 models (including a PyTorch MLP and hyperparameter search). On a modern laptop (M-series Mac or equivalent), expect **15–25 minutes** for a full run. The hyperparameter search (50K subsample, 5 iterations, 3-fold CV) accounts for most of the runtime.

**Version control**: This project was developed using git. See commit history for development progression.

## Model Evaluation

Five models were compared on the **validation set** (all using class-imbalance handling):

| Model | Imbalance Strategy | ROC-AUC | F1 | Precision | Recall |
|-------|-------------------|---------|------|-----------|--------|
| Dummy (majority class) | None | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | class_weight='balanced' | 0.654 | 0.373 | 0.268 | 0.616 |
| Random Forest (100 trees) | class_weight='balanced' | 0.683 | 0.394 | 0.287 | 0.629 |
| XGBoost (150 trees) | scale_pos_weight | 0.745 | 0.447 | 0.338 | 0.658 |
| **Neural Network (PyTorch MLP)** | pos_weight in BCE loss | **0.763** | **0.467** | **0.360** | **0.665** |

**Final model choice**: Although the PyTorch MLP achieved the highest validation AUC, tuned XGBoost was selected as the final model due to its comparable test set performance, strong interpretability (feature importance), and significantly lower inference latency. Evaluated on the **held-out test set**:

| Metric | Value |
|--------|-------|
| **ROC-AUC** | **0.7608** |
| **F1** | **0.4728** |
| Precision | 0.3994 |
| Recall | 0.5791 |

## Known Limitations

1. **No weather data** — the single largest delay cause (FAA, 2024); integrating NOAA data would likely improve performance significantly
2. **January 2025 only** — model may not generalise to summer storms, holiday periods, or structural changes in airline operations
3. **Binary prediction** — loses delay severity information (a 16-minute delay is treated the same as a 3-hour delay)
4. **Fairness** — per-carrier accuracy varies (~78% for Frontier to ~85% for Hawaiian); budget carriers receive systematically less reliable predictions
5. **Frequency encoding leakage** — route and carrier frequencies were computed globally before the train/test split, which introduces minor train/test contamination

## Agent Tooling

This project was developed with the assistance of **Antigravity** (AI coding agent). An Agent Usage Log documenting all significant agent contributions, verification decisions, and corrections is included in the notebook appendix and report.

## Author

MSIN0097 — UCL School of Management, 2025-26
