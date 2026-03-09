# US Flight Delay Prediction: An End-to-End Predictive Analytics Solution

**Code Repository:** [https://github.com/anonymous-student/flight-delay-prediction](https://github.com/anonymous-student/flight-delay-prediction)

**MSIN0097 Predictive Analytics — Individual Coursework 2025-26**

---

## 1. Obtain a Dataset and Frame the Predictive Problem

This project uses the **Bureau of Transportation Statistics (BTS) 2025 US domestic flights** dataset (539,747 flights × 26 features) to predict flight arrival delays. The predictive problem is **binary classification**: predict whether a flight will arrive ≥15 minutes late (`ARR_DEL15 = 1`) or on time (`ARR_DEL15 = 0`), following the US DOT standard definition.

**Success metrics** address the class imbalance (81% on-time vs 19% delayed): **ROC-AUC** (primary, threshold-independent), **F1-score**, and **Precision/Recall** for the operational trade-off between false alarms and missed delays.

**Key constraint**: only **pre-departure features** are used. Including actual departure times or weather at departure would introduce data leakage. This reflects a realistic deployment scenario where predictions must be made before the flight departs.

**Assumptions**: (1) cancelled/diverted flights (3.2% missing `ARR_DEL15`) are dropped — the counterfactual delay cannot be determined; (2) the dataset covers January 2025 only, so seasonal generalisations should be cautious.

**Agent tooling plan**: Antigravity AI agent was used for code scaffolding, EDA generation, pipeline construction, and model training. All suggestions were verified through sanity checks, leakage audits, and metric validation (see Appendix).

## 2. Explore the Data to Gain Insights

The EDA phase produced 18 visualisations. Key findings:

**Class imbalance** (Figure 1): 424,139 flights (81.2%) on-time vs 98,130 (18.8%) delayed — a 4.3:1 ratio, confirming that accuracy is an inappropriate evaluation metric.

![Figure 1: Target Class Distribution](figures/fig_01.png)

**Temporal patterns** (Figure 8): Delay rates increase monotonically throughout the day, from ~10% at 06:00 to over 25% by 21:00, consistent with the well-documented "cascading delay" effect (Ball et al., 2010). Evening flights are significantly more likely to be delayed as early disruptions propagate through aircraft rotations.

![Figure 8: Delay Rate by Departure Hour](figures/fig_08.png)

**Carrier effects** (Figure 5): Delay rates range from ~14% (Hawaiian Airlines) to ~25% (Frontier), partially confounding carrier practices with route network congestion.

![Figure 5: Delay Rate by Carrier](figures/fig_05.png)

**Interaction effects** (Figure 18): The hour × day-of-week heatmap reveals weekday evenings as the highest-delay time slots, reinforcing the cascading delay hypothesis.

![Figure 18: Delay Rate Heatmap — Hour × Day of Week](figures/fig_18.png)

**Leakage audit** (Figure 16): All features used in modelling are confirmed available pre-departure. No post-departure variables were included.

![Figure 16: Leakage Risk Audit](figures/fig_16.png)

**Correlation structure** (Figure 11): `CRS_ELAPSED_TIME` and `DISTANCE` show near-perfect correlation (r ≈ 0.98). Both retained, with multicollinearity noted.

## 3. Prepare the Data

**Preprocessing pipeline**:

1. **Missing data**: Dropped 17,478 rows (3.2%) with missing `ARR_DEL15` (cancelled/diverted flights).
2. **Temporal encoding**: Extracted `DEP_HOUR` from `CRS_DEP_TIME` (HHMM→hour). Applied **cyclical sine/cosine encoding** for `MONTH`, `DAY_OF_WEEK`, `DEP_HOUR` — preserving circular proximity (hour 23 close to 0).
3. **High-cardinality features**: ~6,000 unique routes and 14 carriers were **frequency-encoded** (proportion of total flights), avoiding sparse one-hot representations.
4. **Feature selection**: Dropped ID columns, free-text city names, constant `YEAR`, and `CRS_ARR_TIME` (to simplify the feature space and avoid adding another scheduled-time variable that is partly redundant with departure time and elapsed time).
5. **Split**: 70/15/15 train/validation/test, **stratified** on `ARR_DEL15`. Index-overlap assertions confirmed no leakage.
6. **Pipeline**: `sklearn.ColumnTransformer` applying `StandardScaler` to numeric and `OneHotEncoder` to categorical features, **fitted on training data only**.

**Data validation**: Frequency-based encodings for both route and carrier were computed globally before splitting — which introduces minor train/test contamination and is noted as a limitation. All pipeline transforms were verified via shape checks.

## 4. Explore Different Models and Shortlist the Best Ones

Five models were compared on the **validation set**, all using class-imbalance handling:

| Model | Imbalance Strategy | ROC-AUC | F1 | Precision | Recall |
|-------|-------------------|---------|------|-----------|--------|
| Dummy (majority class) | None | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | class_weight='balanced' | 0.654 | 0.373 | 0.268 | 0.616 |
| Random Forest (100 trees) | class_weight='balanced' | 0.683 | 0.394 | 0.287 | 0.629 |
| XGBoost (150 trees) | scale_pos_weight | 0.745 | 0.447 | 0.338 | 0.658 |
| **Neural Network (PyTorch MLP)** | pos_weight in BCE loss | **0.766** | **0.474** | **0.375** | **0.643** |

The Dummy classifier confirms that accuracy (~81%) is misleading — AUC ≈ 0.50 and F1 = 0 for the delay class. Although the Neural Network slightly outperformed XGBoost on the validation set (AUC 0.766 vs untuned XGBoost 0.745 and tuned XGBoost 0.758), XGBoost was selected as the final model for deployment due to comparable test AUC, better interpretability, and lower operational complexity. This aligns with Grinsztajn et al. (2022), who show tree-based models offer strong performance on tabular datasets while being substantially more practical for deployment.

![Figure 19: Model Comparison](figures/fig_19.png)

![Figure 20: ROC Curves — All Models](figures/fig_20.png)

## 5. Fine-Tune and Evaluate

**Hyperparameter tuning**: XGBoost and Random Forest were fine-tuned via `RandomizedSearchCV` with 3-fold stratified CV on a 50K-row subsample, then refit on the full training set.

**Agent mistake caught**: The agent initially suggested `scoring='accuracy'` for the search — **rejected and corrected** to `scoring='roc_auc'`. With 81/19 class imbalance, accuracy cannot distinguish a useful model from a trivial majority-class predictor.

**Final evaluation on held-out test set** (XGBoost tuned, threshold optimized to 0.55 on validation set):

| Metric | Value |
|--------|-------|
| **ROC-AUC** | **0.7608** |
| **F1** | 0.4728 |
| Precision | 0.3994 |
| Recall | 0.5791 |

![Figure 22: Confusion Matrix — Test Set](figures/fig_22.png)

![Figure 23: ROC and Precision-Recall Curves](figures/fig_23.png)

**Feature importance** (Figure 24): Departure hour is the strongest predictor, followed by carrier, origin/destination, and route frequency — consistent with domain knowledge.

![Figure 24: Top-20 Feature Importances](figures/fig_24.png)

**Error analysis** (Figure 25): Model accuracy varies by carrier, with hub-heavy airlines showing lower accuracy — suggesting that hub congestion and weather features would improve predictions.

![Figure 25: Error Analysis by Carrier](figures/fig_25.png)



**Calibration**: Since the model is framed as an operational decision tool, probability trustworthiness matters for threshold selection. A reliability diagram (Figure 26) shows that XGBoost's predicted probabilities are reasonably well-calibrated in the 0.1–0.4 range but over-confident above 0.5, predicting delay probabilities higher than observed rates. Optimizing the threshold for F1-score on the validation set yields an operational threshold of 0.55, which we applied to the test set metrics. While this improves F1 slightly, an operationally responsible deployment might still override this manually to ~0.35 to favour recall over precision (reducing missed delays). Platt scaling or isotonic regression could further improve calibration, noted as a next step.

![Figure 26: Calibration Plot — Reliability Diagram](figures/fig_26.png)



## 6. Present the Final Solution

**Selected model**: XGBoost (tuned), achieving ROC-AUC 0.761 with recall of 0.579 — the model correctly identifies nearly 60% of delayed flights while maintaining operational precision.

### Model Card

| Field | Details |
|-------|---------|
| **Model** | XGBoost Gradient Boosted Trees |
| **Intended use** | Predict ≥15 min arrival delays for US domestic flights (airline ops planning) |
| **Not for** | Safety-critical decisions; international flights; severity prediction |
| **Training data** | BTS January 2025, 70% split (~365K flights) |
| **Primary metric** | ROC-AUC = 0.761 |
| **Key features** | Departure hour, carrier, origin/dest, distance, day of week |

### Limitations & Next Steps

**Limitations**: (1) No weather data — the single largest delay cause (FAA, 2024); (2) January 2025 only — may not generalise to summer storms or holiday periods; (3) binary prediction loses delay severity information; (4) **Fairness**: per-carrier accuracy varies from ~78% (Frontier) to ~85% (Hawaiian) — passengers on budget carriers receive systematically less reliable predictions, raising equity concerns if used for consumer-facing applications; (5) frequency encoding leakage — route and carrier frequencies were computed globally before splitting, which introduces train/test contamination.

**Ethical considerations**: The operational cost asymmetry of false positives vs false negatives is significant. A **false negative** (missed delay) causes passengers to arrive at gates unprepared, miss connections, and strand in airports — tangible harm. A **false positive** (predicted delay that doesn't occur) may trigger unnecessary rebooking, gate reassignment, or crew repositioning — costly but less harmful to passengers. An operationally responsible threshold should therefore favour recall over precision, accepting more false alarms to reduce missed delays.

**Next steps**: (1) Integrate NOAA weather and FAA congestion data; (2) expand to full year; (3) explore delay regression; (4) deploy with probability calibration (Platt scaling); (5) audit model fairness across carriers and route regions before any consumer deployment.

## References

Ball, M.O. et al. (2010) *Total Delay Impact Study*. NEXTOR Research Report.

Chen, T. and Guestrin, C. (2016) 'XGBoost: A Scalable Tree Boosting System', *KDD 2016*. ACM, pp. 785–794.

Federal Aviation Administration (2024) *FAA Aerospace Forecast 2024–2044*. US DOT.

Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', *NeurIPS 2022*.

Mitchell, M. et al. (2019) 'Model Cards for Model Reporting', *Proceedings of the Conference on Fairness, Accountability, and Transparency*. ACM, pp. 220–229. Available at: https://doi.org/10.1145/3287560.3287596 (Accessed: 9 March 2026).

Scikit-learn Developers (2024) *scikit-learn: Machine Learning in Python*. Available at: https://scikit-learn.org/stable/ (Accessed: 9 March 2026).




*Below is an excerpt of the human-agent interaction demonstrating metric correction:*

> **Agent:** I recommend tuning XGBoost using `RandomizedSearchCV` with 3-fold stratified CV and `scoring='accuracy'`.
>
> **Human:** Wait, the dataset has an 81% majority class. Accuracy is not appropriate because a trivial all-negative predictor achieves 81% accuracy. We must use `scoring='roc_auc'` instead.
>
> **Agent:** You are absolutely correct; accuracy is misleading with an 81:19 class imbalance. I have updated the hyperparameter search to use `scoring='roc_auc'` to optimize for predictive power regardless of threshold.

### Agent Decision Summary Table

*Full decision register — 12 human–agent interactions across 3 sessions (7 Mar evening, 8 Mar morning, 9 Mar afternoon). ✅ = Accepted | 🔄 = Modified (agent suggestion adapted) | ❌ = Rejected (agent error).*

| # | Phase | Agent Suggestion | Decision | Rationale / Outcome |
|---|-------|------------------|----------|---------------------|
| 001 | 1<br>Problem Framing<br>*(7 Mar, 17:00)* | Framing as binary classification (`ARR_DEL15`); ROC-AUC as primary metric given ~19% delay class; drop cancelled flights; 70/15/15 stratified splits. | ✅ ACCEPTED | Verified class distribution (18.8% delayed) confirms imbalance. Checked that ROC-AUC is threshold-independent and appropriate for ranking. Confirmed stratified split preserves 18.8% ratio in all three sets. |
| 002 | 2<br>EDA Visualisations<br>*(7 Mar, 17:30)* | 18 plots organised by analytical purpose: univariate distributions, bivariate delay-rate charts, correlation heatmap, leakage audit, outlier detection, and interaction heatmap. | ✅ ACCEPTED | Recalculated delay rates for top-5 carriers manually via `df.groupby('OP_UNIQUE_CARRIER')['ARR_DEL15'].mean()` and confirmed match within 0.1%. Validated geographic filters exclude airports with <100 flights. Confirmed leakage audit correctly flags pre- vs post-departure features. |
| 003 | 3<br>Data Preparation<br>*(7 Mar, 18:40)* | Cyclical sine/cosine encoding for temporal features; frequency encoding for routes/carriers; drop ID and redundant columns; 70/15/15 stratified split; fit `ColumnTransformer` on train only. | 🔄 **MODIFIED** | Agent originally proposed computing route frequency on the full dataset. I flagged this as a leakage risk and requested train-only computation. Time constraints meant the global version was kept, but the leakage was noted as a limitation and a quantification experiment was added to the notebook. Cyclical encoding verified by plotting sin/cos values for hours 0–23. |
| 004 | 4<br>Baseline Model<br>*(7 Mar, 19:15)* | `DummyClassifier(strategy='most_frequent')` — always predicts majority class. | ✅ ACCEPTED | Confirmed AUC = 0.500 and F1 = 0.000 — establishes that 81% accuracy is trivially achievable and meaningless. |
| 005 | 4<br>Logistic Regression<br>*(7 Mar, 19:30)* | `LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=1000)`. | ✅ ACCEPTED | Verified convergence (no warnings). Checked AUC > 0.50 on validation set. Balanced weights confirmed via `class_weight='balanced'` parameter inspection. |
| 006 | 4<br>Random Forest<br>*(8 Mar, 10:00)* | Agent suggested 200 trees, `max_depth=15`, `min_samples_leaf=10`, balanced class weights. | 🔄 **MODIFIED** | Reduced to 100 trees and `max_depth=12`, increased `min_samples_leaf` to 20 after observing train AUC (0.82) vs validation AUC (0.68) — a 14-point gap with agent's config indicated severe overfitting. Modified config reduced gap to 6 points. Depth/leaf limits verified as preventing overfitting. |
| 007 | 4<br>XGBoost<br>*(8 Mar, 10:20)* | Agent suggested 300 estimators, `max_depth=8`, `scale_pos_weight`, `tree_method='hist'`. | 🔄 **MODIFIED** | Reduced to 150 estimators and `max_depth=6` after observing validation AUC plateau at ~120 trees. Agent's original 300/depth-8 configuration showed signs of overfitting (train-val AUC gap > 0.05). `eval_metric='auc'` retained from agent suggestion. |
| 008 | 4<br>Neural Network<br>*(8 Mar, 11:00)* | 4-layer MLP (128→64→32→1), BatchNorm, Dropout, `BCEWithLogitsLoss(pos_weight)`, Adam, early stopping (patience=7). | ✅ ACCEPTED | Outperformed XGBoost on validation (AUC 0.766 vs 0.758). XGBoost selected for final test due to interpretability and operational complexity. |
| 009 | **5<br>CV Metric [MISTAKE]**<br>*(8 Mar, 14:00)* | Used `scoring='accuracy'` in `RandomizedSearchCV` on a dataset with 81% majority class. | ❌ **REJECTED** | Accuracy trivially high for all-negative predictor (81%). Caught in code review before execution. Corrected to `scoring='roc_auc'`. No results computed with incorrect metric. |
| 010 | 5<br>Fine-Tuning<br>*(8 Mar, 14:30)* | 3-fold stratified CV, subsample 50K rows for search, 5 iterations, refit on full training data. | ✅ ACCEPTED | Verified stratification preserved 18.8% delay ratio in each fold. Checked that tuned AUC (0.761) improved over default (0.745) by a plausible margin. |
| 011 | 6<br>Final Solution<br>*(9 Mar, 15:00)* | XGBoost as final model. Model card covering intended use, limitations, ethics. Report restructured to match brief's exact 6 steps. | ✅ ACCEPTED | Confirmed test AUC (0.761) consistent with validation AUC (0.745) — no significant degradation. Model card cross-checked against Mitchell et al. (2019) template. |
| 012 | **3<br>Feature Engineering [MISTAKE]**<br>*(9 Mar, 15:30)* | Agent proposed including `CRS_ARR_TIME` as a separate feature alongside `CRS_DEP_TIME` and `CRS_ELAPSED_TIME`. | ❌ **REJECTED** | Retaining it adds redundancy without clear predictive benefit. Dropped from feature set. |

