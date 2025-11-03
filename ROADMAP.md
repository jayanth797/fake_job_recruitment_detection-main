Model enhancement roadmap
=========================

Immediate (deployed)
- Serving: TF-IDF + BERT (mean-pooled) features with XGBoost classifier.
- Confidence calibrated by distance to threshold in API.

Benchmarks (from benchmark_report.txt)
- TFIDF + LR: accuracy 0.952, recall 0.860, precision 0.512, ROC-AUC 0.975, ~1.2 ms/sample.
- TFIDF + BERT + XGB: accuracy 0.980, recall 0.667, precision 1.000, ROC-AUC 0.986, ~74 ms/sample.

Short-term improvements (1-2 days)
- Hyperparameter tuning (XGBoost): learning_rate, max_depth, n_estimators, subsample, colsample_bytree (Optuna/RandomizedSearchCV).
- TF-IDF features: add 1-3 grams, custom stopwords; optionally cap max_features to manage size.
- Dimensionality reduction: TruncatedSVD (e.g., 256-512 comps) on TF-IDF before XGB to reduce latency.
- Threshold optimization: choose threshold maximizing F1 or business-weighted cost on validation.
- Probability calibration: Platt/Isotonic on validation to improve confidence reliability.

Medium-term (3-7 days)
- Replace mean-pooled BERT with CLS pooling or lightweight sentence encoder (e.g., all-MiniLM-L6-v2) for faster inference.
- Batch and cache embeddings for similar-jobs search; precompute dataset embeddings offline.
- Export XGBoost to JSON and load Booster for faster inference; or use ONNXRuntime for the whole pipeline (TF-IDF SVD + XGB).
- Add class-weighting or focal loss surrogate (scale_pos_weight) to improve recall on fraud class.

Long-term (1-2 weeks)
- Fine-tune DistilBERT/Small BERT on labeled dataset (single-seq classification) with early stopping and mixed precision.
- Export to ONNX with optimized graph (fp16 if GPU) for serving; benchmark latency vs. XGBoost.
- A/B test deployment (XGB vs. fine-tuned transformer) behind a feature flag; route high-risk cases to higher-accuracy model.

Operational recommendations
- Choose threshold per business need: lower threshold for higher recall (catch more fraud); higher threshold for precision.
- Offer two endpoints: low-latency (TF-IDF + XGB) and high-accuracy (Transformer) for batch.
- Monitor drift: track word distributions and calibration over time; retrain monthly or when drift is detected.

Monitoring & Retraining
=======================

- Monitoring (weekly): Run `monitor.py` on a schedule (cron/Airflow/GitHub Actions). It reads recent prediction scores from `metrics/predictions_latest.csv`, computes Precision@TopK, Recall, PR-AUC, positive rate, and plots a calibration curve to `metrics/calibration_latest.png`. Metrics are appended to `metrics/monitor_log.csv`.
- Drift detection: `monitor.py` compares recent probability distribution against the training baseline in `metrics/training_scores.csv` using PSI and KS-test. Thresholds are configurable in `config.yaml` (`drift.psi_threshold`, `drift.ks_p_threshold`). If exceeded, the process exits non-zero so the scheduler can trigger retraining.
- Retraining: `retrain.py` executes `train_pipeline_full.py` (and optional threshold selection), then versions artifacts in `models/vN/`. Update services to point to the new version, and optionally archive or clean old versions.
- Configuration: `config.yaml` defines paths, thresholds, monitoring cadence, and alert hooks (Slack/email placeholders).


