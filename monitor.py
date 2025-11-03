"""
Monitoring and drift detection for Fake Job Detection.

Functions:
- Load recent predictions (from a CSV log) and compute: Precision@TopK, Recall, PR-AUC, positive rate
- Plot calibration curve and save under metrics/
- Compare current score distribution with training distribution via PSI and KS-test
- If drift exceeds thresholds from config.yaml, exit with non-zero code or trigger retraining downstream

Inputs:
- config.yaml: contains paths, thresholds, alert hooks (email/slack placeholders)
- metrics/predictions_latest.csv: columns [probability,label(optional)] for the last period
- metrics/training_scores.csv: baseline probability distribution from training

Outputs:
- metrics/monitor_log.csv: rolling log of metrics and drift
- metrics/calibration_latest.png: calibration plot
"""

import os
import sys
import json
import time
import yaml
import joblib
import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score
from scipy.stats import ks_2samp


def read_config(path: str = 'config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dirs():
    Path('metrics').mkdir(exist_ok=True)


def load_scores(pred_path: str) -> pd.DataFrame:
    df = pd.read_csv(pred_path)
    if 'probability' not in df.columns:
        raise ValueError("predictions CSV must contain 'probability' column")
    return df


def compute_metrics(df: pd.DataFrame, topk: float = 0.05) -> dict:
    p = df['probability'].values
    # Positive rate
    positive_rate = float((p >= 0.5).mean())

    # PR-AUC (needs labels). If missing labels, set NaN
    if 'label' in df.columns:
        y = df['label'].values.astype(int)
        pr_auc = float(average_precision_score(y, p))
        # Precision@TopK, Recall at TopK
        k = max(1, int(len(p) * topk))
        idx = np.argsort(-p)[:k]
        y_top = y[idx]
        prec_at_k = float(y_top.mean()) if k > 0 else float('nan')
        # recall@k = true positives in top-k / total positives
        recall_at_k = float(y_top.sum() / max(1, y.sum()))
    else:
        pr_auc = float('nan'); prec_at_k = float('nan'); recall_at_k = float('nan')

    return {
        'positive_rate': positive_rate,
        'pr_auc': pr_auc,
        'precision_at_topk': prec_at_k,
        'recall_at_topk': recall_at_k,
    }


def plot_calibration(df: pd.DataFrame, out_path: str):
    if 'label' not in df.columns:
        return
    y = df['label'].values.astype(int)
    p = df['probability'].values
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy='uniform')
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    plt.plot(mean_pred, frac_pos, 'o-', label='Model')
    plt.xlabel('Mean predicted probability')
    plt.ylabel('Fraction of positives')
    plt.title('Calibration Curve (latest)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_probability_histogram(df: pd.DataFrame, out_path: str):
    p = df['probability'].values
    plt.figure(figsize=(6, 4))
    plt.hist(p, bins=20, range=(0, 1), color='#4e79a7', alpha=0.85, edgecolor='white')
    plt.xlabel('Predicted probability')
    plt.ylabel('Count')
    plt.title('Probability Histogram (latest)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    # Population Stability Index between expected and actual distributions
    # Both arrays are probabilities [0,1]
    cutpoints = np.linspace(0, 1, bins + 1)
    def bucketize(x):
        hist, _ = np.histogram(x, bins=cutpoints)
        # Avoid zeros
        hist = np.where(hist == 0, 1, hist)
        pct = hist / hist.sum()
        return pct
    e_pct = bucketize(expected)
    a_pct = bucketize(actual)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def ks_test(expected: np.ndarray, actual: np.ndarray) -> Tuple[float, float]:
    # Returns (statistic, pvalue)
    stat, p = ks_2samp(expected, actual)
    return float(stat), float(p)


def append_log(row: dict, log_path: str):
    exists = os.path.exists(log_path)
    df = pd.DataFrame([row])
    df.to_csv(log_path, mode='a', header=not exists, index=False)


def main():
    ensure_dirs()
    cfg = read_config('config.yaml')
    pred_path = cfg['monitoring']['predictions_csv']
    base_path = cfg['monitoring']['training_scores_csv']
    topk = float(cfg['monitoring'].get('precision_topk', 0.05))
    log_path = cfg['monitoring'].get('monitor_log', 'metrics/monitor_log.csv')

    df_curr = load_scores(pred_path)
    metrics = compute_metrics(df_curr, topk=topk)

    # Calibration plot
    plot_calibration(df_curr, cfg['monitoring'].get('calibration_plot', 'metrics/calibration_latest.png'))
    # Probability histogram
    plot_probability_histogram(df_curr, cfg['monitoring'].get('prob_hist', 'metrics/prob_hist_latest.png'))

    # Drift detection
    expected = pd.read_csv(base_path)['probability'].values
    actual = df_curr['probability'].values
    cur_psi = psi(expected, actual, bins=int(cfg['drift'].get('psi_bins', 10)))
    ks_stat, ks_p = ks_test(expected, actual)

    drift = {
        'psi': cur_psi,
        'ks_stat': ks_stat,
        'ks_p': ks_p,
        'psi_alert': cur_psi > float(cfg['drift']['psi_threshold']),
        'ks_alert': ks_p < float(cfg['drift']['ks_p_threshold']),
    }

    # Log row
    row = {
        'timestamp': int(time.time()),
        **metrics,
        **drift,
    }
    append_log(row, log_path)

    # Alerts (placeholder)
    if drift['psi_alert'] or drift['ks_alert']:
        print('Drift detected. PSI or KS exceeded threshold.')
        # Here you could POST to a Slack webhook or send email using cfg['alerts']
        # For CI/pipeline triggers, exit non-zero to kick off retraining job
        sys.exit(2)

    print('Monitoring completed OK.')


if __name__ == '__main__':
    main()


