import time
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from pipeline_utils import PrefitTfidfByColumn


def load_dataset(sample_n: int | None = 8000, random_state: int = 42) -> pd.DataFrame:
    df = pd.read_csv('data/processed_job_postings.csv')
    if df['fraudulent'].dtype == object:
        df['fraudulent'] = (df['fraudulent'] == 't').astype(int)
    if sample_n is not None and len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=random_state)
    return df


def build_lr_pipeline(tfidf_map_path: str) -> Pipeline:
    tfidf_map: Dict[str, Any] = joblib.load(tfidf_map_path)
    columns_order = list(tfidf_map.keys())
    transformer = PrefitTfidfByColumn(tfidf_map, columns_order)
    clf = LogisticRegression(max_iter=2000, solver='liblinear', class_weight='balanced')
    pipe = Pipeline([
        ("features", transformer),
        ("clf", clf),
    ])
    return pipe


def evaluate_pipeline(name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    t0 = time.time()
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    proba_time = time.time() - t0

    t1 = time.time()
    y_pred = (y_proba >= 0.5).astype(int)
    pred_time = time.time() - t1

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
    try:
        roc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc = float('nan')

    per_sample_proba_ms = (proba_time / len(X_test)) * 1000.0
    per_sample_pred_ms = (pred_time / len(X_test)) * 1000.0

    return {
        'model': name,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc,
        'latency_ms_per_sample_proba': per_sample_proba_ms,
        'latency_ms_per_sample_pred': per_sample_pred_ms,
    }


def main() -> None:
    print('Loading data...')
    df = load_dataset(sample_n=6000)
    X = df[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('')
    y = df['fraudulent'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1000, random_state=42, stratify=y
    )

    print('Building LR baseline...')
    lr_pipe = build_lr_pipeline('models/tfidf_transformers.joblib')
    print('Training LR baseline...')
    lr_pipe.fit(X_train, y_train)

    print('Loading deployed pipeline (TF-IDF + BERT + XGBoost)...')
    deployed_pipe: Pipeline = joblib.load('models/best_pipeline.joblib')

    print('Evaluating...')
    results = []
    results.append(evaluate_pipeline('TFIDF + LogisticRegression', lr_pipe, X_test, y_test))
    # To keep runtime reasonable, evaluate deployed model on a subset for latency
    subset = min(len(X_test), 300)
    results.append(evaluate_pipeline('TFIDF + BERT + XGBoost (deployed)', deployed_pipe, X_test.iloc[:subset], y_test[:subset]))

    lines = []
    lines.append('Model Benchmark Report\n')
    lines.append('=======================\n\n')
    for r in results:
        lines.append(f"Model: {r['model']}\n")
        lines.append(f"  accuracy: {r['accuracy']:.3f}\n")
        lines.append(f"  precision: {r['precision']:.3f}\n")
        lines.append(f"  recall: {r['recall']:.3f}\n")
        lines.append(f"  f1: {r['f1']:.3f}\n")
        lines.append(f"  roc_auc: {r['roc_auc']:.3f}\n")
        lines.append(f"  latency_ms_per_sample_proba: {r['latency_ms_per_sample_proba']:.2f}\n")
        lines.append(f"  latency_ms_per_sample_pred: {r['latency_ms_per_sample_pred']:.2f}\n\n")

    os.makedirs('.', exist_ok=True)
    with open('benchmark_report.txt', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    print('Saved benchmark_report.txt')


if __name__ == '__main__':
    main()


