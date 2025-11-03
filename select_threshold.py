import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, fbeta_score


def main() -> None:
    df = pd.read_csv('data/processed_job_postings.csv')
    if df['fraudulent'].dtype == object:
        df['fraudulent'] = (df['fraudulent'] == 't').astype(int)

    X = df[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('')
    y = df['fraudulent'].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=2000, random_state=42, stratify=y
    )

    pipe = joblib.load('models/best_pipeline.joblib')
    y_proba = pipe.predict_proba(X_val)[:, 1]

    thresholds = np.linspace(0.05, 0.95, 19)
    best = {
        'f1': {'score': -1, 'thr': 0.5},
        'f2': {'score': -1, 'thr': 0.5},
    }
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_val, y_pred)
        f2 = fbeta_score(y_val, y_pred, beta=2)
        if f1 > best['f1']['score']:
            best['f1'] = {'score': float(f1), 'thr': float(t)}
        if f2 > best['f2']['score']:
            best['f2'] = {'score': float(f2), 'thr': float(t)}

    # choose f2 as primary for recall
    selected = best['f2']['thr']
    out = {
        'selected_threshold': selected,
        'f1_best': best['f1'],
        'f2_best': best['f2']
    }
    os.makedirs('models', exist_ok=True)
    with open('models/threshold.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('Saved models/threshold.json:', out)


if __name__ == '__main__':
    main()


