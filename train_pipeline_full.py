"""
Production-ready Fake Job Detection pipeline supporting LR, XGBoost, and DistilBERT.

Features:
- Load final_jobs.csv with [title, description, company, location, salary, requirements, label]
- Text cleaning + TF-IDF (1-2 grams, 30k features) for LR/XGB, English stopwords
- DistilBERT fine-tuning (optional) with HuggingFace
- Isotonic probability calibration for LR and XGB
- Threshold optimization (maximize F2) per model
- Persist artifacts per model:
  - models/vectorizer.joblib
  - models/best_lr.joblib, models/lr_threshold.json
  - models/best_xgb.joblib, models/xgb_threshold.json
  - models/distilbert/ (HF save_pretrained), models/bert_threshold.json
- predict_job(text, model="xgb") helper for deployment

Monitoring guidance:
- Track weekly: Precision@TopK, Recall, PR-AUC, positive rate.
- Recalibrate or retrain monthly / on drift (distribution shifts, performance drop).
- Dual thresholds: review_threshold = best_f2_thr, block_threshold = 0.7.
- Use DistilBERT for batch QA/high-accuracy; LR/XGB for low-latency API.
"""

import os
import re
import json
import string
import argparse
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    classification_report, fbeta_score
)
from xgboost import XGBClassifier

# Optional dependencies
try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    OPTUNA_AVAILABLE = False

try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
    )
    import datasets
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False

PUNCT_TABLE = str.maketrans('', '', string.punctuation)


# 1) Data loading
def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Flexible schema handling and fallbacks
    if 'title' not in df.columns and 'title_processed' in df.columns:
        df['title'] = df['title_processed']
    if 'description' not in df.columns and 'description_processed' in df.columns:
        df['description'] = df['description_processed']
    if 'requirements' not in df.columns and 'requirements_processed' in df.columns:
        df['requirements'] = df['requirements_processed']
    if 'company' not in df.columns:
        df['company'] = df.get('company_profile', '').fillna('').astype(str).str.slice(0, 50)
    if 'location' not in df.columns:
        df['location'] = df.get('location_clean', df.get('location', '')).fillna('')
    if 'salary' not in df.columns:
        df['salary'] = df.get('salary_range', '').fillna('')

    # Map label/fraudulent
    if 'label' in df.columns:
        df['label'] = df['label'].astype(str).str.lower().map({'real': 0, 'fake': 1})
    elif 'fraudulent' in df.columns:
        df['label'] = df['fraudulent'].astype(int).map({0: 0, 1: 1})
    else:
        raise ValueError("CSV must contain 'label' (real/fake) or 'fraudulent' (0/1)")

    required = ['title', 'description', 'company', 'location', 'salary', 'requirements', 'label']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV after mapping: {missing}")
    if not df['label'].isin([0, 1]).all():
        raise ValueError("label values must be binary (0/1) after mapping")
    for c in ['title', 'description', 'company', 'location', 'salary', 'requirements']:
        df[c] = df[c].fillna('').astype(str)
    return df


def concat_text(df: pd.DataFrame) -> pd.Series:
    cols = ['title', 'description', 'company', 'location', 'salary', 'requirements']
    return df[cols].fillna('').agg(' '.join, axis=1)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.lower().translate(PUNCT_TABLE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def split_70_15_15(X: pd.Series, y: np.ndarray) -> Tuple:
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


# 2) Preprocessing (TF-IDF)
def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, stop_words='english', lowercase=True)


# Helper: metrics and threshold selection
def eval_pr_roc(name: str, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    pr_auc = average_precision_score(y_true, y_proba)
    roc = roc_auc_score(y_true, y_proba)
    print(f"{name}: PR-AUC={pr_auc:.3f} | ROC-AUC={roc:.3f}")
    return {'pr_auc': float(pr_auc), 'roc_auc': float(roc)}


def best_f2_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 19)
    f2s = [fbeta_score(y_true, (y_proba >= t).astype(int), beta=2) for t in thresholds]
    i = int(np.argmax(f2s))
    return float(f2s[i]), float(thresholds[i])


# 3a) Logistic Regression (calibrated)
def train_lr(Xtr_txt, ytr, Xval_txt, yval, vec: TfidfVectorizer) -> Tuple[CalibratedClassifierCV, Dict[str, float]]:
    vec.fit(Xtr_txt)
    Xtr = vec.transform(Xtr_txt)
    Xval = vec.transform(Xval_txt)

    base = LogisticRegression(max_iter=2000, solver='liblinear', C=1.0, penalty='l2', class_weight='balanced')
    clf = CalibratedClassifierCV(base_estimator=base, method='isotonic', cv=5)
    clf.fit(Xtr, ytr)

    val_proba = clf.predict_proba(Xval)[:, 1]
    metrics = eval_pr_roc('LR(val)', yval, val_proba)
    f2, thr = best_f2_threshold(yval, val_proba)
    print(f"LR: Best F2={f2:.3f} at threshold={thr:.2f}")
    return clf, {'f2': f2, 'threshold': thr, **metrics}


# 3b) XGBoost (calibrated, optional Optuna)
def default_xgb_params(spw: float) -> Dict[str, Any]:
    return dict(
        n_estimators=400, max_depth=6, learning_rate=0.06, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=3, reg_alpha=0.001, reg_lambda=2,
        scale_pos_weight=spw, objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=-1
    )


def tune_xgb_optuna(X, y, spw: float) -> Dict[str, Any]:
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 900, step=100),
            'max_depth': trial.suggest_int('max_depth', 4, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.03, 0.12),
            'subsample': trial.suggest_float('subsample', 0.7, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 0.01),
            'reg_lambda': trial.suggest_float('reg_lambda', 1.0, 4.0),
            'scale_pos_weight': spw,
            'objective': 'binary:logistic', 'eval_metric': 'logloss', 'tree_method': 'hist', 'n_jobs': -1
        }
        model = XGBClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        for tr, va in cv.split(X, y):
            model.fit(X[tr], y[tr])
            proba = model.predict_proba(X[va])[:, 1]
            f2, _ = best_f2_threshold(y[va], proba)
            scores.append(f2)
        return float(np.mean(scores))

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=40, show_progress_bar=False)
    return study.best_trial.params


def train_xgb(Xtr_txt, ytr, Xval_txt, yval, vec: TfidfVectorizer, use_optuna: bool) -> Tuple[CalibratedClassifierCV, Dict[str, float]]:
    vec.fit(Xtr_txt)
    Xtr = vec.transform(Xtr_txt)
    Xval = vec.transform(Xval_txt)

    neg, pos = int((ytr == 0).sum()), int((ytr == 1).sum())
    spw = max(1.0, float(neg) / max(1, pos))
    params = default_xgb_params(spw)

    if use_optuna and OPTUNA_AVAILABLE:
        tuned = tune_xgb_optuna(Xtr, ytr, spw)
        params.update(tuned)
        print("Optuna best params:", tuned)

    base = XGBClassifier(**params)
    base.fit(Xtr, ytr)
    clf = CalibratedClassifierCV(base_estimator=base, method='isotonic', cv=5)
    clf.fit(Xtr, ytr)

    val_proba = clf.predict_proba(Xval)[:, 1]
    metrics = eval_pr_roc('XGB(val)', yval, val_proba)
    f2, thr = best_f2_threshold(yval, val_proba)
    print(f"XGB: Best F2={f2:.3f} at threshold={thr:.2f}")
    return clf, {'f2': f2, 'threshold': thr, **metrics}


# 3c) DistilBERT fine-tuning
def train_bert(Xtr_txt, ytr, Xval_txt, yval, model_name: str = 'distilbert-base-uncased') -> Tuple[str, Dict[str, float]]:
    if not HF_AVAILABLE:
        raise RuntimeError("transformers/datasets not available. Install transformers datasets.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def to_ds(texts, labels):
        return datasets.Dataset.from_dict({'text': list(texts), 'label': list(labels)})

    def tok(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=128)

    train_ds = to_ds(Xtr_txt, ytr).map(tok, batched=True)
    val_ds = to_ds(Xval_txt, yval).map(tok, batched=True)
    train_ds = train_ds.remove_columns(['text'])
    val_ds = val_ds.remove_columns(['text'])
    train_ds.set_format('torch')
    val_ds.set_format('torch')

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    # Freeze all but last 2 transformer layers
    for name, param in model.named_parameters():
        param.requires_grad = ('transformer.layer.4' in name) or ('transformer.layer.5' in name) or ('classifier' in name)

    args = TrainingArguments(
        output_dir='models/distilbert_out',
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        logging_steps=100
    )

    # Compute PR-AUC on validation each epoch
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = (1 / (1 + np.exp(-logits)))[:, 1]
        pr_auc = average_precision_score(labels, probs)
        return {'pr_auc': pr_auc}

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, tokenizer=tokenizer, compute_metrics=compute_metrics)
    trainer.train()

    # Evaluate PR-AUC and find F2 threshold
    preds = trainer.predict(val_ds)
    logits = preds.predictions
    val_proba = (1 / (1 + np.exp(-logits)))[:, 1]
    pr_auc = average_precision_score(yval, val_proba)
    roc = roc_auc_score(yval, val_proba)
    print(f"BERT(val): PR-AUC={pr_auc:.3f} | ROC-AUC={roc:.3f}")
    f2, thr = best_f2_threshold(yval, val_proba)
    print(f"BERT: Best F2={f2:.3f} at threshold={thr:.2f}")

    save_dir = 'models/distilbert'
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    return save_dir, {'f2': f2, 'threshold': thr, 'pr_auc': float(pr_auc), 'roc_auc': float(roc)}


# Saving helpers
def save_threshold(model_key: str, thr: float, out_dir: str = 'models') -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{model_key}_threshold.json"), 'w', encoding='utf-8') as f:
        json.dump({'threshold': float(thr)}, f, indent=2)


def save_vectorizer(vec: TfidfVectorizer, out_dir: str = 'models') -> None:
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(vec, os.path.join(out_dir, 'vectorizer.joblib'))


# 6) Deployment API helper
def predict_job(text: str, model: str = 'xgb') -> Dict[str, Any]:
    text_clean = clean_text(text)
    if model == 'lr':
        vec = joblib.load('models/vectorizer.joblib')
        clf = joblib.load('models/best_lr.joblib')
        thr = _load_thr('models/lr_threshold.json', 0.5)
        proba = float(clf.predict_proba(vec.transform([text_clean]))[0][1])
    elif model == 'xgb':
        vec = joblib.load('models/vectorizer.joblib')
        clf = joblib.load('models/best_xgb.joblib')
        thr = _load_thr('models/xgb_threshold.json', 0.5)
        proba = float(clf.predict_proba(vec.transform([text_clean]))[0][1])
    elif model == 'bert':
        if not HF_AVAILABLE:
            raise RuntimeError('transformers not available')
        tokenizer = AutoTokenizer.from_pretrained('models/distilbert')
        model_hf = AutoModelForSequenceClassification.from_pretrained('models/distilbert')
        thr = _load_thr('models/bert_threshold.json', 0.5)
        toks = tokenizer([text_clean], truncation=True, padding='max_length', max_length=128, return_tensors='pt')
        with np.errstate(over='ignore'):
            import torch
            model_hf.eval()
            with torch.no_grad():
                logits = model_hf(**{k: v for k, v in toks.items()}).logits.cpu().numpy()
            proba = float(1 / (1 + np.exp(-logits))[0, 1])
    else:
        raise ValueError("model must be one of {'lr','xgb','bert'}")
    label = 'fake' if proba >= thr else 'real'
    return {'label': label, 'probability': proba, 'threshold': thr}


def _load_thr(path: str, default_thr: float) -> float:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return float(json.load(f).get('threshold', default_thr))
    except Exception:
        return default_thr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='final_jobs.csv')
    parser.add_argument('--models', nargs='+', default=['lr', 'xgb'], help="Which models to train: lr xgb bert")
    parser.add_argument('--optuna', action='store_true', help='Use Optuna for XGB tuning (if installed)')
    args = parser.parse_args()

    print('Loading dataset...')
    df = load_dataset(args.csv)
    X_all = concat_text(df).apply(clean_text)
    y_all = df['label'].values
    Xtr_txt, Xval_txt, Xte_txt, ytr, yval, yte = split_70_15_15(X_all, y_all)

    # Prepare single TF-IDF to reuse
    tfidf = make_vectorizer()

    # Track best per model for saving
    if 'lr' in args.models:
        print('\nTraining Logistic Regression...')
        lr_clf, lr_info = train_lr(Xtr_txt, ytr, Xval_txt, yval, tfidf)
        # Save LR artifacts
        os.makedirs('models', exist_ok=True)
        joblib.dump(lr_clf, 'models/best_lr.joblib')
        save_vectorizer(tfidf)
        save_threshold('lr', lr_info['threshold'])
        # Test report at best thr
        vec = joblib.load('models/vectorizer.joblib')
        p_test = lr_clf.predict_proba(vec.transform(Xte_txt))[:, 1]
        yhat = (p_test >= lr_info['threshold']).astype(int)
        print('\nLR Test report at best F2 threshold:')
        print(classification_report(yte, yhat, digits=3))
        print(f"LR Test PR-AUC: {average_precision_score(yte, p_test):.3f} | ROC-AUC: {roc_auc_score(yte, p_test):.3f}")

    if 'xgb' in args.models:
        print('\nTraining XGBoost...')
        xgb_clf, xgb_info = train_xgb(Xtr_txt, ytr, Xval_txt, yval, tfidf, use_optuna=(args.optuna and OPTUNA_AVAILABLE))
        os.makedirs('models', exist_ok=True)
        joblib.dump(xgb_clf, 'models/best_xgb.joblib')
        save_vectorizer(tfidf)
        save_threshold('xgb', xgb_info['threshold'])
        vec = joblib.load('models/vectorizer.joblib')
        p_test = xgb_clf.predict_proba(vec.transform(Xte_txt))[:, 1]
        yhat = (p_test >= xgb_info['threshold']).astype(int)
        print('\nXGB Test report at best F2 threshold:')
        print(classification_report(yte, yhat, digits=3))
        print(f"XGB Test PR-AUC: {average_precision_score(yte, p_test):.3f} | ROC-AUC: {roc_auc_score(yte, p_test):.3f}")

    if 'bert' in args.models:
        print('\nFine-tuning DistilBERT...')
        save_dir, bert_info = train_bert(Xtr_txt, ytr, Xval_txt, yval)
        save_threshold('bert', bert_info['threshold'])
        # Evaluate on test
        if HF_AVAILABLE:
            tokenizer = AutoTokenizer.from_pretrained(save_dir)
            model_hf = AutoModelForSequenceClassification.from_pretrained(save_dir)
            toks = tokenizer(list(Xte_txt), truncation=True, padding=True, max_length=128, return_tensors='pt')
            import torch
            model_hf.eval()
            with torch.no_grad():
                logits = model_hf(**{k: v for k, v in toks.items()}).logits.cpu().numpy()
            p_test = (1 / (1 + np.exp(-logits)))[:, 1]
            yhat = (p_test >= bert_info['threshold']).astype(int)
            print('\nBERT Test report at best F2 threshold:')
            print(classification_report(yte, yhat, digits=3))
            print(f"BERT Test PR-AUC: {average_precision_score(yte, p_test):.3f} | ROC-AUC: {roc_auc_score(yte, p_test):.3f}")

    print('\nDone.')


if __name__ == '__main__':
    main()




