import os
import time
import joblib
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from pipeline_utils import PrefitTfidfByColumn, CombinedTfidfAndBert


def load_data():
    df = pd.read_csv('data/processed_job_postings.csv')
    if df['fraudulent'].dtype == object:
        df['fraudulent'] = (df['fraudulent'] == 't').astype(int)
    return df


def build_xgb_pipeline(tfidf_path: str, xgb_path: str, use_bert: bool = False, train_new: bool = False, bert_max_length: int = 128, bert_batch_size: int = 16) -> Pipeline:
    tfidf_map = joblib.load(tfidf_path)
    columns_order = list(tfidf_map.keys())
    if use_bert:
        transformer = CombinedTfidfAndBert(
            tfidf_map,
            columns_order,
            bert_model_name='distilbert-base-uncased',
            text_columns=['title','company_profile','description','requirements','benefits'],
            bert_max_length=bert_max_length,
            bert_batch_size=bert_batch_size,
        )
    else:
        transformer = PrefitTfidfByColumn(tfidf_map, columns_order)

    if train_new:
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            n_jobs=4,
        )
    else:
        xgb: XGBClassifier = joblib.load(xgb_path)

    pipe = Pipeline([
        ("features", transformer),
        ("clf", xgb),
    ])
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--fast', action='store_true', help='Fast mode: sample rows and smaller BERT settings')
    args = parser.parse_args()

    print("Loading data...")
    df = load_data()
    if args.fast:
        df = df.sample(n=min(len(df), 5000), random_state=42)
    X = df[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('')
    y = df['fraudulent'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building hybrid TF-IDF + BERT XGBoost pipeline and training classifier...")
    bert_max_len = 64 if args.fast else 128
    bert_bs = 8 if args.fast else 16
    pipe = build_xgb_pipeline('models/tfidf_transformers.joblib', 'models/xgboost_model.joblib', use_bert=True, train_new=True, bert_max_length=bert_max_len, bert_batch_size=bert_bs)

    # Train new classifier on combined features
    t0 = time.time()
    pipe.named_steps['clf'].set_params(verbosity=0)
    # Fit on transformed features (pipeline handles transformation)
    pipe.fit(X_train, y_train)
    print(f"Training completed in {time.time() - t0:.1f}s")

    print("Evaluating...")
    y_pred = pipe.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    os.makedirs('models', exist_ok=True)
    out_path = os.path.join('models', 'best_pipeline.joblib')
    joblib.dump(pipe, out_path)
    print(f"Saved updated XGBoost-backed pipeline to {out_path}")


if __name__ == '__main__':
    main()


