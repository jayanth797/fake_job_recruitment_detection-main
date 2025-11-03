import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv('data/processed_job_postings.csv')
    # Map labels to integers if needed
    if df['fraudulent'].dtype == object:
        df['fraudulent'] = (df['fraudulent'] == 't').astype(int)
    return df


def build_pipeline(text_columns: list[str]) -> Pipeline:
    transformers = []
    for column in text_columns:
        transformers.append(
            (
                f"tfidf_{column}",
                TfidfVectorizer(max_features=1500, ngram_range=(1, 2), lowercase=True),
                column,
            )
        )

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder='drop',
        sparse_threshold=0.3,
    )

    classifier = LogisticRegression(max_iter=2000, solver='liblinear')

    pipeline = Pipeline(
        steps=[
            ("features", column_transformer),
            ("clf", classifier),
        ]
    )
    return pipeline


def main() -> None:
    print("Loading dataset...")
    df = load_dataset()

    text_columns = [
        'title',
        'company_profile',
        'description',
        'requirements',
        'benefits',
    ]

    X = df[text_columns].fillna('')
    y = df['fraudulent'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building pipeline...")
    pipeline = build_pipeline(text_columns)

    print("Training...")
    pipeline.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    os.makedirs('models', exist_ok=True)
    out_path = os.path.join('models', 'best_pipeline.joblib')
    joblib.dump(pipeline, out_path)
    print(f"Saved pipeline to {out_path}")


if __name__ == '__main__':
    main()


