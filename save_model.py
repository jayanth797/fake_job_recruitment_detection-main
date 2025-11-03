import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import os

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# Load the preprocessed data
print("Loading preprocessed data...")
df = pd.read_csv('data/processed_job_postings.csv')

# Convert target to numeric
df['fraudulent'] = (df['fraudulent'] == 't').astype(int)

# Prepare text columns for TF-IDF
text_columns = ['title_processed', 'company_profile_processed', 
                'description_processed', 'requirements_processed', 
                'benefits_processed']

# Create and fit TF-IDF vectorizers
print("\nFitting TF-IDF vectorizers...")
tfidf_transformers = {}
X_text = {}

for col in text_columns:
    print(f"Processing {col}...")
    tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
    X_text[col] = tfidf.fit_transform(df[col].fillna(''))
    tfidf_transformers[col] = tfidf

# Save TF-IDF vectorizers
print("\nSaving TF-IDF vectorizers...")
joblib.dump(tfidf_transformers, 'models/tfidf_transformers.joblib')

# Create prediction pipeline class
print("\nCreating prediction pipeline...")
class FraudDetectionPipeline:
    def __init__(self, model, tfidf_transformers):
        self.model = model
        self.tfidf_transformers = tfidf_transformers
        self.text_columns = list(tfidf_transformers.keys())
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            return text
        return ''
    
    def transform_text(self, job_posting):
        """Transform job posting text using saved TF-IDF vectorizers"""
        features = []
        
        for col in self.text_columns:
            # Preprocess text
            text = self.preprocess_text(job_posting.get(col, ''))
            
            # Transform using saved TF-IDF
            tfidf = self.tfidf_transformers[col]
            feature_vector = tfidf.transform([text]).toarray()
            features.append(feature_vector)
        
        # Combine all features
        X = np.hstack(features)
        return X
    
    def predict(self, job_posting):
        """Predict if a job posting is fraudulent"""
        # Transform text
        X = self.transform_text(job_posting)
        
        # Make prediction
        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]
        
        return {
            'is_fraudulent': bool(pred),
            'fraud_probability': float(prob[1]),
            'legitimate_probability': float(prob[0])
        }

# Save example job posting
example_posting = {
    'title_processed': 'software engineer remote position',
    'company_profile_processed': 'established tech company seeking talented developers',
    'description_processed': 'developing web applications using modern technologies',
    'requirements_processed': 'python javascript experience required bachelors degree',
    'benefits_processed': 'competitive salary health insurance remote work'
}

# Save example and pipeline class
print("\nSaving example and pipeline...")
joblib.dump(example_posting, 'models/example_posting.joblib')
with open('models/pipeline.py', 'w') as f:
    f.write('''import joblib
import numpy as np

class FraudDetectionPipeline:
    def __init__(self, model, tfidf_transformers):
        self.model = model
        self.tfidf_transformers = tfidf_transformers
        self.text_columns = list(tfidf_transformers.keys())
    
    def preprocess_text(self, text):
        """Basic text preprocessing"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            return text
        return ''
    
    def transform_text(self, job_posting):
        """Transform job posting text using saved TF-IDF vectorizers"""
        features = []
        
        for col in self.text_columns:
            # Preprocess text
            text = self.preprocess_text(job_posting.get(col, ''))
            
            # Transform using saved TF-IDF
            tfidf = self.tfidf_transformers[col]
            feature_vector = tfidf.transform([text]).toarray()
            features.append(feature_vector)
        
        # Combine all features
        X = np.hstack(features)
        return X
    
    def predict(self, job_posting):
        """Predict if a job posting is fraudulent"""
        # Transform text
        X = self.transform_text(job_posting)
        
        # Make prediction
        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]
        
        return {
            'is_fraudulent': bool(pred),
            'fraud_probability': float(prob[1]),
            'legitimate_probability': float(prob[0])
        }
''')

# Create usage example script
print("\nCreating usage example script...")
with open('models/example_usage.py', 'w') as f:
    f.write('''import joblib
from pipeline import FraudDetectionPipeline

# Load model and vectorizers
model = joblib.load('best_model.joblib')
tfidf_transformers = joblib.load('tfidf_transformers.joblib')

# Create pipeline
pipeline = FraudDetectionPipeline(model, tfidf_transformers)

# Load example job posting
example_posting = joblib.load('example_posting.joblib')

# Make prediction
result = pipeline.predict(example_posting)

print("Prediction Results:")
print(f"Is Fraudulent: {result['is_fraudulent']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
print(f"Legitimate Probability: {result['legitimate_probability']:.2%}")
''')

print("\nModel saving setup completed! After training completes, save the best model as 'models/best_model.joblib'") 