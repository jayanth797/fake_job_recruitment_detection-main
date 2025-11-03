"""
Enhanced text preprocessing with metadata and rule-based features for fake job detection.

Features:
1. TF-IDF from text columns (title, company_profile, description, requirements, benefits)
2. Metadata features (telecommuting, has_company_logo, has_questions, employment_type, location)
3. Rule-based features (contains_fee, contains_bank, contains_hurry, etc.)
4. Concatenated features for XGBoost training
"""

import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def preprocess_text(text):
    """Basic text preprocessing function"""
    if pd.isna(text) or not isinstance(text, str):
        return ''
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove special characters and digits, keep spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    
    # Join tokens back into text
    return ' '.join(tokens)

def extract_rule_based_features(text):
    """Extract rule-based binary features from text"""
    if pd.isna(text) or not isinstance(text, str):
        text = ''
    
    text_lower = text.lower()
    
    features = {}
    
    # Suspicious keywords
    suspicious_patterns = {
        'contains_fee': ['registration fee', 'application fee', 'processing fee', 'fee required'],
        'contains_bank': ['bank details', 'bank account', 'account number', 'routing number'],
        'contains_hurry': ['hurry', 'limited time', 'urgent', 'immediate', 'quick', 'fast'],
        'contains_money': ['earn money', 'make money', 'cash', 'dollars', '$', 'salary'],
        'contains_remote': ['work from home', 'remote work', 'telecommute', 'online'],
        'contains_commission': ['commission', 'bonus', 'incentive', 'performance pay'],
        'contains_training': ['training provided', 'no experience needed', 'will train'],
        'contains_mlm': ['multi level', 'network marketing', 'pyramid', 'recruitment']
    }
    
    for feature_name, patterns in suspicious_patterns.items():
        features[feature_name] = any(pattern in text_lower for pattern in patterns)
    
    return features

def prepare_metadata_features(df):
    """Prepare metadata features from the dataset"""
    # Convert boolean columns
    boolean_columns = ['telecommuting', 'has_company_logo', 'has_questions']
    for col in boolean_columns:
        if col in df.columns:
            df[col] = df[col].map({'t': 1, 'f': 0, True: 1, False: 0}).fillna(0)
    
    # Handle employment_type (one-hot encoding)
    if 'employment_type' in df.columns:
        # Fill missing values
        df['employment_type'] = df['employment_type'].fillna('Unknown')
        
        # Create one-hot encoding
        employment_dummies = pd.get_dummies(df['employment_type'], prefix='employment')
        df = pd.concat([df, employment_dummies], axis=1)
    
    # Handle location (optional one-hot for major cities)
    if 'location' in df.columns:
        # Extract country/state for major locations
        df['location_clean'] = df['location'].fillna('Unknown')
        
        # Create location features
        location_features = {
            'location_us': df['location_clean'].str.contains('US|United States|USA', case=False, na=False),
            'location_remote': df['location_clean'].str.contains('Remote|Work from Home', case=False, na=False),
            'location_ny': df['location_clean'].str.contains('NY|New York', case=False, na=False),
            'location_ca': df['location_clean'].str.contains('CA|California', case=False, na=False),
            'location_tx': df['location_clean'].str.contains('TX|Texas', case=False, na=False)
        }
        
        for feature_name, feature_values in location_features.items():
            df[feature_name] = feature_values.astype(int)
        
        # Remove the original location columns to avoid string conversion issues
        df = df.drop(['location', 'location_clean'], axis=1)
    
    return df

def create_feature_pipeline():
    """Create the complete feature pipeline"""
    # Text preprocessing for TF-IDF
    text_preprocessor = Pipeline([
        ('text_clean', TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            stop_words='english',
            strip_accents='unicode'
        ))
    ])
    
    # Combine text columns
    text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    
    # Create column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('text_features', text_preprocessor, 'combined_text'),
        ],
        remainder='passthrough'
    )
    
    return preprocessor

def main():
    print("Loading dataset...")
    df = pd.read_csv('data/DataSet.csv')
    print(f'Dataset shape: {df.shape}')
    
    # Apply text preprocessing
    print("\nPreprocessing text columns...")
    text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    
    for col in text_columns:
        print(f"Processing {col}...")
        df[f'{col}_processed'] = df[col].apply(preprocess_text)
    
    # Combine all text columns for TF-IDF
    df['combined_text'] = df[[f'{col}_processed' for col in text_columns]].fillna('').agg(' '.join, axis=1)
    
    # Extract rule-based features
    print("\nExtracting rule-based features...")
    rule_features = df['combined_text'].apply(extract_rule_based_features)
    rule_df = pd.DataFrame(rule_features.tolist())
    df = pd.concat([df, rule_df], axis=1)
    
    # Prepare metadata features
    print("\nPreparing metadata features...")
    df = prepare_metadata_features(df)
    
    # Create feature pipeline
    print("\nCreating feature pipeline...")
    feature_pipeline = create_feature_pipeline()
    
    # Prepare features for training
    print("\nPreparing features for training...")
    
    # Select feature columns (excluding original text and processed text)
    exclude_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits', 
                    'fraudulent', 'in_balanced_dataset'] + [f'{col}_processed' for col in text_columns]
    
    # Include combined_text for TF-IDF and numeric columns for other features
    feature_cols = ['combined_text'] + [col for col in df.columns if col not in exclude_cols and col != 'combined_text' and df[col].dtype in ['int64', 'float64', 'bool']]
    
    # Convert any remaining non-numeric columns to numeric (except combined_text)
    for col in feature_cols:
        if col != 'combined_text' and df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            except:
                df[col] = 0
    
    # Create feature matrix
    X = df[feature_cols].copy()
    y = df['fraudulent'].map({'t': 1, 'f': 0, True: 1, False: 0})
    
    # Handle missing values
    X = X.fillna(0)
    
    # Save processed data
    print("\nSaving processed data...")
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/enhanced_processed_jobs.csv', index=False)
    
    # Save feature columns info
    feature_info = {
        'feature_columns': feature_cols,
        'text_columns': text_columns,
        'rule_based_features': list(rule_df.columns),
        'metadata_features': [col for col in feature_cols if col not in rule_df.columns and col != 'combined_text']
    }
    
    joblib.dump(feature_info, 'models/feature_info.joblib')
    
    print(f"Processing complete!")
    print(f"Total features: {len(feature_cols)}")
    print(f"Text features: {len(text_columns)}")
    print(f"Rule-based features: {len(rule_df.columns)}")
    print(f"Metadata features: {len(feature_info['metadata_features'])}")
    print(f"Processed data saved to 'data/enhanced_processed_jobs.csv'")
    print(f"Feature info saved to 'models/feature_info.joblib'")

if __name__ == "__main__":
    main()
