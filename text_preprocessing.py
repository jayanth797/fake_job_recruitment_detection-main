
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import string

# Basic text preprocessing function
def preprocess_text(text):
    if isinstance(text, str):
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [t for t in tokens if t not in stop_words]
        
        # Join tokens back into text
        return ' '.join(tokens)
    return ''

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('data/DataSet.csv')
print('Dataset shape:', df.shape)

# Apply preprocessing to text columns
print("\nPreprocessing text columns...")
text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']

for col in text_columns:
    print(f"Processing {col}...")
    df[f'{col}_processed'] = df[col].apply(preprocess_text)

# Save processed data
print("\nSaving processed data...")
df.to_csv('data/processed_job_postings.csv', index=False)
print("Processing complete! Processed data saved to 'data/processed_job_postings.csv'") 