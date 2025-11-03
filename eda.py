import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import numpy as np

# Set style for better visualizations
sns.set_theme()

# Load the processed data
print("Loading processed data...")
df = pd.read_csv('data/processed_job_postings.csv')
print(f"Dataset shape: {df.shape}")

# Convert fraudulent column to numeric
df['fraudulent'] = (df['fraudulent'] == 't').astype(int)

# 1. Basic Statistics and Class Distribution
print("\n=== Class Distribution ===")
fraud_dist = df['fraudulent'].value_counts()
print("\nFraud Distribution:")
print("Legitimate (0):", fraud_dist[0])
print("Fraudulent (1):", fraud_dist[1])
print(f"\nFraud Percentage: {(fraud_dist[1] / len(df)) * 100:.2f}%")

# Create fraud distribution plot
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='fraudulent')
plt.title('Distribution of Fraudulent vs Legitimate Job Postings')
plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])
plt.savefig('fraud_distribution.png')
plt.close()

# 2. Analyze text length distributions
print("\n=== Text Length Analysis ===")
text_columns = ['title_processed', 'company_profile_processed', 
                'description_processed', 'requirements_processed', 
                'benefits_processed']

for col in text_columns:
    df[f'{col}_length'] = df[col].str.len()
    print(f"\n{col} length statistics:")
    print(df[f'{col}_length'].describe())

    # Create length distribution plots
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='fraudulent', y=f'{col}_length')
    plt.title(f'Text Length Distribution by Class - {col}')
    plt.xticks([0, 1], ['Legitimate', 'Fraudulent'])
    plt.savefig(f'{col}_length_dist.png')
    plt.close()

# 3. Most common words analysis
def get_top_words(text_series, n=20):
    words = ' '.join(text_series.fillna('')).split()
    return pd.DataFrame(Counter(words).most_common(n), 
                       columns=['word', 'count'])

print("\n=== Most Common Words Analysis ===")
for col in text_columns:
    print(f"\nTop 20 words in {col}:")
    top_words = get_top_words(df[col])
    print(top_words)
    
    # Create word frequency plots
    plt.figure(figsize=(12, 6))
    sns.barplot(data=top_words.head(10), x='word', y='count')
    plt.title(f'Top 10 Words - {col}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{col}_top_words.png')
    plt.close()

# 4. Correlation between text lengths and fraud
print("\n=== Length Correlation with Fraud ===")
length_cols = [col for col in df.columns if col.endswith('_length')]
correlations = df[length_cols + ['fraudulent']].corr()['fraudulent'].sort_values()
print("\nCorrelations with fraudulent label:")
print(correlations)

# Create correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df[length_cols + ['fraudulent']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap - Text Lengths vs Fraud')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

print("\nEDA completed! Visualizations have been saved as PNG files.") 