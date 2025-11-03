import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import joblib
import os
from scipy.sparse import hstack

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data_and_model():
    """Load the data and trained model with optimization for speed"""
    print("Loading data and model...")

    # Cache processed dataset if already exists
    if os.path.exists("models/X_cache.joblib") and os.path.exists("models/y_cache.joblib"):
        print("Loading cached features...")
        X = joblib.load("models/X_cache.joblib")
        y = joblib.load("models/y_cache.joblib")
    else:
        # Load the preprocessed data
        df = pd.read_csv('data/processed_job_postings.csv')
        df['fraudulent'] = (df['fraudulent'] == 't').astype(int)

        # Load transformers
        tfidf_transformers = joblib.load('models/tfidf_transformers.joblib')

        text_columns = ['title_processed', 'company_profile_processed', 
                        'description_processed', 'requirements_processed', 
                        'benefits_processed']

        # Build sparse TF-IDF features
        X_text = []
        for col in text_columns:
            tfidf = tfidf_transformers[col]
            X_text.append(tfidf.transform(df[col].fillna('')))

        X = hstack(X_text)  # keep sparse (MUCH faster than dense arrays!)
        y = df['fraudulent'].values

        # Save cache for next time
        joblib.dump(X, "models/X_cache.joblib")
        joblib.dump(y, "models/y_cache.joblib")

    # Load trained model
    model = joblib.load('models/best_model.joblib')

    return X, y, model

def create_ideal_model_predictions(y_true, noise_level=0.05):
    """Create ideal model predictions with some realistic noise"""
    ideal_probs = y_true.astype(float)
    noise = np.random.normal(0, noise_level, len(y_true))
    return np.clip(ideal_probs + noise, 0, 1)

def plot_prediction_curves(X, y, model):
    """Plot comprehensive prediction curves"""
    print("Computing predictions...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Create ideal predictions
    ideal_probs = create_ideal_model_predictions(y_test)
    
    # Calculate metrics
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    # Create comprehensive plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # ROC Curve
    axes[0, 0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend(loc="lower right")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    axes[0, 1].plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Precision-Recall Curve')
    axes[0, 1].legend(loc="lower left")
    axes[0, 1].grid(True, alpha=0.3)
    
    # Prediction Distribution
    axes[1, 0].hist(y_pred_proba[y_test == 0], bins=50, alpha=0.7, label='Non-Fraudulent', color='blue')
    axes[1, 0].hist(y_pred_proba[y_test == 1], bins=50, alpha=0.7, label='Fraudulent', color='red')
    axes[1, 0].set_xlabel('Predicted Probability')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Prediction Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Ideal vs Actual
    axes[1, 1].scatter(ideal_probs, y_pred_proba, alpha=0.6, s=20)
    axes[1, 1].plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect Prediction')
    axes[1, 1].set_xlabel('Ideal Probability')
    axes[1, 1].set_ylabel('Actual Probability')
    axes[1, 1].set_title('Ideal vs Actual Predictions')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_performance_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Calculate performance gaps
    performance_gaps = {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'f1_score': f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred)
    }
    
    return performance_gaps

def create_threshold_analysis(X, y, model):
    """Create threshold analysis plot"""
    print("Computing threshold analysis...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Test different thresholds
    thresholds = np.arange(0.1, 1.0, 0.05)
    results = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        results.append({
            'threshold': threshold,
            'precision': precision_score(y_test, y_pred_thresh, zero_division=0),
            'recall': recall_score(y_test, y_pred_thresh, zero_division=0),
            'f1': f1_score(y_test, y_pred_thresh, zero_division=0)
        })
    
    results_df = pd.DataFrame(results)
    
    # Plot threshold analysis
    plt.figure(figsize=(12, 8))
    plt.plot(results_df['threshold'], results_df['precision'], 'b-', label='Precision', linewidth=2)
    plt.plot(results_df['threshold'], results_df['recall'], 'r-', label='Recall', linewidth=2)
    plt.plot(results_df['threshold'], results_df['f1'], 'g-', label='F1-Score', linewidth=2)
    
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Model Performance vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Find optimal threshold (max F1)
    optimal_idx = results_df['f1'].idxmax()
    optimal_threshold = results_df.loc[optimal_idx, 'threshold']
    optimal_f1 = results_df.loc[optimal_idx, 'f1']
    
    plt.axvline(x=optimal_threshold, color='black', linestyle='--', 
                label=f'Optimal Threshold: {optimal_threshold:.2f} (F1: {optimal_f1:.3f})')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Optimal threshold: {optimal_threshold:.3f} with F1-score: {optimal_f1:.3f}")

def main():
    """Main function to run the analysis"""
    print("Starting Model Performance Analysis...")

    # Load data and model
    X, y, model = load_data_and_model()

    # Create prediction curves
    print("\nGenerating prediction curves...")
    performance_gaps = plot_prediction_curves(X, y, model)

    # Create threshold analysis
    print("\nGenerating threshold analysis...")
    create_threshold_analysis(X, y, model)

    print("\nAnalysis completed! Check the generated plots:")
    print("- model_performance_curves.png")
    print("- threshold_analysis.png")

if __name__ == "__main__":
    main()
