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

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data_and_model():
    """Load the data and trained model"""
    print("Loading data and model...")
    
    # Load the preprocessed data
    df = pd.read_csv('data/processed_job_postings.csv')
    df['fraudulent'] = (df['fraudulent'] == 't').astype(int)
    
    # Load the trained model and transformers
    model = joblib.load('models/best_model.joblib')
    tfidf_transformers = joblib.load('models/tfidf_transformers.joblib')
    
    # Prepare features
    text_columns = ['title_processed', 'company_profile_processed', 
                    'description_processed', 'requirements_processed', 
                    'benefits_processed']
    
    # Create features
    X_text = {}
    for col in text_columns:
        tfidf = tfidf_transformers[col]
        X_text[col] = tfidf.transform(df[col].fillna(''))
    
    X = np.hstack([X_text[col].toarray() for col in text_columns])
    y = df['fraudulent'].values
    
    return X, y, model

def create_ideal_model_predictions(y_true, noise_level=0.05):
    """Create ideal model predictions with some realistic noise"""
    ideal_probs = y_true.astype(float)
    
    # Add some noise to make it realistic
    noise = np.random.normal(0, noise_level, len(y_true))
    ideal_probs = np.clip(ideal_probs + noise, 0, 1)
    
    return ideal_probs

def plot_prediction_curves(X, y, model, save_path='model_performance_curves.png'):
    """Create comprehensive prediction curves comparing actual vs ideal model"""
    
    # Get predictions from actual model
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)
    
    # Create ideal model predictions
    ideal_probs = create_ideal_model_predictions(y)
    ideal_pred = (ideal_probs > 0.5).astype(int)
    
    # Calculate metrics for both models
    actual_f1 = f1_score(y, y_pred, pos_label=1)
    actual_precision = precision_score(y, y_pred, pos_label=1)
    actual_recall = recall_score(y, y_pred, pos_label=1)
    
    ideal_f1 = f1_score(y, ideal_pred, pos_label=1)
    ideal_precision = precision_score(y, ideal_pred, pos_label=1)
    ideal_recall = recall_score(y, ideal_pred, pos_label=1)
    
    # Create the plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance Analysis: Actual vs Ideal Model', fontsize=16, fontweight='bold')
    
    # 1. ROC Curves
    fpr_actual, tpr_actual, _ = roc_curve(y, y_pred_proba)
    fpr_ideal, tpr_ideal, _ = roc_curve(y, ideal_probs)
    
    roc_auc_actual = auc(fpr_actual, tpr_actual)
    roc_auc_ideal = auc(fpr_ideal, tpr_ideal)
    
    axes[0, 0].plot(fpr_actual, tpr_actual, color='blue', lw=2, 
                    label=f'Actual Model (AUC = {roc_auc_actual:.3f})')
    axes[0, 0].plot(fpr_ideal, tpr_ideal, color='red', lw=2, 
                    label=f'Ideal Model (AUC = {roc_auc_ideal:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    axes[0, 0].set_xlim([0.0, 1.0])
    axes[0, 0].set_ylim([0.0, 1.05])
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curves')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Precision-Recall Curves
    precision_actual, recall_actual, _ = precision_recall_curve(y, y_pred_proba)
    precision_ideal, recall_ideal, _ = precision_recall_curve(y, ideal_probs)
    
    pr_auc_actual = auc(recall_actual, precision_actual)
    pr_auc_ideal = auc(recall_ideal, precision_ideal)
    
    axes[0, 1].plot(recall_actual, precision_actual, color='blue', lw=2,
                    label=f'Actual Model (AUC = {pr_auc_actual:.3f})')
    axes[0, 1].plot(recall_ideal, precision_ideal, color='red', lw=2,
                    label=f'Ideal Model (AUC = {pr_auc_ideal:.3f})')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Precision-Recall Curves')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Prediction Probability Distribution
    axes[0, 2].hist(y_pred_proba[y == 0], bins=50, alpha=0.7, label='Non-Fraudulent', 
                    color='green', density=True)
    axes[0, 2].hist(y_pred_proba[y == 1], bins=50, alpha=0.7, label='Fraudulent', 
                    color='red', density=True)
    axes[0, 2].set_xlabel('Prediction Probability')
    axes[0, 2].set_ylabel('Density')
    axes[0, 2].set_title('Prediction Probability Distribution (Actual Model)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Metrics Comparison Bar Chart
    metrics = ['Precision', 'Recall', 'F1-Score']
    actual_scores = [actual_precision, actual_recall, actual_f1]
    ideal_scores = [ideal_precision, ideal_recall, ideal_f1]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[1, 0].bar(x - width/2, actual_scores, width, label='Actual Model', 
                   color='skyblue', alpha=0.8)
    axes[1, 0].bar(x + width/2, ideal_scores, width, label='Ideal Model', 
                   color='lightcoral', alpha=0.8)
    
    axes[1, 0].set_xlabel('Metrics')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Performance Metrics Comparison')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(metrics)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (actual, ideal) in enumerate(zip(actual_scores, ideal_scores)):
        axes[1, 0].text(i - width/2, actual + 0.01, f'{actual:.3f}', 
                       ha='center', va='bottom', fontsize=9)
        axes[1, 0].text(i + width/2, ideal + 0.01, f'{ideal:.3f}', 
                       ha='center', va='bottom', fontsize=9)
    
    # 5. Confusion Matrix Comparison
    cm_actual = confusion_matrix(y, y_pred)
    cm_ideal = confusion_matrix(y, ideal_pred)
    
    # Actual Model Confusion Matrix
    sns.heatmap(cm_actual, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
    axes[1, 1].set_title('Confusion Matrix (Actual Model)')
    axes[1, 1].set_ylabel('True Label')
    axes[1, 1].set_xlabel('Predicted Label')
    
    # 6. Performance Gap Analysis
    performance_gaps = {
        'Precision': ideal_precision - actual_precision,
        'Recall': ideal_recall - actual_recall,
        'F1-Score': ideal_f1 - actual_f1,
        'ROC AUC': roc_auc_ideal - roc_auc_actual,
        'PR AUC': pr_auc_ideal - pr_auc_actual
    }
    
    metrics_names = list(performance_gaps.keys())
    gap_values = list(performance_gaps.values())
    
    colors = ['red' if gap > 0 else 'green' for gap in gap_values]
    axes[1, 2].barh(metrics_names, gap_values, color=colors, alpha=0.7)
    axes[1, 2].set_xlabel('Performance Gap (Ideal - Actual)')
    axes[1, 2].set_title('Performance Gap Analysis')
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add value labels
    for i, (name, gap) in enumerate(zip(metrics_names, gap_values)):
        axes[1, 2].text(gap + (0.01 if gap >= 0 else -0.01), i, f'{gap:.3f}', 
                       ha='left' if gap >= 0 else 'right', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print(f"Actual Model Performance:")
    print(f"  - Precision: {actual_precision:.3f}")
    print(f"  - Recall: {actual_recall:.3f}")
    print(f"  - F1-Score: {actual_f1:.3f}")
    print(f"  - ROC AUC: {roc_auc_actual:.3f}")
    print(f"  - PR AUC: {pr_auc_actual:.3f}")
    
    print(f"\nIdeal Model Performance:")
    print(f"  - Precision: {ideal_precision:.3f}")
    print(f"  - Recall: {ideal_recall:.3f}")
    print(f"  - F1-Score: {ideal_f1:.3f}")
    print(f"  - ROC AUC: {roc_auc_ideal:.3f}")
    print(f"  - PR AUC: {pr_auc_ideal:.3f}")
    
    print(f"\nPerformance Gaps (Ideal - Actual):")
    for metric, gap in performance_gaps.items():
        print(f"  - {metric}: {gap:+.3f}")
    
    return performance_gaps

def create_threshold_analysis(X, y, model, save_path='threshold_analysis.png'):
    """Analyze model performance across different prediction thresholds"""
    
    y_pred_proba = model.predict_proba(X)[:, 1]
    
    thresholds = np.arange(0.1, 1.0, 0.05)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_threshold = (y_pred_proba >= threshold).astype(int)
        precision_scores.append(precision_score(y, y_pred_threshold, pos_label=1, zero_division=0))
        recall_scores.append(recall_score(y, y_pred_threshold, pos_label=1))
        f1_scores.append(f1_score(y, y_pred_threshold, pos_label=1))
    
    # Create threshold analysis plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Metrics vs Threshold
    axes[0].plot(thresholds, precision_scores, 'b-', label='Precision', linewidth=2)
    axes[0].plot(thresholds, recall_scores, 'r-', label='Recall', linewidth=2)
    axes[0].plot(thresholds, f1_scores, 'g-', label='F1-Score', linewidth=2)
    axes[0].set_xlabel('Prediction Threshold')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Model Performance vs Prediction Threshold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Find optimal threshold for F1-score
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    axes[0].axvline(x=optimal_threshold, color='black', linestyle='--', 
                    label=f'Optimal Threshold: {optimal_threshold:.2f}')
    axes[0].legend()
    
    # Plot 2: Precision-Recall Trade-off
    axes[1].plot(recall_scores, precision_scores, 'purple', linewidth=2)
    axes[1].scatter(recall_scores[optimal_idx], precision_scores[optimal_idx], 
                    color='red', s=100, zorder=5, label=f'Optimal Point (F1={f1_scores[optimal_idx]:.3f})')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Trade-off')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nOptimal threshold for F1-score: {optimal_threshold:.2f}")
    print(f"At optimal threshold:")
    print(f"  - Precision: {precision_scores[optimal_idx]:.3f}")
    print(f"  - Recall: {recall_scores[optimal_idx]:.3f}")
    print(f"  - F1-Score: {f1_scores[optimal_idx]:.3f}")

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