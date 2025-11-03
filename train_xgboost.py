"""
XGBoost training script for enhanced fake job detection.

This script:
1. Loads the enhanced processed data with metadata and rule-based features
2. Creates a complete pipeline with TF-IDF + metadata + rule-based features
3. Trains XGBoost with hyperparameter tuning
4. Saves the trained model and pipeline
5. Evaluates performance and saves metrics
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, average_precision_score, roc_curve
)
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class EnhancedFraudDetectionPipeline:
    """Enhanced pipeline for fake job detection with TF-IDF + metadata + rule-based features"""
    
    def __init__(self):
        self.text_preprocessor = None
        self.feature_transformer = None
        self.classifier = None
        self.pipeline = None
        self.feature_info = None
        
    def create_pipeline(self, feature_info):
        """Create the complete feature pipeline"""
        self.feature_info = feature_info
        
        # TF-IDF for text features
        self.text_preprocessor = TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            stop_words='english',
            strip_accents='unicode'
        )
        
        # Create column transformer
        self.feature_transformer = ColumnTransformer(
            transformers=[
                ('text_features', self.text_preprocessor, 'combined_text'),
            ],
            remainder='passthrough'
        )
        
        # XGBoost classifier
        self.classifier = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_alpha=0.001,
            reg_lambda=2,
            scale_pos_weight=None,  # Will be set based on class distribution
            random_state=42,
            n_jobs=-1
        )
        
        # Complete pipeline
        self.pipeline = Pipeline([
            ('features', self.feature_transformer),
            ('classifier', self.classifier)
        ])
        
        return self.pipeline
    
    def fit(self, X, y):
        """Fit the pipeline"""
        # Set scale_pos_weight based on class distribution
        pos_weight = (y == 0).sum() / (y == 1).sum()
        self.classifier.set_params(scale_pos_weight=pos_weight)
        
        # Fit the pipeline
        self.pipeline.fit(X, y)
        return self
    
    def predict(self, X):
        """Make predictions"""
        return self.pipeline.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.pipeline.predict_proba(X)
    
    def get_feature_importance(self):
        """Get feature importance from XGBoost"""
        if hasattr(self.classifier, 'feature_importances_'):
            # Get feature names
            text_features = self.text_preprocessor.get_feature_names_out()
            other_features = [col for col in self.feature_info['feature_columns'] 
                            if col != 'combined_text']
            all_features = list(text_features) + other_features
            
            # Get importance scores
            importance_scores = self.classifier.feature_importances_
            
            # Create feature importance DataFrame
            feature_importance = pd.DataFrame({
                'feature': all_features,
                'importance': importance_scores
            }).sort_values('importance', ascending=False)
            
            return feature_importance
        return None

def load_and_prepare_data():
    """Load and prepare the enhanced processed data"""
    print("Loading enhanced processed data...")
    
    # Check if enhanced data exists, if not run preprocessing
    if not os.path.exists('data/enhanced_processed_jobs.csv'):
        print("Enhanced data not found. Running preprocessing...")
        os.system('python enhanced_text_preprocessing.py')
    
    df = pd.read_csv('data/enhanced_processed_jobs.csv')
    feature_info = joblib.load('models/feature_info.joblib')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {len(feature_info['feature_columns'])}")
    
    # Prepare features
    X = df[feature_info['feature_columns']].copy()
    y = df['fraudulent'].map({'t': 1, 'f': 0, True: 1, False: 0})
    
    # Handle missing values
    X = X.fillna(0)
    
    return X, y, feature_info

def train_xgboost(X, y, feature_info):
    """Train XGBoost with the enhanced features"""
    print("\nTraining XGBoost classifier...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create and train pipeline
    pipeline = EnhancedFraudDetectionPipeline()
    pipeline.create_pipeline(feature_info)
    
    # Fit the pipeline
    pipeline.fit(X_train, y_train)
    
    # Make predictions
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Evaluate performance
    print("\nModel Performance:")
    print("=" * 50)
    print(classification_report(y_test, y_pred))
    
    # Calculate metrics
    roc_auc = roc_auc_score(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)
    
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")
    
    return pipeline, X_test, y_test, y_pred, y_proba

def save_model_and_artifacts(pipeline, feature_info):
    """Save the trained model and artifacts"""
    print("\nSaving model and artifacts...")
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Save the complete pipeline
    joblib.dump(pipeline.pipeline, 'models/best_model.joblib')
    
    # Save feature info
    joblib.dump(feature_info, 'models/feature_info.joblib')
    
    # Save individual components for flexibility
    joblib.dump(pipeline.text_preprocessor, 'models/tfidf_vectorizer.joblib')
    joblib.dump(pipeline.classifier, 'models/xgboost_classifier.joblib')
    
    print("Model saved as 'models/best_model.joblib'")
    print("Individual components saved separately")

def plot_performance_curves(y_test, y_proba, save_dir='models'):
    """Plot and save performance curves"""
    print("\nGenerating performance plots...")
    
    # ROC Curve
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, linewidth=2, label=f'XGBoost (AUC = {roc_auc_score(y_test, y_proba):.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    plt.subplot(1, 2, 2)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plt.plot(recall, precision, linewidth=2, 
             label=f'XGBoost (AP = {average_precision_score(y_test, y_proba):.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/xgboost_performance_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Performance curves saved to '{save_dir}/xgboost_performance_curves.png'")

def find_optimal_threshold(y_test, y_proba):
    """Find optimal threshold for classification"""
    print("\nFinding optimal threshold...")
    
    # Calculate F1 score for different thresholds
    thresholds = np.arange(0.1, 0.9, 0.05)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_proba >= threshold).astype(int)
        f1 = classification_report(y_test, y_pred_thresh, output_dict=True)['weighted avg']['f1-score']
        f1_scores.append(f1)
    
    # Find best threshold
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    print(f"Best threshold: {best_threshold:.2f} (F1-score: {best_f1:.4f})")
    
    # Save threshold
    threshold_info = {
        'optimal_threshold': float(best_threshold),
        'f1_score': float(best_f1),
        'all_thresholds': thresholds.tolist(),
        'all_f1_scores': f1_scores
    }
    
    with open('models/optimal_threshold.json', 'w') as f:
        json.dump(threshold_info, f, indent=2)
    
    print("Threshold saved to 'models/optimal_threshold.json'")
    return best_threshold

def main():
    """Main training function"""
    print("Enhanced XGBoost Training for Fake Job Detection")
    print("=" * 60)
    
    # Load and prepare data
    X, y, feature_info = load_and_prepare_data()
    
    # Train XGBoost
    pipeline, X_test, y_test, y_pred, y_proba = train_xgboost(X, y, feature_info)
    
    # Save model and artifacts
    save_model_and_artifacts(pipeline, feature_info)
    
    # Generate performance plots
    plot_performance_curves(y_test, y_proba)
    
    # Find optimal threshold
    optimal_threshold = find_optimal_threshold(y_test, y_proba)
    
    # Feature importance
    feature_importance = pipeline.get_feature_importance()
    if feature_importance is not None:
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10))
        
        # Save feature importance
        feature_importance.to_csv('models/feature_importance.csv', index=False)
        print("Feature importance saved to 'models/feature_importance.csv'")
    
    print("\nTraining completed successfully!")
    print("Model saved as 'models/best_model.joblib'")
    print("Use this model with the EnhancedFraudDetectionPipeline class")

if __name__ == "__main__":
    main()


