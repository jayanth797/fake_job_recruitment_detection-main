#!/usr/bin/env python3
"""
Enhanced Training Pipeline for Production-Grade Fake Job Detection
=================================================================

This script trains an enhanced fake job detection model using:
- TF-IDF features from text
- Enhanced production-grade features (domain, contact, metadata)
- XGBoost classifier with hyperparameter tuning
- Comprehensive evaluation and model persistence
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.metrics import precision_recall_curve, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

from enhanced_features import EnhancedFeatureEngineer

class EnhancedFraudDetectionTrainer:
    """Enhanced trainer for production-grade fake job detection."""
    
    def __init__(self, data_path: str = "data/enhanced_processed_jobs.csv"):
        """Initialize the enhanced trainer."""
        self.data_path = data_path
        self.feature_engineer = EnhancedFeatureEngineer()
        self.data = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        # Feature groups
        self.text_features = None
        self.enhanced_features = None
        self.feature_names = None
        
        print("Enhanced Fraud Detection Trainer initialized")
    
    def load_and_prepare_data(self):
        """Load and prepare the dataset with enhanced features."""
        print("Loading and preparing data...")
        
        # Load the base dataset
        if os.path.exists(self.data_path):
            self.data = pd.read_csv(self.data_path)
            print(f"Loaded {len(self.data)} job postings")
        else:
            print(f"Error: {self.data_path} not found")
            return False
        
        # Add URL column if not present (for demonstration)
        if 'url' not in self.data.columns:
            self.data['url'] = self.data.apply(
                lambda row: f"https://company-{row.name}.com/job/{row.name}", 
                axis=1
            )
        
        # Add salary_range if not present
        if 'salary_range' not in self.data.columns:
            self.data['salary_range'] = 'Competitive'
        
        # Engineer enhanced features
        print("Engineering enhanced features...")
        enhanced_features_list = []
        
        for idx, row in self.data.iterrows():
            job_data = row.to_dict()
            enhanced_features = self.feature_engineer.engineer_features(job_data)
            enhanced_features_list.append(enhanced_features)
        
        # Convert to DataFrame
        enhanced_features_df = pd.DataFrame(enhanced_features_list)
        
        # Handle employment type encoding
        employment_columns = [col for col in enhanced_features_df.columns if col.startswith('employment_')]
        for col in employment_columns:
            if col not in enhanced_features_df.columns:
                enhanced_features_df[col] = 0
        
        # Combine with original data
        self.data = pd.concat([self.data, enhanced_features_df], axis=1)
        
        print(f"Enhanced dataset shape: {self.data.shape}")
        print(f"Total features: {len(self.data.columns)}")
        
        return True
    
    def prepare_features(self):
        """Prepare features for training."""
        print("Preparing features for training...")
        
        # Convert target variable to numeric (f -> 0, t -> 1)
        if 'fraudulent' in self.data.columns:
            self.data['fraudulent'] = self.data['fraudulent'].map({'f': 0, 't': 1})
            print(f"Converted target variable: {self.data['fraudulent'].unique()}")
        
        # Text features (TF-IDF)
        text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        self.text_features = self.data[text_columns].fillna('').apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )
        
        # Enhanced features (excluding text and target)
        exclude_cols = text_columns + ['fraudulent', 'in_balanced_dataset', 'url', 'salary_range']
        enhanced_cols = [col for col in self.data.columns if col not in exclude_cols]
        
        # Ensure all enhanced features are numeric
        for col in enhanced_cols:
            if self.data[col].dtype == 'object':
                try:
                    self.data[col] = pd.to_numeric(self.data[col], errors='coerce').fillna(0)
                except:
                    self.data[col] = 0
        
        self.enhanced_features = self.data[enhanced_cols].fillna(0)
        self.feature_names = enhanced_cols
        
        print(f"Text features shape: {self.text_features.shape}")
        print(f"Enhanced features shape: {self.enhanced_features.shape}")
        print(f"Enhanced feature names: {len(self.feature_names)} features")
        
        return True
    
    def split_data(self, test_size: float = 0.15, val_size: float = 0.15):
        """Split data into train/validation/test sets."""
        print("Splitting data into train/validation/test sets...")
        
        # First split: train+val vs test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            self.data, self.data['fraudulent'], 
            test_size=test_size, random_state=42, stratify=self.data['fraudulent']
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, 
            test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Validation set: {len(self.X_val)} samples")
        print(f"Test set: {len(self.X_test)} samples")
        
        # Prepare text and enhanced features for each split
        self.text_train = self.X_train[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('').apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )
        self.text_val = self.X_val[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('').apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )
        self.text_test = self.X_test[['title', 'company_profile', 'description', 'requirements', 'benefits']].fillna('').apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )
        
        self.enhanced_train = self.X_train[self.feature_names].fillna(0)
        self.enhanced_val = self.X_val[self.feature_names].fillna(0)
        self.enhanced_test = self.X_test[self.feature_names].fillna(0)
        
        return True
    
    def create_pipeline(self):
        """Create the enhanced ML pipeline."""
        print("Creating enhanced ML pipeline...")
        
        # TF-IDF vectorizer for text features
        tfidf_vectorizer = TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            stop_words='english'
        )
        
        # Standard scaler for enhanced features
        enhanced_scaler = StandardScaler()
        
        # Create column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('text', tfidf_vectorizer, 'text'),
                ('enhanced', enhanced_scaler, self.feature_names)
            ],
            remainder='drop'
        )
        
        # XGBoost classifier
        xgb_classifier = XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Create pipeline
        self.pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', xgb_classifier)
        ])
        
        print("Pipeline created successfully")
        return True
    
    def train_model(self, use_grid_search: bool = False):
        """Train the enhanced model."""
        print("Training enhanced model...")
        
        # Prepare training data
        X_train_combined = pd.concat([
            self.text_train.rename('text'),
            self.enhanced_train
        ], axis=1)
        
        # Handle class imbalance
        class_counts = self.y_train.value_counts()
        scale_pos_weight = class_counts[0] / class_counts[1]
        
        if use_grid_search:
            print("Using GridSearchCV for hyperparameter tuning...")
            
            # Define parameter grid
            param_grid = {
                'classifier__n_estimators': [200, 400],
                'classifier__max_depth': [4, 6, 8],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__subsample': [0.8, 0.9],
                'classifier__colsample_bytree': [0.8, 0.9],
                'classifier__scale_pos_weight': [scale_pos_weight]
            }
            
            # Grid search
            grid_search = GridSearchCV(
                self.pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1
            )
            
            grid_search.fit(X_train_combined, self.y_train)
            
            # Update pipeline with best parameters
            self.pipeline = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            print("Training with default parameters...")
            
            # Set scale_pos_weight for class imbalance
            self.pipeline.named_steps['classifier'].set_params(scale_pos_weight=scale_pos_weight)
            
            # Train the pipeline
            self.pipeline.fit(X_train_combined, self.y_train)
        
        print("Model training completed")
        return True
    
    def evaluate_model(self):
        """Evaluate the trained model."""
        print("Evaluating model performance...")
        
        # Prepare validation data
        X_val_combined = pd.concat([
            self.text_val.rename('text'),
            self.enhanced_val
        ], axis=1)
        
        # Make predictions
        y_val_pred = self.pipeline.predict(X_val_combined)
        y_val_proba = self.pipeline.predict_proba(X_val_combined)[:, 1]
        
        # Calculate metrics
        print("\nValidation Set Performance:")
        print("=" * 50)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_val, y_val_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_val, y_val_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # ROC-AUC and PR-AUC
        roc_auc = roc_auc_score(self.y_val, y_val_proba)
        pr_auc = average_precision_score(self.y_val, y_val_proba)
        
        print(f"\nROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC: {pr_auc:.4f}")
        
        # Plot performance curves
        self._plot_performance_curves(self.y_val, y_val_proba)
        
        return True
    
    def _plot_performance_curves(self, y_true, y_proba):
        """Plot ROC and PR curves."""
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax1.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {roc_auc_score(y_true, y_proba):.3f})')
        ax1.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curve')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # PR Curve
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ax2.plot(recall, precision, linewidth=2, label=f'PR Curve (AP = {average_precision_score(y_true, y_proba):.3f})')
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curve')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('models/enhanced_performance_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Performance curves saved to 'models/enhanced_performance_curves.png'")
    
    def save_model(self):
        """Save the trained model and artifacts."""
        print("Saving model and artifacts...")
        
        # Ensure models directory exists
        os.makedirs('models', exist_ok=True)
        
        # Save the complete pipeline
        joblib.dump(self.pipeline, 'models/enhanced_pipeline.joblib')
        print("Enhanced pipeline saved to 'models/enhanced_pipeline.joblib'")
        
        # Save feature names
        feature_info = {
            'text_columns': ['title', 'company_profile', 'description', 'requirements', 'benefits'],
            'enhanced_feature_names': self.feature_names,
            'total_features': len(self.feature_names),
            'feature_categories': self.feature_engineer.get_feature_summary()
        }
        
        joblib.dump(feature_info, 'models/enhanced_feature_info.joblib')
        print("Feature info saved to 'models/enhanced_feature_info.joblib'")
        
        # Save sample data for testing
        sample_data = {
            'X_train_sample': self.X_train.head(100),
            'X_val_sample': self.X_val.head(50),
            'feature_names': self.feature_names
        }
        
        joblib.dump(sample_data, 'models/enhanced_sample_data.joblib')
        print("Sample data saved to 'models/enhanced_sample_data.joblib'")
        
        return True
    
    def get_feature_importance(self):
        """Get feature importance from the trained model."""
        try:
            # Get feature names from the pipeline
            preprocessor = self.pipeline.named_steps['preprocessor']
            
            # Get TF-IDF feature names
            tfidf_features = preprocessor.named_transformers_['text'].get_feature_names_out()
            
            # Get enhanced feature names
            enhanced_features = preprocessor.named_transformers_['enhanced'].get_feature_names_out()
            
            # Combine all feature names
            all_feature_names = list(tfidf_features) + list(enhanced_features)
            
            # Get feature importance from XGBoost
            classifier = self.pipeline.named_steps['classifier']
            importance_scores = classifier.feature_importances_
            
            # Create feature importance DataFrame
            feature_importance_df = pd.DataFrame({
                'feature': all_feature_names,
                'importance': importance_scores
            }).sort_values('importance', ascending=False)
            
            return feature_importance_df
            
        except Exception as e:
            print(f"Error getting feature importance: {e}")
            return None

def main():
    """Main training function."""
    print("Enhanced Fake Job Detection Training Pipeline")
    print("=" * 60)
    
    # Initialize trainer
    trainer = EnhancedFraudDetectionTrainer()
    
    # Load and prepare data
    if not trainer.load_and_prepare_data():
        print("Failed to load data. Exiting.")
        return
    
    # Prepare features
    if not trainer.prepare_features():
        print("Failed to prepare features. Exiting.")
        return
    
    # Split data
    if not trainer.split_data():
        print("Failed to split data. Exiting.")
        return
    
    # Create pipeline
    if not trainer.create_pipeline():
        print("Failed to create pipeline. Exiting.")
        return
    
    # Train model
    if not trainer.train_model(use_grid_search=False):  # Set to True for hyperparameter tuning
        print("Failed to train model. Exiting.")
        return
    
    # Evaluate model
    if not trainer.evaluate_model():
        print("Failed to evaluate model. Exiting.")
        return
    
    # Save model
    if not trainer.save_model():
        print("Failed to save model. Exiting.")
        return
    
    # Get feature importance
    feature_importance = trainer.get_feature_importance()
    if feature_importance is not None:
        print("\nTop 20 Most Important Features:")
        print("=" * 50)
        print(feature_importance.head(20).to_string(index=False))
        
        # Save feature importance
        feature_importance.to_csv('models/enhanced_feature_importance.csv', index=False)
        print("\nFeature importance saved to 'models/enhanced_feature_importance.csv'")
    
    print("\n" + "=" * 60)
    print("ENHANCED TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Files created:")
    print("  ✅ models/enhanced_pipeline.joblib - Complete trained pipeline")
    print("  ✅ models/enhanced_feature_info.joblib - Feature information")
    print("  ✅ models/enhanced_sample_data.joblib - Sample data for testing")
    print("  ✅ models/enhanced_performance_curves.png - Performance visualization")
    print("  ✅ models/enhanced_feature_importance.csv - Feature importance ranking")
    
    print("\nThe enhanced model is now ready for production use!")

if __name__ == "__main__":
    main()
