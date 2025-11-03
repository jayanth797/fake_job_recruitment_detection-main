"""
Enhanced inference pipeline for fake job detection.

This pipeline:
1. Loads the trained XGBoost model with enhanced features
2. Processes new job postings with TF-IDF + metadata + rule-based features
3. Implements uncertainty thresholds for low-confidence predictions
4. Provides detailed analysis and risk assessment
"""

import pandas as pd
import numpy as np
import joblib
import json
import re
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

class EnhancedFraudDetectionPipeline:
    """Enhanced pipeline for fake job detection inference"""
    
    def __init__(self, model_path: str = 'models/best_model.joblib'):
        """Initialize the pipeline with a trained model"""
        self.model_path = model_path
        self.pipeline = None
        self.feature_info = None
        self.threshold = 0.5
        self.uncertainty_threshold = 0.6
        
        self.load_model()
    
    def load_model(self):
        """Load the trained model and feature information"""
        try:
            # Load the complete pipeline
            self.pipeline = joblib.load(self.model_path)
            
            # Load feature information
            self.feature_info = joblib.load('models/feature_info.joblib')
            
            # Load optimal threshold if available
            try:
                with open('models/optimal_threshold.json', 'r') as f:
                    threshold_info = json.load(f)
                    self.threshold = threshold_info.get('optimal_threshold', 0.5)
            except FileNotFoundError:
                print("Warning: optimal_threshold.json not found, using default 0.5")
            
            print(f"Model loaded successfully from {self.model_path}")
            print(f"Optimal threshold: {self.threshold:.3f}")
            print(f"Uncertainty threshold: {self.uncertainty_threshold:.3f}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_text(self, text: str) -> str:
        """Preprocess text for TF-IDF"""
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
        
        return text
    
    def extract_rule_based_features(self, text: str) -> Dict[str, int]:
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
            features[feature_name] = int(any(pattern in text_lower for pattern in patterns))
        
        return features
    
    def prepare_metadata_features(self, job_data: Dict) -> Dict[str, int]:
        """Prepare metadata features from job posting data"""
        features = {}
        
        # Boolean features
        boolean_features = ['telecommuting', 'has_company_logo', 'has_questions']
        for feature in boolean_features:
            if feature in job_data:
                value = job_data[feature]
                if isinstance(value, str):
                    features[feature] = 1 if value.lower() in ['t', 'true', 'yes', '1'] else 0
                else:
                    features[feature] = int(bool(value))
            else:
                features[feature] = 0
        
        # Employment type (one-hot encoding)
        if 'employment_type' in job_data and job_data['employment_type']:
            emp_type = str(job_data['employment_type']).lower()
            # Create one-hot features for common employment types
            employment_types = ['full-time', 'part-time', 'contract', 'internship', 'temporary']
            for emp in employment_types:
                features[f'employment_{emp.replace("-", "_")}'] = 1 if emp in emp_type else 0
            features['employment_other'] = 1 if not any(emp in emp_type for emp in employment_types) else 0
        else:
            # Default values
            for emp in ['full-time', 'part-time', 'contract', 'internship', 'temporary', 'other']:
                features[f'employment_{emp.replace("-", "_")}'] = 0
        
        # Location features
        if 'location' in job_data and job_data['location']:
            location = str(job_data['location']).lower()
            features['location_us'] = int(any(term in location for term in ['us', 'united states', 'usa']))
            features['location_remote'] = int(any(term in location for term in ['remote', 'work from home']))
            features['location_ny'] = int(any(term in location for term in ['ny', 'new york']))
            features['location_ca'] = int(any(term in location for term in ['ca', 'california']))
            features['location_tx'] = int(any(term in location for term in ['tx', 'texas']))
        else:
            # Default location features
            for loc in ['us', 'remote', 'ny', 'ca', 'tx']:
                features[f'location_{loc}'] = 0
        
        return features
    
    def prepare_features(self, job_data: Dict) -> pd.DataFrame:
        """Prepare all features for prediction"""
        # Preprocess text columns
        text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        combined_text = []
        
        for col in text_columns:
            text = job_data.get(col, '')
            processed_text = self.preprocess_text(text)
            combined_text.append(processed_text)
        
        # Combine all text for TF-IDF
        combined_text = ' '.join(combined_text)
        
        # Extract rule-based features
        rule_features = self.extract_rule_based_features(combined_text)
        
        # Prepare metadata features
        metadata_features = self.prepare_metadata_features(job_data)
        
        # Combine all features
        all_features = {
            'combined_text': combined_text,
            **rule_features,
            **metadata_features
        }
        
        # Create DataFrame with all required features
        feature_df = pd.DataFrame([all_features])
        
        # Ensure all required features are present
        for feature in self.feature_info['feature_columns']:
            if feature not in feature_df.columns:
                feature_df[feature] = 0
        
        # Reorder columns to match training data
        feature_df = feature_df[self.feature_info['feature_columns']]
        
        return feature_df
    
    def predict_job(self, job_data: Dict) -> Dict:
        """Predict fraud probability for a job posting"""
        try:
            # Prepare features
            features = self.prepare_features(job_data)
            
            # Make prediction
            fraud_probability = self.pipeline.predict_proba(features)[0, 1]
            
            # Determine prediction and confidence
            is_fraudulent = fraud_probability >= self.threshold
            confidence = abs(fraud_probability - 0.5) * 2  # Convert to 0-1 scale
            
            # Check for uncertainty
            uncertain = fraud_probability < self.uncertainty_threshold
            
            # Risk level assessment
            if fraud_probability >= 0.8:
                risk_level = "High Risk"
            elif fraud_probability >= 0.6:
                risk_level = "Medium Risk"
            elif fraud_probability >= 0.4:
                risk_level = "Low Risk"
            else:
                risk_level = "Very Low Risk"
            
            # Rule-based flags
            rule_flags = []
            if fraud_probability < 0.8:  # Only check rules for lower probability cases
                text = ' '.join([str(job_data.get(col, '')) for col in ['title', 'description', 'requirements']])
                text_lower = text.lower()
                
                if any(term in text_lower for term in ['registration fee', 'application fee']):
                    rule_flags.append("Mentions registration/application fees")
                if any(term in text_lower for term in ['bank details', 'account number']):
                    rule_flags.append("Requests bank account information")
                if any(term in text_lower for term in ['hurry', 'urgent', 'limited time']):
                    rule_flags.append("Uses urgency language")
            
            # Prepare result
            result = {
                'fraud_probability': float(fraud_probability),
                'is_fraudulent': bool(is_fraudulent),
                'confidence': float(confidence),
                'uncertain': bool(uncertain),
                'risk_level': risk_level,
                'threshold_used': float(self.threshold),
                'rule_flags': rule_flags,
                'prediction_details': {
                    'text_features_processed': bool(features['combined_text'].iloc[0].strip()),
                    'rule_features_detected': sum(features.iloc[0][self.feature_info['rule_based_features']]),
                    'metadata_features_processed': len(self.feature_info['metadata_features'])
                }
            }
            
            return result
            
        except Exception as e:
            return {
                'error': str(e),
                'fraud_probability': None,
                'is_fraudulent': None,
                'confidence': None,
                'uncertain': True
            }
    
    def batch_predict(self, job_data_list: List[Dict]) -> List[Dict]:
        """Predict fraud probability for multiple job postings"""
        results = []
        for job_data in job_data_list:
            result = self.predict_job(job_data)
            results.append(result)
        return results
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the trained model"""
        try:
            # Load feature importance if available
            feature_importance_path = 'models/feature_importance.csv'
            if os.path.exists(feature_importance_path):
                return pd.read_csv(feature_importance_path)
            else:
                print("Feature importance file not found. Run training first.")
                return None
        except Exception as e:
            print(f"Error loading feature importance: {e}")
            return None

def example_usage():
    """Example usage of the enhanced pipeline"""
    print("Enhanced Fraud Detection Pipeline - Example Usage")
    print("=" * 60)
    
    # Initialize pipeline
    try:
        pipeline = EnhancedFraudDetectionPipeline()
    except Exception as e:
        print(f"Error initializing pipeline: {e}")
        print("Make sure you have trained the model first using train_xgboost.py")
        return
    
    # Example job posting
    example_job = {
        'title': 'Marketing Manager - Work from Home',
        'company_profile': 'We are a growing marketing company looking for talented individuals.',
        'description': 'Join our team and earn money from home! No experience needed, training provided. Hurry, limited positions available!',
        'requirements': 'Must have computer and internet connection. No experience required.',
        'benefits': 'Competitive salary with commission bonuses.',
        'telecommuting': 't',
        'has_company_logo': 'f',
        'has_questions': 'f',
        'employment_type': 'Full-time',
        'location': 'Remote'
    }
    
    print("\nExample Job Posting:")
    print(f"Title: {example_job['title']}")
    print(f"Description: {example_job['description'][:100]}...")
    
    # Make prediction
    print("\nAnalyzing job posting...")
    result = pipeline.predict_job(example_job)
    
    print("\nPrediction Results:")
    print(f"Fraud Probability: {result['fraud_probability']:.3f}")
    print(f"Is Fraudulent: {result['is_fraudulent']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"Uncertain: {result['uncertain']}")
    print(f"Risk Level: {result['risk_level']}")
    
    if result['rule_flags']:
        print(f"\nRule-based Flags:")
        for flag in result['rule_flags']:
            print(f"  - {flag}")
    
    print(f"\nPrediction Details:")
    for key, value in result['prediction_details'].items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    example_usage()


