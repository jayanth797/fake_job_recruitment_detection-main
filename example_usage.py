#!/usr/bin/env python3
"""
Example Usage Script for Enhanced Fake Job Detection Model
========================================================

This script demonstrates how to use the trained Enhanced XGBoost model
for detecting fake job postings with metadata and rule-based features.
"""

import joblib
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import re

class EnhancedFraudDetectionPipeline:
    """Enhanced pipeline for fake job detection using XGBoost with metadata and rule-based features."""
    
    def __init__(self, model_path, threshold_path, feature_info_path):
        """Initialize the pipeline with trained components."""
        # Load the trained model (this is a complete pipeline)
        self.pipeline = joblib.load(model_path)
        
        # Load the balanced threshold
        with open(threshold_path, 'r') as f:
            threshold_data = json.load(f)
        self.threshold = threshold_data['balanced_threshold']
        
        # Load feature information
        self.feature_info = joblib.load(feature_info_path)
        
        print(f"Model loaded successfully!")
        print(f"Balanced threshold: {self.threshold:.3f}")
        print(f"Features: {len(self.feature_info['feature_columns'])}")
    
    def extract_rule_based_features(self, text):
        """Extract rule-based binary features from text."""
        text_lower = text.lower()
        
        features = {
            'contains_fee': int(re.search(r'fee|payment|cost|charge|registration fee', text_lower) is not None),
            'contains_bank': int(re.search(r'bank|account|routing|wire transfer|direct deposit', text_lower) is not None),
            'contains_hurry': int(re.search(r'hurry|urgent|limited time|quick|immediate', text_lower) is not None),
            'contains_money': int(re.search(r'\$[\d,]+|\d+%|commission|bonus|earn', text_lower) is not None),
            'contains_remote': int(re.search(r'remote|work from home|telecommute|virtual', text_lower) is not None),
            'contains_commission': int(re.search(r'commission|percentage|bonus|incentive', text_lower) is not None),
            'contains_training': int(re.search(r'training|certification|course|workshop', text_lower) is not None),
            'contains_mlm': int(re.search(r'multi.?level|network marketing|pyramid|recruitment', text_lower) is not None)
        }
        
        return features
    
    def prepare_metadata_features(self, job_data):
        """Prepare metadata features from job posting data."""
        # Default values for missing metadata
        metadata = {
            'telecommuting': 0,
            'has_company_logo': 0,
            'has_questions': 0
        }
        
        # Update with provided values
        for key in metadata:
            if key in job_data:
                metadata[key] = int(job_data[key])
        
        # Employment type one-hot encoding
        employment_type = job_data.get('employment_type', 'Unknown').lower()
        employment_features = {
            'employment_Contract': int(employment_type == 'contract'),
            'employment_Full-time': int(employment_type == 'full-time'),
            'employment_Other': int(employment_type not in ['contract', 'full-time', 'part-time', 'temporary']),
            'employment_Part-time': int(employment_type == 'part-time'),
            'employment_Temporary': int(employment_type == 'temporary'),
            'employment_Unknown': int(employment_type == 'unknown')
        }
        
        # Location features
        location = job_data.get('location', '').lower()
        location_features = {
            'location_us': int(re.search(r'us|united states|usa', location) is not None),
            'location_remote': int(re.search(r'remote|work from home', location) is not None),
            'location_ny': int(re.search(r'ny|new york', location) is not None),
            'location_ca': int(re.search(r'ca|california', location) is not None),
            'location_tx': int(re.search(r'tx|texas', location) is not None)
        }
        
        # Combine all metadata features
        all_metadata = {**metadata, **employment_features, **location_features}
        return all_metadata
    
    def predict(self, job_data):
        """Predict whether a job posting is fake or real."""
        # Extract text content
        text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        combined_text = ' '.join([
            str(job_data.get(col, '')) for col in text_columns
        ]).strip()
        
        if not combined_text:
            combined_text = "No text provided"
        
        # Extract rule-based features
        rule_features = self.extract_rule_based_features(combined_text)
        
        # Prepare metadata features
        metadata_features = self.prepare_metadata_features(job_data)
        
        # Create the input data in the format expected by the pipeline
        # The pipeline expects: combined_text + metadata features
        input_data = {
            'combined_text': combined_text,
            **rule_features,
            **metadata_features
        }
        
        # Convert to DataFrame with the expected column order
        feature_names = self.feature_info['feature_columns']
        input_df = pd.DataFrame([input_data])
        
        # Ensure all required columns exist
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Reorder columns to match training data
        input_df = input_df[feature_names]
        
        # Make prediction using the pipeline
        fraud_probability = self.pipeline.predict_proba(input_df)[0][1]
        
        # Apply threshold
        prediction = 'fake' if fraud_probability >= self.threshold else 'real'
        
        # Determine risk level
        if fraud_probability >= 0.9:
            risk_level = "HIGH"
        elif fraud_probability >= 0.7:
            risk_level = "MEDIUM"
        elif fraud_probability >= 0.5:
            risk_level = "LOW"
        else:
            risk_level = "VERY LOW"
        
        # Check for rule-based flags
        rule_flags = []
        for feature, value in rule_features.items():
            if value == 1:
                rule_flags.append(feature.replace('contains_', ''))
        
        return {
            'prediction': prediction,
            'fraud_probability': fraud_probability,
            'risk_level': risk_level,
            'rule_flags': rule_flags,
            'threshold_used': self.threshold,
            'confidence': abs(fraud_probability - 0.5) * 2  # Distance from 0.5
        }
    
    def batch_predict(self, job_list):
        """Predict multiple job postings at once."""
        results = []
        for i, job_data in enumerate(job_list):
            try:
                result = self.predict(job_data)
                result['job_id'] = i
                results.append(result)
            except Exception as e:
                results.append({
                    'job_id': i,
                    'error': str(e),
                    'prediction': 'error'
                })
        return results

def main():
    """Main function to demonstrate the enhanced model usage."""
    print("Enhanced Fake Job Detection - Example Usage")
    print("=" * 50)
    
    try:
        # Load the pipeline
        pipeline = EnhancedFraudDetectionPipeline(
            model_path='models/best_model.joblib',
            threshold_path='models/balanced_threshold.json',
            feature_info_path='models/feature_info.joblib'
        )
        
        # Example 1: Suspicious job posting
        print("\n" + "="*50)
        print("EXAMPLE 1: Suspicious Job Posting")
        print("="*50)
        
        suspicious_job = {
            'title': 'URGENT: Work from Home - Earn $5000/month',
            'company_profile': 'New startup company',
            'description': 'Join our team and earn big money working from home. Limited time offer! Registration fee required. Send your bank details for direct deposit.',
            'requirements': 'No experience needed. Just need computer and internet.',
            'benefits': 'High commission, bonuses, training provided',
            'employment_type': 'Contract',
            'telecommuting': 1,
            'location': 'Remote'
        }
        
        result1 = pipeline.predict(suspicious_job)
        print(f"Prediction: {result1['prediction'].upper()}")
        print(f"Fraud Probability: {result1['fraud_probability']:.3f}")
        print(f"Risk Level: {result1['risk_level']}")
        print(f"Rule Flags: {', '.join(result1['rule_flags']) if result1['rule_flags'] else 'None'}")
        print(f"Confidence: {result1['confidence']:.3f}")
        
        # Example 2: Legitimate job posting
        print("\n" + "="*50)
        print("EXAMPLE 2: Legitimate Job Posting")
        print("="*50)
        
        legitimate_job = {
            'title': 'Senior Software Engineer',
            'company_profile': 'Established technology company with 500+ employees',
            'description': 'We are looking for an experienced software engineer to join our team. You will work on developing scalable web applications using modern technologies.',
            'requirements': '5+ years experience in Python, JavaScript, and cloud platforms. Bachelor\'s degree in Computer Science or related field.',
            'benefits': 'Competitive salary, health insurance, 401k, flexible work arrangements',
            'employment_type': 'Full-time',
            'telecommuting': 1,
            'location': 'US, CA, San Francisco'
        }
        
        result2 = pipeline.predict(legitimate_job)
        print(f"Prediction: {result2['prediction'].upper()}")
        print(f"Fraud Probability: {result2['fraud_probability']:.3f}")
        print(f"Risk Level: {result2['risk_level']}")
        print(f"Rule Flags: {', '.join(result2['rule_flags']) if result2['rule_flags'] else 'None'}")
        print(f"Confidence: {result2['confidence']:.3f}")
        
        # Example 3: Borderline case
        print("\n" + "="*50)
        print("EXAMPLE 3: Borderline Case")
        print("="*50)
        
        borderline_job = {
            'title': 'Marketing Specialist - Commission Based',
            'company_profile': 'Growing marketing agency',
            'description': 'Join our marketing team and earn commission on sales. Training provided. Work from home option available.',
            'requirements': 'Basic marketing knowledge, good communication skills',
            'benefits': 'Commission-based pay, flexible hours, training',
            'employment_type': 'Part-time',
            'telecommuting': 1,
            'location': 'Remote'
        }
        
        result3 = pipeline.predict(borderline_job)
        print(f"Prediction: {result3['prediction'].upper()}")
        print(f"Fraud Probability: {result3['fraud_probability']:.3f}")
        print(f"Risk Level: {result3['risk_level']}")
        print(f"Rule Flags: {', '.join(result3['rule_flags']) if result3['rule_flags'] else 'None'}")
        print(f"Confidence: {result3['confidence']:.3f}")
        
        # Batch prediction example
        print("\n" + "="*50)
        print("BATCH PREDICTION EXAMPLE")
        print("="*50)
        
        batch_jobs = [suspicious_job, legitimate_job, borderline_job]
        batch_results = pipeline.batch_predict(batch_jobs)
        
        for result in batch_results:
            print(f"Job {result['job_id']}: {result['prediction'].upper()} "
                  f"(Prob: {result['fraud_probability']:.3f}, "
                  f"Risk: {result['risk_level']})")
        
        print("\n" + "="*50)
        print("MODEL SUMMARY")
        print("="*50)
        print(f"Balanced Threshold: {pipeline.threshold:.3f}")
        print(f"Total Features: {len(pipeline.feature_info['feature_columns'])}")
        print("Feature Types:")
        print(f"  - TF-IDF Text Features: Integrated in pipeline")
        print(f"  - Rule-based Features: 8")
        print(f"  - Metadata Features: {len(pipeline.feature_info['feature_columns']) - 8}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
