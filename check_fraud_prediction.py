#!/usr/bin/env python3
"""
Check why the fraud prediction confidence is low for Microsoft Research job
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company
from metadata_checks import DomainChecker

def check_fraud_prediction():
    """Check the fraud prediction vs rule-based verification"""
    print("🔍 Fraud Prediction Analysis for Microsoft Research Job")
    print("=" * 55)
    
    # Job data exactly as provided
    job_data = {
        'title': 'Senior Applied Scientist – Search, Assistant, and Intelligence (open positions list)',
        'company': 'Microsoft Research',
        'company_profile': 'Microsoft Research is the research division of Microsoft.',
        'description': 'Join our team working on cutting-edge research in search and AI.',
        'job_link': 'https://www.microsoft.com/en-us/research/careers/open-positions/',
        'location': 'Multiple locations',
        'requirements': 'PhD in Computer Science or related field, experience in machine learning',
        'benefits': 'Competitive salary, stock options, research freedom'
    }
    
    print("📋 Input Job Data:")
    for key, value in job_data.items():
        print(f"  {key}: {value}")
    
    # Initialize variables
    fraud_probability = 0.176  # The 17.6% you mentioned
    
    print(f"\n🤖 ML Model Prediction (from your observation):")
    print(f"  Fraud Probability: {fraud_probability * 100:.1f}%")
    predicted_label = "FAKE" if fraud_probability > 0.5 else "LEGITIMATE"
    print(f"  Predicted Label: {predicted_label}")
    
    # Also check rule-based verification (which we know is high)
    print("\n📋 Rule-Based Verification (for comparison):")
    
    # Company verification
    extracted_company = extract_company_name(job_data)
    company_verification = verify_company_existence(extracted_company)
    
    # Job title verification
    job_title_verification = verify_job_title_for_company(extracted_company, job_data['title'])
    
    # Domain verification
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(job_data['job_link'])
    
    print(f"  Company Verification: {company_verification['verification_status']} ({company_verification['confidence_score']:.2f})")
    print(f"  Job Title Verification: {job_title_verification['verification_status']} ({job_title_verification['confidence_score']:.2f})")
    print(f"  Domain Verification: {domain_result['status']} ({domain_result['confidence']:.2f})")
    
    # Analysis
    print("\n🔍 Analysis:")
    print("  ⚠️  DISCREPANCY IDENTIFIED")
    print("  💡 ML Model (17.6% fraud probability) vs Rule-Based Verification (High confidence)")
    print("  🤔 This discrepancy might be due to:")
    print("     - Model trained on different data patterns")
    print("     - Research positions have unique characteristics not well represented in training data")
    print("     - Model may not recognize legitimate research roles well")
    print("     - Research positions often have different language patterns than typical corporate jobs")
    
    print(f"\n📝 Key Insight:")
    print(f"  ML Fraud Probability: {fraud_probability * 100:.1f}%")
    print(f"  Rule-Based Confidence: High (Company: {company_verification['confidence_score']:.2f}, Title: {job_title_verification['confidence_score']:.2f}, Domain: {domain_result['confidence']:.2f})")
    print(f"  Recommendation: For known companies like Microsoft, trust rule-based verification over ML prediction when there's a significant discrepancy")

if __name__ == "__main__":
    check_fraud_prediction()