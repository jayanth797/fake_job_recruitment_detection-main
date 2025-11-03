#!/usr/bin/env python3
"""
Quick Test Script for Enhanced Fake Job Detection
================================================

This script tests the enhanced fake job detection system.
"""

from enhanced_features import EnhancedFeatureEngineer
from metadata_checks import DomainChecker

def test_system():
    print("Testing Enhanced Fake Job Detection System")
    print("=" * 50)
    
    # Test feature engineering
    feature_engineer = EnhancedFeatureEngineer()
    
    # Sample job posting
    sample_job = {
        'title': 'Software Engineer - URGENT HIRING',
        'company_profile': 'Fast-growing startup looking for developers.',
        'description': 'Join our team and earn big money! Limited time offer.',
        'requirements': 'No experience needed. Training provided.',
        'benefits': 'High commission, bonuses, training fee required.',
        'url': 'https://suspicious-startup.xyz/job123',
        'employment_type': 'Contract',
        'telecommuting': 1,
        'has_company_logo': 0
    }
    
    # Generate features
    features = feature_engineer.engineer_features(sample_job)
    print(f"Generated {len(features)} enhanced features")
    
    # Test domain checking
    checker = DomainChecker()
    domain_result = checker.check_job_link(sample_job['url'])
    print(f"Domain check: {domain_result['status']} - {domain_result['reason']}")
    
    print("\nSystem test completed successfully!")
    print("\nNext steps:")
    print("  1. Run: python enhanced_inference.py")
    print("  2. Or use the Flask app: python app.py")
    print("  3. Test with your own job postings")

if __name__ == "__main__":
    test_system()
