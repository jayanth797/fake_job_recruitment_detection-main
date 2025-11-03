#!/usr/bin/env python3
"""
Additional Test Examples for Enhanced Fake Job Detection Model
============================================================

This script tests various types of job postings to demonstrate
the model's ability to detect different fraud patterns.
"""

from example_usage import EnhancedFraudDetectionPipeline
import json

def test_various_examples():
    """Test the model with various types of job postings."""
    
    # Load the pipeline
    print("Loading Enhanced Fake Job Detection Model...")
    pipeline = EnhancedFraudDetectionPipeline(
        model_path='models/best_model.joblib',
        threshold_path='models/balanced_threshold.json',
        feature_info_path='models/feature_info.joblib'
    )
    
    print(f"Model loaded with threshold: {pipeline.threshold:.3f}\n")
    
    # Test cases
    test_cases = [
        {
            'name': 'MLM Scam',
            'data': {
                'title': 'Join Our Network Marketing Team - Unlimited Income Potential',
                'company_profile': 'Fast-growing network marketing company',
                'description': 'Build your own business with our proven system. Recruit others and earn commissions. Multi-level marketing opportunity with unlimited earning potential.',
                'requirements': 'No experience needed. Just need to be motivated and want to make money.',
                'benefits': 'Commission-based income, bonuses for recruiting, training program included',
                'employment_type': 'Contract',
                'telecommuting': 1,
                'location': 'Remote'
            }
        },
        {
            'name': 'Bank Details Scam',
            'data': {
                'title': 'Data Entry Specialist - Work from Home',
                'company_profile': 'International data processing company',
                'description': 'We need reliable data entry specialists. Send your bank account details for direct deposit. Wire transfer available. Start earning immediately.',
                'requirements': 'Basic computer skills, attention to detail',
                'benefits': 'Competitive pay, flexible hours, direct deposit',
                'employment_type': 'Part-time',
                'telecommuting': 1,
                'location': 'Remote'
            }
        },
        {
            'name': 'Training Fee Scam',
            'data': {
                'title': 'Certified Professional Training - Limited Time Offer',
                'company_profile': 'Professional certification institute',
                'description': 'Get certified in just 2 weeks! Limited time offer. Registration fee of $299 required. Training materials included. Guaranteed job placement.',
                'requirements': 'High school diploma, basic computer skills',
                'benefits': 'Professional certification, job placement assistance, flexible schedule',
                'employment_type': 'Contract',
                'telecommuting': 0,
                'location': 'US, NY, New York'
            }
        },
        {
            'name': 'Urgency Scam',
            'data': {
                'title': 'URGENT: Customer Service Representatives Needed - HURRY!',
                'company_profile': 'Growing customer service company',
                'description': 'Limited positions available! Apply now before they are gone. Quick hiring process. Immediate start available. Don\'t miss this opportunity!',
                'requirements': 'Good communication skills, customer service experience preferred',
                'benefits': 'Competitive salary, benefits, advancement opportunities',
                'employment_type': 'Full-time',
                'telecommuting': 0,
                'location': 'US, CA, Los Angeles'
            }
        },
        {
            'name': 'Legitimate Remote Job',
            'data': {
                'title': 'Senior Data Scientist - Remote Position',
                'company_profile': 'Fortune 500 technology company with 10,000+ employees',
                'description': 'We are seeking an experienced Data Scientist to join our analytics team. You will develop machine learning models and provide data-driven insights.',
                'requirements': 'PhD in Statistics, Computer Science, or related field. 5+ years experience in ML/AI. Proficiency in Python, R, SQL.',
                'benefits': 'Competitive salary, comprehensive benefits, stock options, professional development',
                'employment_type': 'Full-time',
                'telecommuting': 1,
                'location': 'Remote'
            }
        },
        {
            'name': 'Legitimate Entry Level',
            'data': {
                'title': 'Junior Software Developer',
                'company_profile': 'Established software development company with 200+ employees',
                'description': 'We are looking for a junior developer to join our team. You will work on web applications and learn from senior developers.',
                'requirements': 'Bachelor\'s degree in Computer Science or related field. Knowledge of JavaScript, HTML, CSS. Willingness to learn.',
                'benefits': 'Competitive entry-level salary, health insurance, 401k, mentorship program',
                'employment_type': 'Full-time',
                'telecommuting': 0,
                'location': 'US, TX, Austin'
            }
        }
    ]
    
    # Test each case
    results = []
    for i, test_case in enumerate(test_cases):
        print(f"{'='*60}")
        print(f"TEST CASE {i+1}: {test_case['name']}")
        print(f"{'='*60}")
        
        try:
            result = pipeline.predict(test_case['data'])
            
            # Display results
            print(f"Title: {test_case['data']['title']}")
            print(f"Prediction: {result['prediction'].upper()}")
            print(f"Fraud Probability: {result['fraud_probability']:.3f}")
            print(f"Risk Level: {result['risk_level']}")
            print(f"Confidence: {result['confidence']:.3f}")
            
            if result['rule_flags']:
                print(f"Rule Flags: {', '.join(result['rule_flags'])}")
            else:
                print("Rule Flags: None")
            
            print()
            
            # Store results for summary
            results.append({
                'name': test_case['name'],
                'prediction': result['prediction'],
                'fraud_probability': result['fraud_probability'],
                'risk_level': result['risk_level'],
                'rule_flags': result['rule_flags']
            })
            
        except Exception as e:
            print(f"Error processing test case: {e}")
            print()
    
    # Summary
    print(f"{'='*60}")
    print("SUMMARY OF ALL TEST CASES")
    print(f"{'='*60}")
    
    for result in results:
        status = "🚨 FAKE" if result['prediction'] == 'fake' else "✅ REAL"
        flags = f" [{', '.join(result['rule_flags'])}]" if result['rule_flags'] else ""
        print(f"{result['name']:25} {status} (Prob: {result['fraud_probability']:.3f}, Risk: {result['risk_level']}){flags}")
    
    # Statistics
    fake_count = sum(1 for r in results if r['prediction'] == 'fake')
    real_count = sum(1 for r in results if r['prediction'] == 'real')
    
    print(f"\nTotal Test Cases: {len(results)}")
    print(f"Classified as FAKE: {fake_count}")
    print(f"Classified as REAL: {real_count}")
    
    # Show threshold information
    print(f"\nThreshold Information:")
    print(f"Current threshold: {pipeline.threshold:.3f}")
    print(f"Jobs with fraud probability > threshold: {sum(1 for r in results if r['fraud_probability'] > pipeline.threshold)}")
    print(f"Jobs with fraud probability ≤ threshold: {sum(1 for r in results if r['fraud_probability'] <= pipeline.threshold)}")

if __name__ == "__main__":
    test_various_examples()
