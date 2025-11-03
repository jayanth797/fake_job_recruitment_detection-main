#!/usr/bin/env python3
"""
Test script to demonstrate the rate limiting solution
"""

import time
from company_whitelist import is_whitelisted
from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company

def test_rate_limiting_solution():
    """Test the improved rate limiting solution"""
    print("🔄 Rate Limiting Solution Test")
    print("=" * 50)
    
    # Test cases that would previously fail due to rate limiting
    test_cases = [
        {
            'name': 'Microsoft Research - Senior Applied Scientist',
            'data': {
                'title': 'Senior Applied Scientist – Search, Assistant, and Intelligence',
                'company': 'Microsoft Research',
                'company_profile': 'Microsoft Research is the research division of Microsoft.',
                'description': 'Join our team working on cutting-edge AI and machine learning research.',
                'job_link': 'https://www.microsoft.com/en-us/research/careers/open-positions/'
            }
        },
        {
            'name': 'Google Research - Research Scientist',
            'data': {
                'title': 'Research Scientist - Machine Learning',
                'company': 'Google Research',
                'company_profile': 'Google Research division working on advanced AI technologies.',
                'description': 'Work on state-of-the-art machine learning research projects.',
                'job_link': 'https://research.google.com'
            }
        },
        {
            'name': 'Fake Company - Urgent Hiring',
            'data': {
                'title': 'Software Engineer - Urgent Hiring',
                'company': 'FakeTech Solutions',
                'company_profile': 'New tech startup looking for developers.',
                'description': 'Join our team and earn quick money! Limited time offer.',
                'job_link': 'https://fakewebsite.com'
            }
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print("-" * 40)
        
        # Extract company name
        extracted_company = extract_company_name(test_case['data'])
        print(f"  Extracted Company: {extracted_company}")
        
        # Check whitelist
        is_in_whitelist = is_whitelisted(extracted_company)
        print(f"  In Whitelist: {'✅ YES' if is_in_whitelist else '❌ NO'}")
        
        # Company verification (this would previously fail due to rate limiting)
        print("  Company Verification...")
        company_verification = verify_company_existence(extracted_company)
        print(f"    Status: {company_verification['verification_status']}")
        print(f"    Confidence: {company_verification['confidence_score']:.2f}")
        print(f"    Method: {company_verification.get('real_world_verification', 'N/A')}")
        
        # Job title verification (this would previously fail due to rate limiting)
        print("  Job Title Verification...")
        job_title_verification = verify_job_title_for_company(extracted_company, test_case['data']['title'])
        print(f"    Status: {job_title_verification['verification_status']}")
        print(f"    Confidence: {job_title_verification['confidence_score']:.2f}")
        
        # Determine if it should be flagged as fraud
        rule_flags = []
        if company_verification['verification_status'] == 'NOT_FOUND':
            rule_flags.append('company_not_verified')
        elif company_verification['verification_status'] == 'PARTIAL':
            rule_flags.append('company_partially_verified')
            
        if job_title_verification['verification_status'] == 'NOT_FOUND':
            rule_flags.append('job_title_not_verified')
        elif job_title_verification['verification_status'] == 'PARTIAL':
            rule_flags.append('job_title_partially_verified')
            
        print(f"  Rule Flags: {rule_flags}")
        would_be_flagged = len(rule_flags) >= 2
        print(f"  Would be flagged as fraud: {'🚨 YES' if would_be_flagged else '✅ NO'}")
        
        # Show the improvement
        if 'RATE_LIMIT_FALLBACK' in str(company_verification.get('real_world_verification', '')):
            print("  🛡️  Rate limiting handled gracefully - fallback mechanism activated")
        elif company_verification['verification_status'] == 'VERIFIED':
            print("  ✅ Properly verified through whitelist or cross-platform checks")

if __name__ == "__main__":
    test_rate_limiting_solution()