#!/usr/bin/env python3
"""
Test script to simulate Microsoft Research job posting verification
"""

from company_whitelist import is_whitelisted
from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company

def test_microsoft_research_verification():
    """Test verification of Microsoft Research job posting"""
    print("🔍 Microsoft Research Job Posting Verification Test")
    print("=" * 60)
    
    # Simulate job data similar to what would be submitted
    job_data = {
        'title': 'Senior Applied Scientist – Search, Assistant, and Intelligence',
        'company': 'Microsoft Research',
        'company_profile': 'Microsoft Research is the research division of Microsoft.',
        'description': 'Join our team working on cutting-edge AI and machine learning research.',
        'requirements': 'PhD in Computer Science or related field',
        'benefits': 'Competitive salary and research opportunities',
        'job_link': 'https://www.microsoft.com/en-us/research/careers/open-positions/'
    }
    
    print("📋 Job Data:")
    print(f"  Title: {job_data['title']}")
    print(f"  Company: {job_data['company']}")
    print(f"  Link: {job_data['job_link']}")
    
    print("\n1️⃣ Company Name Extraction:")
    extracted_company = extract_company_name(job_data)
    print(f"  Extracted Company: {extracted_company}")
    
    print("\n2️⃣ Whitelist Check:")
    is_in_whitelist = is_whitelisted(extracted_company)
    print(f"  In Whitelist: {'✅ YES' if is_in_whitelist else '❌ NO'}")
    
    print("\n3️⃣ Company Verification:")
    company_verification = verify_company_existence(extracted_company)
    print(f"  Status: {company_verification['verification_status']}")
    print(f"  Confidence: {company_verification['confidence_score']:.2f}")
    print(f"  Method: {company_verification.get('real_world_verification', 'N/A')}")
    
    print("\n4️⃣ Job Title Verification:")
    job_title_verification = verify_job_title_for_company(extracted_company, job_data['title'])
    print(f"  Status: {job_title_verification['verification_status']}")
    print(f"  Confidence: {job_title_verification['confidence_score']:.2f}")
    
    print("\n5️⃣ Analysis:")
    if company_verification['verification_status'] == 'VERIFIED':
        print("  ✅ Company is verified")
    else:
        print("  ❌ Company verification failed")
        
    if job_title_verification['verification_status'] == 'VERIFIED':
        print("  ✅ Job title is verified")
    else:
        print("  ⚠️  Job title verification issues")
        
    # Check if it should be flagged as fraud
    rule_flags = []
    if company_verification['verification_status'] == 'NOT_FOUND':
        rule_flags.append('company_not_verified')
    elif company_verification['verification_status'] == 'PARTIAL':
        rule_flags.append('company_partially_verified')
        
    if job_title_verification['verification_status'] == 'NOT_FOUND':
        rule_flags.append('job_title_not_verified')
    elif job_title_verification['verification_status'] == 'PARTIAL':
        rule_flags.append('job_title_partially_verified')
        
    print(f"\n🚩 Rule Flags: {rule_flags}")
    print(f"   Flag Count: {len(rule_flags)}")
    
    # Determine if it would be flagged as fraud
    # (In the real system, this requires 2+ flags)
    would_be_flagged = len(rule_flags) >= 2
    print(f"\n🚨 Would be flagged as fraud: {'YES' if would_be_flagged else 'NO'}")

if __name__ == "__main__":
    test_microsoft_research_verification()