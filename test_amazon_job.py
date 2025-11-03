#!/usr/bin/env python3
"""
Test script to verify the legitimacy of an Amazon job posting
"""

from company_whitelist import is_whitelisted
from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company
from metadata_checks import DomainChecker

def test_amazon_job_verification():
    """Test verification of Amazon job posting"""
    print("🔍 Amazon Job Posting Verification Test")
    print("=" * 50)
    
    # Job data for the Amazon posting
    job_data = {
        'title': '2025 Software Development Engineer — Embedded Development',
        'company': 'Amazon',
        'company_profile': 'Amazon.com, Inc. is an American multinational technology company.',
        'description': 'Join our team working on embedded systems development.',
        'job_link': 'https://www.amazon.jobs/en/jobs/2891373/2025-software-development-engineer-embedded-development'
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
    
    print("\n5️⃣ Domain Legitimacy Check:")
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(job_data['job_link'])
    print(f"  Domain: {domain_result['domain']}")
    print(f"  Status: {domain_result['status']}")
    print(f"  Confidence: {domain_result['confidence']:.2f}")
    print(f"  DNS Status: {domain_result['dns_status']}")
    print(f"  SSL Status: {domain_result['ssl_status']}")
    
    print("\n6️⃣ Analysis:")
    if company_verification['verification_status'] == 'VERIFIED':
        print("  ✅ Company is verified")
    else:
        print("  ❌ Company verification failed")
        
    if job_title_verification['verification_status'] == 'VERIFIED':
        print("  ✅ Job title is verified")
    else:
        print("  ⚠️  Job title verification issues")
        
    if domain_result['status'] in ['official', 'trusted']:
        print("  ✅ Domain is legitimate")
    else:
        print("  ⚠️  Domain verification issues")
        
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
    
    # Overall legitimacy assessment
    print("\n🏆 Overall Legitimacy Assessment:")
    if (company_verification['verification_status'] == 'VERIFIED' and 
        domain_result['status'] in ['official', 'trusted'] and
        not would_be_flagged):
        print("  ✅ HIGHLY LIKELY LEGITIMATE")
        print("     - Company is verified")
        print("     - Domain is legitimate")
        print("     - No fraud flags")
    elif (is_in_whitelist and domain_result['status'] in ['official', 'trusted']):
        print("  ✅ LIKELY LEGITIMATE")
        print("     - Company is in whitelist")
        print("     - Domain is legitimate")
        print("     - May have minor verification issues due to rate limiting")
    else:
        print("  ⚠️  POTENTIALLY SUSPICIOUS")
        print("     - Further investigation recommended")

if __name__ == "__main__":
    test_amazon_job_verification()