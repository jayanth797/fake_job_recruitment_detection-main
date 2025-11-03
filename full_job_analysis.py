#!/usr/bin/env python3
"""
Full job analysis to understand confidence scores
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company
from metadata_checks import DomainChecker

def full_job_analysis():
    """Perform full analysis of the Microsoft Research job posting"""
    print("🔍 Full Job Analysis for Microsoft Research Posting")
    print("=" * 50)
    
    # Job data exactly as provided
    job_data = {
        'title': 'Senior Applied Scientist – Search, Assistant, and Intelligence (open positions list)',
        'company': 'Microsoft Research',
        'company_profile': 'Microsoft Research is the research division of Microsoft.',
        'description': 'Join our team working on cutting-edge research in search and AI.',
        'job_link': 'https://www.microsoft.com/en-us/research/careers/open-positions/'
    }
    
    print("📋 Input Job Data:")
    for key, value in job_data.items():
        print(f"  {key}: {value}")
    
    # Step 1: Extract company name
    print("\n1️⃣ Company Name Extraction:")
    extracted_company = extract_company_name(job_data)
    print(f"  Extracted: '{extracted_company}'")
    
    # Step 2: Verify company existence
    print("\n2️⃣ Company Verification:")
    company_verification = verify_company_existence(extracted_company)
    print(f"  Status: {company_verification['verification_status']}")
    print(f"  Confidence Score: {company_verification['confidence_score']:.2f}")
    print(f"  Method: {company_verification.get('real_world_verification', 'N/A')}")
    
    # Step 3: Verify job title
    print("\n3️⃣ Job Title Verification:")
    job_title_verification = verify_job_title_for_company(extracted_company, job_data['title'])
    print(f"  Status: {job_title_verification['verification_status']}")
    print(f"  Confidence Score: {job_title_verification['confidence_score']:.2f}")
    print(f"  Platforms Found: {job_title_verification.get('platforms_found', 0)}/{job_title_verification.get('total_platforms', 0)}")
    
    # Step 4: Domain verification
    print("\n4️⃣ Domain Verification:")
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(job_data['job_link'])
    print(f"  Domain: {domain_result['domain']}")
    print(f"  Status: {domain_result['status']}")
    print(f"  Confidence: {domain_result['confidence']:.2f}")
    print(f"  DNS Status: {domain_result['dns_status']}")
    print(f"  SSL Status: {domain_result['ssl_status']}")
    
    # Step 5: Overall confidence calculation (simplified version)
    print("\n5️⃣ Overall Confidence Calculation:")
    
    # These are the main factors that contribute to overall confidence
    company_confidence = company_verification['confidence_score']
    title_confidence = job_title_verification['confidence_score']
    domain_confidence = domain_result['confidence']
    
    print(f"  Company Confidence: {company_confidence:.2f}")
    print(f"  Title Confidence: {title_confidence:.2f}")
    print(f"  Domain Confidence: {domain_confidence:.2f}")
    
    # Simple weighted average (this is a simplified version)
    overall_confidence = (company_confidence + title_confidence + domain_confidence) / 3
    print(f"  Overall Confidence: {overall_confidence:.2f}")
    
    # Step 6: Final assessment
    print("\n6️⃣ Final Assessment:")
    if overall_confidence >= 0.7:
        print("  ✅ HIGH CONFIDENCE - Likely legitimate")
    elif overall_confidence >= 0.4:
        print("  ⚠️  MEDIUM CONFIDENCE - Requires review")
    else:
        print("  ❌ LOW CONFIDENCE - Likely suspicious")
    
    print(f"\n📝 Detailed Component Analysis:")
    print(f"  Company Verification: {'✅ VERIFIED' if company_verification['verification_status'] == 'VERIFIED' else '⚠️  ' + company_verification['verification_status']}")
    print(f"  Job Title Verification: {'✅ VERIFIED' if job_title_verification['verification_status'] == 'VERIFIED' else '⚠️  ' + job_title_verification['verification_status']}")
    print(f"  Domain Verification: {'✅ OFFICIAL' if domain_result['status'] == 'official' else '⚠️  ' + domain_result['status']}")

if __name__ == "__main__":
    full_job_analysis()