#!/usr/bin/env python3
"""
Analyze why Microsoft Research job posting has low confidence despite being legitimate
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_app import extract_company_name, verify_company_existence, verify_job_title_for_company
from metadata_checks import DomainChecker
from company_whitelist import is_whitelisted

def analyze_microsoft_research_posting():
    """Analyze the Microsoft Research job posting"""
    print("🔍 Microsoft Research Job Posting Analysis")
    print("=" * 50)
    
    # Job data
    job_data = {
        'title': 'Senior Applied Scientist – Search, Assistant, and Intelligence (open positions list)',
        'company': 'Microsoft Research',
        'company_profile': 'Microsoft Research is the research division of Microsoft.',
        'description': 'Join our team working on cutting-edge research in search and AI.',
        'job_link': 'https://www.microsoft.com/en-us/research/careers/open-positions/'
    }
    
    print("📋 Job Data:")
    print(f"  Title: {job_data['title']}")
    print(f"  Company: {job_data['company']}")
    print(f"  Link: {job_data['job_link']}")
    
    # 1. Company Name Extraction
    print("\n1️⃣ Company Name Extraction:")
    extracted_company = extract_company_name(job_data)
    print(f"  Extracted Company: '{extracted_company}'")
    
    # 2. Whitelist Check
    print("\n2️⃣ Whitelist Check:")
    is_in_whitelist = is_whitelisted(extracted_company)
    print(f"  In Whitelist: {'✅ YES' if is_in_whitelist else '❌ NO'}")
    
    # 3. Company Verification
    print("\n3️⃣ Company Verification:")
    company_verification = verify_company_existence(extracted_company)
    print(f"  Status: {company_verification['verification_status']}")
    print(f"  Confidence Score: {company_verification['confidence_score']:.2f}")
    print(f"  Method: {company_verification.get('real_world_verification', 'N/A')}")
    if 'verification_results' in company_verification:
        print("  Platform Results:")
        for platform, result in company_verification['verification_results'].items():
            status = "✅ FOUND" if result else "❌ NOT FOUND"
            print(f"    {platform}: {status}")
    
    # 4. Job Title Verification
    print("\n4️⃣ Job Title Verification:")
    job_title_verification = verify_job_title_for_company(extracted_company, job_data['title'])
    print(f"  Status: {job_title_verification['verification_status']}")
    print(f"  Confidence Score: {job_title_verification['confidence_score']:.2f}")
    print(f"  Platforms Found: {job_title_verification.get('platforms_found', 0)}/{job_title_verification.get('total_platforms', 0)}")
    
    # 5. Domain Legitimacy Check
    print("\n5️⃣ Domain Legitimacy Check:")
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(job_data['job_link'])
    print(f"  Domain: {domain_result['domain']}")
    print(f"  Status: {domain_result['status']}")
    print(f"  Confidence: {domain_result['confidence']:.2f}")
    print(f"  DNS Status: {domain_result['dns_status']}")
    print(f"  SSL Status: {domain_result['ssl_status']}")
    
    # 6. Analysis of Low Confidence
    print("\n6️⃣ Analysis of Confidence Scores:")
    
    # Company verification analysis
    print("  Company Verification Analysis:")
    if company_verification['confidence_score'] < 0.5:
        print("    ⚠️  Low confidence in company verification")
        if company_verification['verification_status'] == 'NOT_FOUND':
            print("      - Company not found on major platforms")
        elif company_verification['verification_status'] == 'PARTIAL':
            print("      - Company found on some platforms but not others")
        # Check if it's because of "Microsoft Research" vs "Microsoft"
        if extracted_company.lower() == 'microsoft research':
            print("      - May be due to 'Microsoft Research' not being normalized to 'Microsoft'")
            print("      - Try checking 'Microsoft' directly:")
            parent_company_check = verify_company_existence('Microsoft')
            print(f"        Microsoft verification: {parent_company_check['verification_status']} ({parent_company_check['confidence_score']:.2f})")
    else:
        print("    ✅ Good confidence in company verification")
    
    # Job title verification analysis
    print("  Job Title Verification Analysis:")
    if job_title_verification['confidence_score'] < 0.5:
        print("    ⚠️  Low confidence in job title verification")
        platforms_found = job_title_verification.get('platforms_found', 0)
        total_platforms = job_title_verification.get('total_platforms', 1)
        if platforms_found == 0:
            print("      - Job title not found on any major platforms")
        elif total_platforms > 0 and platforms_found / total_platforms < 0.5:
            print(f"      - Job title only found on {platforms_found}/{total_platforms} platforms")
        # Check for research-related terms
        research_terms = ['research', 'scientist', 'search', 'intelligence']
        title_lower = job_data['title'].lower()
        found_terms = [term for term in research_terms if term in title_lower]
        if found_terms:
            print(f"      - Research-related terms found: {found_terms}")
        else:
            print("      - No research-related terms found")
    else:
        print("    ✅ Good confidence in job title verification")
    
    # Domain verification analysis
    print("  Domain Verification Analysis:")
    domain_confidence = domain_result.get('confidence', 0)
    if isinstance(domain_confidence, (int, float)) and domain_confidence < 0.5:
        print("    ⚠️  Low confidence in domain verification")
        if domain_result['status'] != 'official':
            print(f"      - Domain status is '{domain_result['status']}' instead of 'official'")
        if domain_result['dns_status'] != 'RESOLVED':
            print(f"      - DNS status is '{domain_result['dns_status']}'")
        if domain_result['ssl_status'] != 'VALID':
            print(f"      - SSL status is '{domain_result['ssl_status']}'")
    else:
        print("    ✅ Good confidence in domain verification")
    
    # Overall assessment
    print("\n7️⃣ Overall Assessment:")
    low_confidence_factors = []
    
    if company_verification['confidence_score'] < 0.5:
        low_confidence_factors.append("Company verification")
    if job_title_verification['confidence_score'] < 0.5:
        low_confidence_factors.append("Job title verification")
    domain_confidence = domain_result.get('confidence', 0)
    if isinstance(domain_confidence, (int, float)) and domain_confidence < 0.5:
        low_confidence_factors.append("Domain verification")
    
    if low_confidence_factors:
        print(f"  ⚠️  Low confidence factors: {', '.join(low_confidence_factors)}")
        if "Company verification" in low_confidence_factors and extracted_company.lower() == 'microsoft research':
            print("  💡 Recommendation:")
            print("     - Add 'microsoft research': 'Microsoft' to company normalization dictionary")
            print("     - This will map Microsoft Research to Microsoft for whitelist verification")
    else:
        print("  ✅ All verification components have good confidence")

if __name__ == "__main__":
    analyze_microsoft_research_posting()