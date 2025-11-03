#!/usr/bin/env python3
"""
Test script to demonstrate whitelist-based verification
"""

from company_whitelist import is_whitelisted
from linkedin_company_checker import check_companies_on_platforms

def test_verification_approaches():
    """Test both verification approaches"""
    print("🏢 Company Verification Test")
    print("=" * 50)
    
    # Test companies
    test_companies = ["Microsoft", "Google", "FakeCompany123"]
    
    for company in test_companies:
        print(f"\n🔍 Verifying: {company}")
        print("-" * 30)
        
        # 1. Whitelist verification (primary method)
        is_whitelisted_result = is_whitelisted(company)
        print(f"  Whitelist Verification: {'✅ PASS' if is_whitelisted_result else '❌ FAIL'}")
        
        # 2. Cross-platform verification (secondary method)
        try:
            platforms = ["linkedin.com/company", "indeed.com"]
            results = check_companies_on_platforms([company], platforms)
            company_results = results.get(company, {})
            confidence = company_results.get("confidence_score", 0.0)
            print(f"  Cross-Platform Verification: {confidence:.2f} confidence")
        except Exception as e:
            print(f"  Cross-Platform Verification: ❌ ERROR ({str(e)[:50]}...)")

if __name__ == "__main__":
    test_verification_approaches()