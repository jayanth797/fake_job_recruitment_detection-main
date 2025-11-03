#!/usr/bin/env python3
"""
Test script to demonstrate cross-platform company and job verification
"""

from linkedin_company_checker import check_companies_on_platforms, check_job_titles_for_company

def test_cross_platform_verification():
    """Test cross-platform verification for Microsoft"""
    print("🏢 Cross-Platform Company Verification Test")
    print("=" * 50)
    
    # Test companies
    companies = ["Microsoft", "Google", "FakeCompany123"]
    
    # Platforms to check
    platforms = [
        "linkedin.com/company",
        "indeed.com",
        "naukri.com",
        "glassdoor.com"
    ]
    
    print(f"Testing {len(companies)} companies across {len(platforms)} platforms...")
    
    # Perform verification
    results = check_companies_on_platforms(companies, platforms)
    
    # Print results
    for company, company_results in results.items():
        print(f"\n📊 {company}:")
        print("-" * 30)
        
        platforms_found = 0
        for platform, exists in company_results.items():
            if platform != "confidence_score":
                status = "✅ FOUND" if exists else "❌ NOT FOUND"
                print(f"  {platform}: {status}")
                if exists:
                    platforms_found += 1
        
        confidence = company_results.get("confidence_score", 0.0)
        print(f"  Confidence Score: {confidence:.2f}")
        
        # Verification status
        if confidence >= 0.75:
            status = "VERIFIED"
        elif confidence >= 0.25:
            status = "PARTIAL"
        else:
            status = "NOT_FOUND"
        print(f"  Status: {status}")

def test_job_title_verification():
    """Test job title verification"""
    print("\n\n💼 Job Title Verification Test")
    print("=" * 50)
    
    # Test cases
    test_cases = [
        ("Microsoft", "Senior Applied Scientist"),
        ("Google", "Software Engineer"),
        ("FakeCompany123", "Work From Home"),
    ]
    
    platforms = [
        "linkedin.com/company",
        "indeed.com",
        "naukri.com",
        "glassdoor.com"
    ]
    
    for company, job_title in test_cases:
        print(f"\n🔍 {company} - {job_title}")
        print("-" * 40)
        
        try:
            result = check_job_titles_for_company(company, job_title, platforms)
            
            platforms_found = result.get('platforms_found', 0)
            total_platforms = result.get('total_platforms', 0)
            confidence = result.get('confidence_score', 0.0)
            
            print(f"  Platforms Found: {platforms_found}/{total_platforms}")
            print(f"  Confidence Score: {confidence:.2f}")
            
            if confidence >= 0.5:
                status = "VERIFIED"
            elif confidence >= 0.25:
                status = "PARTIAL"
            else:
                status = "NOT_FOUND"
            print(f"  Status: {status}")
            
        except Exception as e:
            print(f"  Error: {e}")

if __name__ == "__main__":
    test_cross_platform_verification()
    test_job_title_verification()