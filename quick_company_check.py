#!/usr/bin/env python3
"""
Quick company verification tool.
Enter a company name and get instant verification results.
"""

from linkedin_company_checker import check_companies_on_platforms
import time

def check_company(company_name):
    """Check if a company exists on major platforms."""
    
    print(f"🔍 CHECKING COMPANY: {company_name}")
    print("=" * 50)
    print("Performing real web searches across platforms...")
    print("=" * 50)
    
    platforms = [
        "linkedin.com/company",
        "indeed.com", 
        "naukri.com",
        "glassdoor.com"
    ]
    
    start_time = time.time()
    
    try:
        results = check_companies_on_platforms([company_name], platforms)
        end_time = time.time()
        
        if company_name in results:
            company_data = results[company_name]
            
            print(f"\n📊 RESULTS FOR: {company_name}")
            print("-" * 30)
            
            # Platform verification
            verification_results = {k: v for k, v in company_data.items() if k != "confidence_score"}
            platforms_found = sum(1 for exists in verification_results.values() if exists)
            total_platforms = len(verification_results)
            confidence_score = company_data.get("confidence_score", 0.0)
            
            print(f"🏢 Company: {company_name}")
            print(f"📈 Platforms Found: {platforms_found}/{total_platforms}")
            print(f"🎯 Confidence Score: {confidence_score:.1%}")
            print(f"⏱️  Search Time: {end_time - start_time:.2f} seconds")
            
            print(f"\n🔍 PLATFORM VERIFICATION:")
            for platform, exists in verification_results.items():
                status = "✅ FOUND" if exists else "❌ NOT FOUND"
                platform_name = platform.replace('.com', '').replace('linkedin.com/company', 'LinkedIn')
                print(f"   {platform_name}: {status}")
            
            # Overall assessment
            print(f"\n📋 OVERALL ASSESSMENT:")
            if confidence_score >= 0.75:
                print("   ✅ HIGHLY LIKELY TO EXIST - Company found on most platforms")
            elif confidence_score >= 0.25:
                print("   ⚠️  PARTIALLY VERIFIED - Company found on some platforms")
            else:
                print("   ❌ NOT VERIFIED - Company not found on any platforms")
            
            return {
                'company': company_name,
                'exists': confidence_score > 0,
                'platforms_found': platforms_found,
                'total_platforms': total_platforms,
                'confidence': confidence_score,
                'search_time': end_time - start_time
            }
            
        else:
            print(f"❌ Error: Could not process company '{company_name}'")
            return None
            
    except Exception as e:
        print(f"❌ Error during verification: {e}")
        return None

def main():
    """Main function to run company verification."""
    
    print("🏢 COMPANY VERIFICATION TOOL")
    print("=" * 40)
    print("Enter a company name to check if it exists on major platforms.")
    print("Platforms checked: LinkedIn, Indeed, Naukri, Glassdoor")
    print("=" * 40)
    
    while True:
        print("\n" + "=" * 40)
        company_name = input("Enter company name (or 'quit' to exit): ").strip()
        
        if company_name.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
            
        if not company_name:
            print("❌ Please enter a company name.")
            continue
            
        print(f"\n🔍 Verifying '{company_name}'...")
        result = check_company(company_name)
        
        if result:
            print(f"\n✅ Verification complete!")
        else:
            print(f"\n❌ Verification failed!")

if __name__ == "__main__":
    main()












