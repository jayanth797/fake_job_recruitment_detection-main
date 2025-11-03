#!/usr/bin/env python3
"""
Test script to verify domain legitimacy checking for gTLD websites
"""

from metadata_checks import DomainChecker

def test_gtld_domains():
    """Test domain legitimacy checking for various gTLD domains"""
    print("🔍 gTLD Domain Legitimacy Testing")
    print("=" * 50)
    
    # Test various gTLD domains
    test_domains = [
        "https://www.google.com/jobs",           # .com - Major tech company
        "https://www.amazon.jobs",               # .jobs - Job-specific TLD
        "https://careers.microsoft.com",         # .com - Major tech company
        "https://www.linkedin.com/jobs",         # .com - Professional network
        "https://www.ibm.com/employment",        # .com - Major tech company
        "https://www.apple.com/jobs",            # .com - Major tech company
        "https://www.fakecompany.xyz/careers",   # .xyz - Often suspicious
        "https://jobportal.site/positions",      # .site - Often suspicious
        "https://careers.work/company",          # .work - Often suspicious
    ]
    
    domain_checker = DomainChecker()
    
    for i, domain_url in enumerate(test_domains, 1):
        print(f"\n{i}. Testing: {domain_url}")
        print("-" * 40)
        
        result = domain_checker.check_job_link(domain_url)
        
        print(f"  Domain: {result['domain']}")
        print(f"  Status: {result['status']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Reason: {result['reason']}")
        print(f"  DNS Status: {result['dns_status']}")
        print(f"  SSL Status: {result['ssl_status']}")
        
        # Determine legitimacy level
        if result['status'] in ['official', 'trusted'] and result['dns_status'] == 'RESOLVED' and result['ssl_status'] == 'VALID':
            print("  🟢 HIGHLY LEGITIMATE")
        elif result['status'] in ['official', 'trusted']:
            print("  🟡 LIKELY LEGITIMATE")
        elif result['status'] == 'suspicious':
            print("  🔴 POTENTIALLY SUSPICIOUS")
        else:
            print("  🟠 UNVERIFIED")

if __name__ == "__main__":
    test_gtld_domains()