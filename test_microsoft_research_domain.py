#!/usr/bin/env python3
"""
Test script to verify the domain legitimacy of Microsoft Research job posting
"""

from metadata_checks import DomainChecker

def test_microsoft_research_domain():
    """Test domain legitimacy of Microsoft Research job posting"""
    print("🔍 Microsoft Research Domain Legitimacy Check")
    print("=" * 50)
    
    # Job link for Microsoft Research
    job_link = "https://www.microsoft.com/en-us/research/careers/open-positions/"
    
    print(f"🔗 Job Link: {job_link}")
    
    print("\n1️⃣ Domain Analysis:")
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(job_link)
    
    print(f"  Domain: {domain_result['domain']}")
    print(f"  Status: {domain_result['status']}")
    print(f"  Confidence: {domain_result['confidence']:.2f}")
    print(f"  Reason: {domain_result['reason']}")
    print(f"  DNS Status: {domain_result['dns_status']}")
    print(f"  SSL Status: {domain_result['ssl_status']}")
    
    print("\n2️⃣ Detailed Domain Information:")
    details = domain_result.get('details', {})
    
    # DNS details
    if isinstance(details, dict):
        dns_details = details.get('dns_details', {})
        print(f"  DNS Resolution: {dns_details.get('resolved', 'Unknown')}")
        if 'ip_addresses' in dns_details:
            print(f"  IP Addresses: {dns_details['ip_addresses']}")
        
        # SSL details
        ssl_details = details.get('ssl_details', {})
        print(f"  SSL Valid: {ssl_details.get('valid', 'Unknown')}")
        if 'not_after' in ssl_details:
            print(f"  SSL Expiry: {ssl_details['not_after']}")
    
    print("\n3️⃣ Security Assessment:")
    if domain_result['status'] == 'official':
        print("  ✅ OFFICIAL DOMAIN")
        print("     - Belongs to Microsoft's official domain")
        print("     - High trust level")
    elif domain_result['status'] == 'trusted':
        print("  ✅ TRUSTED DOMAIN")
        print("     - Recognized legitimate domain")
        print("     - Medium to high trust level")
    elif domain_result['status'] == 'suspicious':
        print("  ⚠️  SUSPICIOUS DOMAIN")
        print("     - Potential security risk")
        print("     - Further investigation recommended")
    else:
        print("  ❓ UNVERIFIED DOMAIN")
        print("     - Domain not in whitelist")
        print("     - Manual verification recommended")
    
    print("\n4️⃣ Overall Assessment:")
    if domain_result['status'] in ['official', 'trusted'] and domain_result['dns_status'] == 'RESOLVED' and domain_result['ssl_status'] == 'VALID':
        print("  🏆 HIGHLY LEGITIMATE")
        print("     - Domain is official Microsoft domain")
        print("     - DNS resolves correctly")
        print("     - SSL certificate is valid")
    elif domain_result['status'] == 'official' and domain_result['dns_status'] == 'RESOLVED':
        print("  🏆 LIKELY LEGITIMATE")
        print("     - Domain is official")
        print("     - DNS resolves correctly")
        print("     - SSL status needs attention")
    else:
        print("  ⚠️  POTENTIALLY SUSPICIOUS")
        print("     - Domain verification issues")
        print("     - Further investigation recommended")

if __name__ == "__main__":
    test_microsoft_research_domain()