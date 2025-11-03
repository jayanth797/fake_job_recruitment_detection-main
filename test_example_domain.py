#!/usr/bin/env python3
"""
Test script to analyze why the system flags example.com/jobs/bluepeak-ds-nlp-221
"""

from metadata_checks import DomainChecker

def test_example_domain():
    """Test domain legitimacy of the provided URL"""
    print("🔍 Domain Analysis for: https://example.com/jobs/bluepeak-ds-nlp-221")
    print("=" * 70)
    
    # The URL in question
    url = "https://example.com/jobs/bluepeak-ds-nlp-221"
    
    print(f"🔗 URL: {url}")
    
    print("\n1️⃣ Domain Analysis:")
    domain_checker = DomainChecker()
    domain_result = domain_checker.check_job_link(url)
    
    print(f"  Domain: {domain_result['domain']}")
    print(f"  Status: {domain_result['status']}")
    print(f"  Confidence: {domain_result['confidence']:.2f}")
    print(f"  Reason: {domain_result['reason']}")
    print(f"  DNS Status: {domain_result['dns_status']}")
    print(f"  SSL Status: {domain_result['ssl_status']}")
    
    print("\n2️⃣ Detailed Analysis:")
    details = domain_result.get('details', {})
    
    # Handle details safely
    if isinstance(details, dict):
        print(f"  Match Type: {details.get('match_type', 'N/A')}")
        
        if 'suspicious_flags' in details:
            print(f"  Suspicious Flags: {details['suspicious_flags']}")
        
        if 'hyphen_count' in details:
            print(f"  Hyphen Count: {details['hyphen_count']}")
        
        if 'domain_length' in details:
            print(f"  Domain Length: {details['domain_length']}")
    
    print("\n3️⃣ Why This Might Be Flagged:")
    if domain_result['status'] == 'suspicious':
        print("  ⚠️  SUSPICIOUS DOMAIN DETECTED")
        if 'example.com' in domain_result['domain']:
            print("     - 'example.com' is a reserved domain for documentation/examples")
            print("     - Not used for legitimate business websites")
        # Handle details safely
        if isinstance(details, dict) and details.get('hyphen_count', 0) > 3:
            print("     - Too many hyphens in domain (often used by fake sites)")
        if isinstance(details, dict) and 'suspicious_patterns' in str(details.get('suspicious_flags', [])):
            print("     - Domain contains suspicious patterns")
    elif domain_result['status'] == 'unverified':
        print("  ❓ UNVERIFIED DOMAIN")
        print("     - Domain not in whitelist")
        print("     - No obvious suspicious patterns detected")
    else:
        print("  ✅ DOMAIN VERIFIED")
        print("     - Domain is in whitelist")
        print("     - No security concerns")
    
    print("\n4️⃣ Security Recommendations:")
    if domain_result['status'] == 'suspicious':
        print("  🛑 AVOID THIS WEBSITE")
        print("     - example.com is reserved for documentation only")
        print("     - Legitimate companies do not use example.com for job postings")
        print("     - This is likely a fake job posting or phishing attempt")
    elif domain_result['status'] == 'unverified':
        print("  ⚠️  EXERCISE CAUTION")
        print("     - Verify through official company channels")
        print("     - Check for official job postings on company websites")
    else:
        print("  ✅ SAFE TO PROCEED")
        print("     - Domain is verified as legitimate")

if __name__ == "__main__":
    test_example_domain()