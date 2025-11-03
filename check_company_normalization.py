#!/usr/bin/env python3
"""
Check how company names are normalized in the system
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def check_company_normalization():
    """Check how company names are normalized"""
    print("🔍 Company Name Normalization Check")
    print("=" * 40)
    
    # Define the company normalization dictionary as it exists in enhanced_app.py
    company_normalization = {
        'microsoft corporation': 'Microsoft',
        'microsoft corp': 'Microsoft',
        'microsoft inc': 'Microsoft',
        'microsoft research': 'Microsoft',
        'google llc': 'Google',
        'google inc': 'Google',
        'apple inc': 'Apple',
        'amazon.com inc': 'Amazon',
        'amazon inc': 'Amazon',
        'meta platforms inc': 'Meta',
        'meta inc': 'Meta',
        'facebook inc': 'Facebook',
        'tesla inc': 'Tesla',
        'netflix inc': 'Netflix',
        'uber technologies inc': 'Uber',
        'uber inc': 'Uber',
        'airbnb inc': 'Airbnb',
        'twitter inc': 'Twitter',
        'linkedin corporation': 'LinkedIn',
        'linkedin inc': 'LinkedIn',
        'salesforce inc': 'Salesforce',
        'oracle corporation': 'Oracle',
        'oracle inc': 'Oracle',
        'international business machines corporation': 'IBM',
        'ibm corporation': 'IBM',
        'intel corporation': 'Intel',
        'nvidia corporation': 'NVIDIA',
        'nvidia corp': 'NVIDIA',
        'adobe inc': 'Adobe',
        'paypal holdings inc': 'PayPal',
        'paypal inc': 'PayPal',
        'spotify technology s.a': 'Spotify',
        'zoom video communications inc': 'Zoom',
        'slack technologies inc': 'Slack',
        'dropbox inc': 'Dropbox',
        'box inc': 'Box',
        'infosys limited': 'Infosys',
        'infosys technologies limited': 'Infosys',
        'tata consultancy services': 'TCS',
        'tcs limited': 'TCS',
        'wipro limited': 'Wipro',
        'wipro technologies': 'Wipro'
    }
    
    # Test various Microsoft-related company names
    test_companies = [
        'Microsoft Research',
        'Microsoft',
        'Microsoft Corporation',
        'Microsoft Corp',
        'Microsoft Inc',
        'microsoft research',
        'MICROSOFT RESEARCH'
    ]
    
    print("Company Normalization Dictionary (relevant entries):")
    for alias, normalized in company_normalization.items():
        if 'microsoft' in alias:
            print(f"  '{alias}' -> '{normalized}'")
        
    print("\nTest Cases:")
    for company in test_companies:
        # Simulate the normalization process
        normalized = company
        company_lower = company.lower().strip()
        
        # Check if in normalization dictionary
        if company_lower in company_normalization:
            normalized = company_normalization[company_lower]
        
        print(f"  '{company}' -> '{normalized}'")

if __name__ == "__main__":
    check_company_normalization()