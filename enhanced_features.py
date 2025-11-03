#!/usr/bin/env python3
"""
Enhanced Feature Engineering for Production-Grade Fake Job Detection
==================================================================

This module adds realistic production-grade features to enhance the fake job
detection pipeline with domain analysis, contact information validation,
and advanced metadata features.
"""

import pandas as pd
import numpy as np
import re
import urllib.parse
from datetime import datetime, timedelta
import random
from typing import Dict, List, Tuple, Optional
import json
import os

class EnhancedFeatureEngineer:
    """Production-grade feature engineering for fake job detection."""
    
    def __init__(self, whitelist_path: str = "data/official_domains.json"):
        """Initialize the enhanced feature engineer."""
        self.whitelist_path = whitelist_path
        self.official_domains = self._load_whitelist()
        
        # Suspicious domain patterns
        self.suspicious_domain_patterns = [
            r'job-', r'career-', r'work-', r'hire-', r'apply-',
            r'employment-', r'position-', r'vacancy-', r'opening-',
            r'apply-now', r'get-hired', r'find-job', r'work-from-home',
            r'remote-work', r'online-job', r'part-time', r'full-time'
        ]
        
        # Legitimate subdomain patterns
        self.legitimate_subdomain_patterns = [
            r'careers\.', r'jobs\.', r'work\.', r'join\.', r'apply\.',
            r'careers-', r'jobs-', r'work-', r'join-', r'apply-'
        ]
        
        # Suspicious TLDs
        self.suspicious_tlds = {
            '.xyz', '.top', '.info', '.site', '.online', '.tech', 
            '.digital', '.space', '.click', '.link', '.work', '.jobs',
            '.careers', '.hiring', '.recruit', '.apply', '.get'
        }
        
        print(f"Enhanced Feature Engineer initialized with {len(self.official_domains)} official domains")
    
    def _load_whitelist(self) -> Dict[str, str]:
        """Load the official domains whitelist."""
        try:
            if os.path.exists(self.whitelist_path):
                with open(self.whitelist_path, 'r', encoding='utf-8') as f:
                    domains = json.load(f)
                return domains
            else:
                print(f"Warning: {self.whitelist_path} not found. Using empty whitelist.")
                return {}
        except Exception as e:
            print(f"Error loading whitelist: {e}")
            return {}
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            parsed = urllib.parse.urlparse(url)
            domain = parsed.netloc.lower()
            
            if domain.startswith('www.'):
                domain = domain[4:]
            
            return domain
        except Exception:
            return url.lower() if url else ""
    
    def _simulate_domain_age(self, domain: str) -> int:
        """
        Simulate domain age based on domain characteristics.
        In production, this would be replaced with real WHOIS data.
        """
        # Simulate realistic domain ages
        if domain in self.official_domains.values():
            # Official domains are typically older
            return random.randint(1000, 5000)  # 3-14 years
        elif any(tld in domain for tld in self.suspicious_tlds):
            # Suspicious TLDs are typically newer
            return random.randint(1, 365)  # 1 day to 1 year
        else:
            # Unknown domains
            return random.randint(30, 2000)  # 1 month to 5 years
    
    def _analyze_subdomain(self, domain: str) -> Dict[str, any]:
        """Analyze subdomain patterns and legitimacy."""
        subdomain_info = {
            'has_subdomain': False,
            'subdomain_type': 'none',
            'is_legitimate_subdomain': False,
            'subdomain_depth': 0
        }
        
        if '.' in domain:
            parts = domain.split('.')
            if len(parts) > 2:
                subdomain_info['has_subdomain'] = True
                subdomain_info['subdomain_depth'] = len(parts) - 2
                
                # Check if it's a legitimate subdomain pattern
                for pattern in self.legitimate_subdomain_patterns:
                    if re.search(pattern, domain):
                        subdomain_info['is_legitimate_subdomain'] = True
                        subdomain_info['subdomain_type'] = 'legitimate'
                        break
                
                # Check if it's suspicious
                for pattern in self.suspicious_domain_patterns:
                    if re.search(pattern, domain):
                        subdomain_info['subdomain_type'] = 'suspicious'
                        break
                
                if subdomain_info['subdomain_type'] == 'none':
                    subdomain_info['subdomain_type'] = 'neutral'
        
        return subdomain_info
    
    def _detect_suspicious_domain_keywords(self, domain: str) -> Dict[str, any]:
        """Detect suspicious keywords in domain names."""
        suspicious_info = {
            'suspicious_keywords_count': 0,
            'suspicious_keywords': [],
            'suspicious_score': 0.0
        }
        
        for pattern in self.suspicious_domain_patterns:
            if re.search(pattern, domain):
                keyword = pattern.replace('\\', '').replace('-', '')
                suspicious_info['suspicious_keywords'].append(keyword)
                suspicious_info['suspicious_keywords_count'] += 1
        
        # Calculate suspicious score
        suspicious_info['suspicious_score'] = min(1.0, suspicious_info['suspicious_keywords_count'] * 0.2)
        
        return suspicious_info
    
    def _analyze_contact_information(self, job_data: Dict) -> Dict[str, any]:
        """Analyze contact information for legitimacy."""
        contact_info = {
            'corporate_email': 0,
            'phone_number_present': 0,
            'external_links': 0,
            'contact_consistency': 0
        }
        
        # Check for corporate email
        if 'company_profile' in job_data and job_data['company_profile']:
            company_profile = str(job_data['company_profile']).lower()
            
            # Look for email patterns
            email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            emails = re.findall(email_pattern, company_profile)
            
            for email in emails:
                domain = email.split('@')[1] if '@' in email else ""
                if domain in self.official_domains.values():
                    contact_info['corporate_email'] = 1
                    break
        
        # Check for phone numbers
        if 'company_profile' in job_data and job_data['company_profile']:
            profile_text = str(job_data['company_profile'])
            phone_patterns = [
                r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # US format
                r'\b\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,4}\b',  # International
                r'\b\(\d{3}\)\s*\d{3}[-.]?\d{4}\b'  # (123) 456-7890
            ]
            
            for pattern in phone_patterns:
                if re.search(pattern, profile_text):
                    contact_info['phone_number_present'] = 1
                    break
        
        # Check for external links (simplified - in production would check actual redirects)
        if 'company_profile' in job_data and job_data['company_profile']:
            profile_text = str(job_data['company_profile'])
            url_pattern = r'https?://[^\s<>"]+|www\.[^\s<>"]+'
            urls = re.findall(url_pattern, profile_text)
            
            for url in urls:
                url_domain = self._extract_domain(url)
                if url_domain and url_domain not in self.official_domains.values():
                    contact_info['external_links'] = 1
                    break
        
        # Contact consistency (simplified logic)
        if contact_info['corporate_email'] and contact_info['phone_number_present']:
            contact_info['contact_consistency'] = 1
        
        return contact_info
    
    def _analyze_job_metadata(self, job_data: Dict) -> Dict[str, any]:
        """Analyze job and company metadata features."""
        metadata_info = {
            'company_profile_length': 0,
            'logo_present': 0,
            'employment_type_encoded': {},
            'location_consistency': 0,
            'salary_anomaly': 0
        }
        
        # Company profile length
        if 'company_profile' in job_data and job_data['company_profile']:
            metadata_info['company_profile_length'] = len(str(job_data['company_profile']))
        
        # Logo presence (simplified - in production would check actual images)
        if 'has_company_logo' in job_data:
            metadata_info['logo_present'] = int(job_data['has_company_logo'])
        
        # Employment type encoding
        employment_type = job_data.get('employment_type', 'Unknown').lower()
        employment_types = ['full-time', 'part-time', 'contract', 'temporary', 'internship', 'freelance']
        
        for emp_type in employment_types:
            metadata_info['employment_type_encoded'][f'employment_{emp_type.replace("-", "_")}'] = int(employment_type == emp_type)
        
        # Location consistency (simplified - check if location matches company profile)
        if 'location' in job_data and 'company_profile' in job_data:
            location = str(job_data['location']).lower()
            company_profile = str(job_data['company_profile']).lower()
            
            # Simple consistency check
            if location in company_profile or any(word in company_profile for word in location.split()):
                metadata_info['location_consistency'] = 1
        
        # Salary anomaly detection (simplified)
        if 'salary_range' in job_data and job_data['salary_range']:
            salary_text = str(job_data['salary_range']).lower()
            
            # Check for unrealistic salary patterns
            unrealistic_patterns = [
                r'\$100,?000\+', r'\$200,?000\+', r'\$500,?000\+',
                r'unlimited', r'no limit', r'earn what you want'
            ]
            
            for pattern in unrealistic_patterns:
                if re.search(pattern, salary_text):
                    metadata_info['salary_anomaly'] = 1
                    break
        
        return metadata_info
    
    def _calculate_domain_trust_score(self, domain: str, subdomain_info: Dict, suspicious_info: Dict) -> float:
        """Calculate a trust score for the domain."""
        trust_score = 1.0
        
        # Penalize suspicious TLDs
        if any(tld in domain for tld in self.suspicious_tlds):
            trust_score -= 0.4
        
        # Penalize suspicious keywords
        trust_score -= suspicious_info['suspicious_score']
        
        # Penalize deep subdomains
        if subdomain_info['subdomain_depth'] > 2:
            trust_score -= 0.2
        
        # Bonus for legitimate subdomains
        if subdomain_info['is_legitimate_subdomain']:
            trust_score += 0.1
        
        # Bonus for official domains
        if domain in self.official_domains.values():
            trust_score += 0.3
        
        return max(0.0, min(1.0, trust_score))
    
    def engineer_features(self, job_data: Dict) -> Dict[str, any]:
        """
        Engineer all enhanced features for a job posting.
        
        Args:
            job_data: Dictionary containing job information
            
        Returns:
            Dictionary with all engineered features
        """
        enhanced_features = {}
        
        # Extract domain from URL if present
        domain = ""
        if 'url' in job_data and job_data['url']:
            domain = self._extract_domain(job_data['url'])
        
        # 1. Website & Domain Features
        if domain:
            enhanced_features['domain_age_days'] = self._simulate_domain_age(domain)
            enhanced_features['is_https'] = 1 if 'https://' in str(job_data.get('url', '')) else 0
            
            # Subdomain analysis
            subdomain_info = self._analyze_subdomain(domain)
            enhanced_features.update({
                'has_subdomain': int(subdomain_info['has_subdomain']),
                'subdomain_depth': subdomain_info['subdomain_depth'],
                'is_legitimate_subdomain': int(subdomain_info['is_legitimate_subdomain']),
                'subdomain_type_suspicious': int(subdomain_info['subdomain_type'] == 'suspicious'),
                'subdomain_type_legitimate': int(subdomain_info['subdomain_type'] == 'legitimate')
            })
            
            # Suspicious domain keywords
            suspicious_info = self._detect_suspicious_domain_keywords(domain)
            enhanced_features.update({
                'suspicious_keywords_count': suspicious_info['suspicious_keywords_count'],
                'suspicious_keywords_score': suspicious_info['suspicious_score']
            })
            
            # Domain trust score
            enhanced_features['domain_trust_score'] = self._calculate_domain_trust_score(
                domain, subdomain_info, suspicious_info
            )
        else:
            # Default values if no domain
            enhanced_features.update({
                'domain_age_days': 0,
                'is_https': 0,
                'has_subdomain': 0,
                'subdomain_depth': 0,
                'is_legitimate_subdomain': 0,
                'subdomain_type_suspicious': 0,
                'subdomain_type_legitimate': 0,
                'suspicious_keywords_count': 0,
                'suspicious_keywords_score': 0.0,
                'domain_trust_score': 0.0
            })
        
        # 2. Contact Information Features
        contact_info = self._analyze_contact_information(job_data)
        enhanced_features.update(contact_info)
        
        # 3. Job & Company Metadata Features
        metadata_info = self._analyze_job_metadata(job_data)
        enhanced_features.update(metadata_info)
        
        # 4. Additional Security Features
        enhanced_features.update({
            'urgency_indicators': self._detect_urgency_indicators(job_data),
            'financial_red_flags': self._detect_financial_red_flags(job_data),
            'experience_anomalies': self._detect_experience_anomalies(job_data),
            'company_credibility': self._assess_company_credibility(job_data)
        })
        
        return enhanced_features
    
    def _detect_urgency_indicators(self, job_data: Dict) -> int:
        """Detect urgency indicators in job postings."""
        urgency_words = [
            'urgent', 'hurry', 'limited time', 'quick', 'immediate',
            'asap', 'fast', 'rush', 'deadline', 'expires soon'
        ]
        
        text_fields = ['title', 'description', 'requirements', 'benefits']
        urgency_count = 0
        
        for field in text_fields:
            if field in job_data and job_data[field]:
                text = str(job_data[field]).lower()
                for word in urgency_words:
                    if word in text:
                        urgency_count += 1
        
        return min(urgency_count, 3)  # Cap at 3
    
    def _detect_financial_red_flags(self, job_data: Dict) -> int:
        """Detect financial red flags."""
        red_flags = [
            'registration fee', 'application fee', 'training fee',
            'investment required', 'buy equipment', 'pay for materials',
            'commission only', 'no base salary', 'earn what you want'
        ]
        
        text_fields = ['title', 'description', 'requirements', 'benefits']
        flag_count = 0
        
        for field in text_fields:
            if field in job_data and job_data[field]:
                text = str(job_data[field]).lower()
                for flag in red_flags:
                    if flag in text:
                        flag_count += 1
        
        return min(flag_count, 3)  # Cap at 3
    
    def _detect_experience_anomalies(self, job_data: Dict) -> int:
        """Detect anomalies in experience requirements."""
        anomalies = 0
        
        if 'requirements' in job_data and job_data['requirements']:
            requirements = str(job_data['requirements']).lower()
            
            # Check for contradictory requirements
            if 'no experience needed' in requirements and 'senior' in requirements:
                anomalies += 1
            
            if 'entry level' in requirements and '10+ years' in requirements:
                anomalies += 1
            
            if 'expert' in requirements and 'training provided' in requirements:
                anomalies += 1
        
        return anomalies
    
    def _assess_company_credibility(self, job_data: Dict) -> float:
        """Assess overall company credibility score."""
        credibility_score = 0.5  # Base score
        
        # Company profile length bonus
        if 'company_profile' in job_data and job_data['company_profile']:
            profile_length = len(str(job_data['company_profile']))
            if profile_length > 200:
                credibility_score += 0.2
            elif profile_length > 100:
                credibility_score += 0.1
        
        # Logo presence bonus
        if job_data.get('has_company_logo', False):
            credibility_score += 0.1
        
        # Questions presence bonus
        if job_data.get('has_questions', False):
            credibility_score += 0.1
        
        # Employment type bonus
        employment_type = job_data.get('employment_type', '').lower()
        if employment_type in ['full-time', 'part-time']:
            credibility_score += 0.1
        
        # Penalize suspicious patterns
        if self._detect_urgency_indicators(job_data) > 1:
            credibility_score -= 0.2
        
        if self._detect_financial_red_flags(job_data) > 1:
            credibility_score -= 0.3
        
        return max(0.0, min(1.0, credibility_score))
    
    def get_feature_summary(self) -> Dict[str, any]:
        """Get summary of all available features."""
        return {
            'total_features': 25,
            'feature_categories': {
                'domain_features': 10,
                'contact_features': 4,
                'metadata_features': 5,
                'security_features': 6
            },
            'feature_names': [
                'domain_age_days', 'is_https', 'has_subdomain', 'subdomain_depth',
                'is_legitimate_subdomain', 'subdomain_type_suspicious', 'subdomain_type_legitimate',
                'suspicious_keywords_count', 'suspicious_keywords_score', 'domain_trust_score',
                'corporate_email', 'phone_number_present', 'external_links', 'contact_consistency',
                'company_profile_length', 'logo_present', 'employment_type_encoded',
                'location_consistency', 'salary_anomaly', 'urgency_indicators',
                'financial_red_flags', 'experience_anomalies', 'company_credibility'
            ]
        }

# Example usage and testing
if __name__ == "__main__":
    # Initialize the enhanced feature engineer
    engineer = EnhancedFeatureEngineer()
    
    # Test job posting
    test_job = {
        'title': 'Senior Software Engineer - URGENT HIRING',
        'company_profile': 'We are a fast-growing tech startup looking for talented developers. Contact us at careers@company.com or call (555) 123-4567. Visit our website at https://external-site.com for more info.',
        'description': 'Join our team and earn big money! Limited time offer. Registration fee required.',
        'requirements': 'No experience needed. Training provided.',
        'benefits': 'High commission, bonuses, training provided',
        'employment_type': 'Contract',
        'telecommuting': 1,
        'location': 'Remote',
        'url': 'https://careers.company.com/job/123',
        'has_company_logo': 1,
        'has_questions': 0,
        'salary_range': '$100,000+'
    }
    
    print("Enhanced Feature Engineering Test")
    print("=" * 50)
    
    # Engineer features
    features = engineer.engineer_features(test_job)
    
    print("Generated Features:")
    for feature, value in features.items():
        print(f"  {feature}: {value}")
    
    # Show feature summary
    print("\n" + "=" * 50)
    summary = engineer.get_feature_summary()
    print("Feature Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
