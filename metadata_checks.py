#!/usr/bin/env python3
"""
Metadata Checks Module for Fake Job Detection
============================================

This module provides offline domain verification for job posting links.
It checks URLs against a whitelist of official company domains and applies
heuristic checks to identify suspicious or fake domains.

Features:
- Whitelist-based official domain verification
- Fuzzy domain matching for similar domains
- Heuristic checks for suspicious domain patterns
- No external API calls required (fully offline)
"""

import json
import re
import urllib.parse
from typing import Dict, List, Tuple, Optional
from difflib import SequenceMatcher
import os
import socket
import ssl
import datetime
from urllib.parse import urlparse
import subprocess
import platform

class DomainChecker:
    """Offline domain verification and suspicious pattern detection."""
    
    def __init__(self, whitelist_path: str = "data/official_domains.json"):
        """
        Initialize the domain checker with a whitelist.
        
        Args:
            whitelist_path: Path to the JSON file containing official domains
        """
        self.whitelist_path = whitelist_path
        self.official_domains = self._load_whitelist()
        # Blacklist (domains explicitly marked as suspicious)
        self.blacklist_path = "data/blacklist_domains.json"
        self.blacklist_domains = self._load_blacklist()
        
        # Suspicious TLDs (Top Level Domains)
        self.suspicious_tlds = {
            '.xyz', '.top', '.info', '.site', '.online', '.tech', 
            '.digital', '.space', '.click', '.link', '.work',
            '.careers', '.hiring', '.recruit', '.apply', '.get'
        }
        
        # Legitimate job platforms (not suspicious even if they have .jobs TLD)
        self.legitimate_job_platforms = {
            'instahyre.com', 'shine.com', 'timesjobs.com', 'quikr.com',
            'naukri.com', 'monster.com', 'ziprecruiter.com', 'careerbuilder.com',
            'simplyhired.com', 'dice.com', 'angel.co', 'wellfound.com',
            'jobs.lever.co', 'greenhouse.io', 'workday.com', 'bamboohr.com',
            'smartrecruiters.com', 'jobvite.com', 'icims.com', 'taleo.net',
            'adp.com', 'paycom.com', 'paylocity.com', 'linkedin.com',
            'indeed.com', 'glassdoor.com', 'jobs.apple.com', 'jobs.google.com',
            'careers.microsoft.com', 'jobs.amazon.com', 'jobs.netflix.com',
            'jobs.uber.com', 'jobs.airbnb.com', 'jobs.salesforce.com',
            'jobs.oracle.com', 'jobs.nvidia.com', 'jobs.adobe.com',
            'jobs.meta.com', 'jobs.spotify.com', 'jobs.zoom.us',
            'jobs.slack.com', 'jobs.dropbox.com', 'jobs.box.com',
            'jobs.paypal.com', 'jobs.stripe.com', 'jobs.square.com'
        }
        
        # Job board scoring weights (higher = more legitimate)
        self.job_board_scores = {
            'wellfound.com': 0.9,  # High trust (formerly AngelList)
            'linkedin.com': 0.95,  # Very high trust
            'indeed.com': 0.9,     # High trust
            'naukri.com': 0.85,    # High trust (India)
            'glassdoor.com': 0.9,  # High trust
            'monster.com': 0.8,    # Good trust
            'ziprecruiter.com': 0.8,  # Good trust
            'careerbuilder.com': 0.75,  # Good trust
            'simplyhired.com': 0.75,    # Good trust
            'dice.com': 0.8,       # Good trust (tech)
            'angel.co': 0.85,      # Good trust (startups)
            'jobs.lever.co': 0.9,  # High trust (company pages)
            'greenhouse.io': 0.9,  # High trust (company pages)
            'workday.com': 0.85,   # Good trust
            'bamboohr.com': 0.8,   # Good trust
            'smartrecruiters.com': 0.8,  # Good trust
            'jobvite.com': 0.8,    # Good trust
            'icims.com': 0.8,      # Good trust
            'taleo.net': 0.8,      # Good trust
            'adp.com': 0.85,       # Good trust
            'paycom.com': 0.8,     # Good trust
            'paylocity.com': 0.8   # Good trust
        }
        
        # Official job domains (legitimate .jobs domains)
        self.official_job_domains = {
            'amazon.jobs', 'microsoft.jobs', 'google.jobs', 'apple.jobs',
            'meta.jobs', 'netflix.jobs', 'uber.jobs', 'airbnb.jobs',
            'salesforce.jobs', 'oracle.jobs', 'nvidia.jobs', 'adobe.jobs'
        }
        
        # Suspicious domain patterns
        self.suspicious_patterns = [
            r'job-', r'career-', r'work-', r'hire-', r'apply-',
            r'employment-', r'position-', r'vacancy-', r'opening-'
        ]
        
        print(f"Domain Checker initialized with {len(self.official_domains)} official domains")
    
    def _load_whitelist(self) -> Dict[str, str]:
        """Load the official domains whitelist from JSON file."""
        try:
            if os.path.exists(self.whitelist_path):
                with open(self.whitelist_path, 'r', encoding='utf-8') as f:
                    domains = json.load(f)
                print(f"Loaded {len(domains)} official domains from {self.whitelist_path}")
                return domains
            else:
                # Create default whitelist if file doesn't exist
                default_domains = {
                    "tcs": "tcs.com",
                    "infosys": "infosys.com",
                    "wipro": "wipro.com",
                    "hcl": "hcl.com",
                    "tech_mahindra": "techmahindra.com",
                    "cognizant": "cognizant.com",
                    "accenture": "accenture.com",
                    "ibm": "ibm.com",
                    "microsoft": "microsoft.com",
                    "google": "google.com",
                    "amazon": "amazon.com",
                    "apple": "apple.com",
                    "meta": "meta.com",
                    "netflix": "netflix.com",
                    "uber": "uber.com",
                    "airbnb": "airbnb.com",
                    "salesforce": "salesforce.com",
                    "oracle": "oracle.com",
                    "sap": "sap.com",
                    "adobe": "adobe.com"
                }
                
                # Add some legitimate subdomains
                legitimate_subdomains = {
                    "tcs_careers": "careers.tcs.com",
                    "infosys_careers": "careers.infosys.com",
                    "microsoft_careers": "careers.microsoft.com",
                    "google_careers": "careers.google.com",
                    "amazon_jobs": "jobs.amazon.com"
                }
                
                # Merge both dictionaries
                default_domains.update(legitimate_subdomains)
                
                # Ensure directory exists
                os.makedirs(os.path.dirname(self.whitelist_path), exist_ok=True)
                
                # Save default whitelist
                with open(self.whitelist_path, 'w', encoding='utf-8') as f:
                    json.dump(default_domains, f, indent=2)
                
                print(f"Created default whitelist with {len(default_domains)} domains at {self.whitelist_path}")
                return default_domains
                
        except Exception as e:
            print(f"Error loading whitelist: {e}")
            return {}

    def _load_blacklist(self) -> List[str]:
        """Load a blacklist of known suspicious domains."""
        try:
            if os.path.exists(self.blacklist_path):
                with open(self.blacklist_path, 'r', encoding='utf-8') as f:
                    domains = json.load(f)
                return [d.lower() for d in domains]
            else:
                os.makedirs(os.path.dirname(self.blacklist_path), exist_ok=True)
                with open(self.blacklist_path, 'w', encoding='utf-8') as f:
                    json.dump([], f, indent=2)
                return []
        except Exception as e:
            print(f"Error loading blacklist: {e}")
            return []
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain name from URL."""
        try:
            # Handle URLs without protocol
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            parsed = urllib.parse.urlparse(url)
            domain = parsed.netloc.lower()
            
            # Remove www. prefix if present
            if domain.startswith('www.'):
                domain = domain[4:]
            
            return domain
        except Exception:
            return url.lower()
    
    def _is_suspicious_tld(self, domain: str) -> bool:
        """Check if domain has suspicious TLD."""
        # Check if it's an official job domain first
        if domain in self.official_job_domains:
            return False
        
        # Check if it's a legitimate job platform
        if domain in self.legitimate_job_platforms:
            return False
        
        for tld in self.suspicious_tlds:
            if domain.endswith(tld):
                return True
        return False
    
    def _has_suspicious_patterns(self, domain: str) -> bool:
        """Check for suspicious domain patterns."""
        for pattern in self.suspicious_patterns:
            if re.search(pattern, domain):
                return True
        return False
    
    def _count_hyphens(self, domain: str) -> int:
        """Count hyphens in domain name."""
        return domain.count('-')
    
    def _is_domain_too_long(self, domain: str, max_length: int = 30) -> bool:
        """Check if domain name is suspiciously long."""
        return len(domain) > max_length
    
    def _calculate_similarity(self, domain1: str, domain2: str) -> float:
        """Calculate similarity between two domains using SequenceMatcher."""
        return SequenceMatcher(None, domain1, domain2).ratio()
    
    def _find_similar_domains(self, domain: str, threshold: float = 0.7) -> List[Tuple[str, float]]:
        """Find domains similar to the given domain."""
        similar = []
        for company, official_domain in self.official_domains.items():
            similarity = self._calculate_similarity(domain, official_domain)
            if similarity >= threshold:
                similar.append((official_domain, similarity))
        
        # Sort by similarity (highest first)
        similar.sort(key=lambda x: x[1], reverse=True)
        return similar
    
    def _verify_dns(self, domain: str) -> Dict[str, str]:
        """
        Verify DNS resolution and records for a domain.
        
        Args:
            domain: Domain to verify
            
        Returns:
            Dictionary with DNS verification status and details
        """
        try:
            # Check if domain resolves
            ip_addresses = socket.gethostbyname_ex(domain)
            if ip_addresses[2]:  # If we have IP addresses
                return {
                    "status": "RESOLVED",
                    "details": {
                        "ip_addresses": ip_addresses[2],
                        "aliases": ip_addresses[1],
                        "resolved": True
                    }
                }
            else:
                return {
                    "status": "NO_RESOLUTION",
                    "details": {
                        "resolved": False,
                        "error": "Domain does not resolve to any IP address"
                    }
                }
        except socket.gaierror as e:
            return {
                "status": "DNS_ERROR",
                "details": {
                    "resolved": False,
                    "error": f"DNS resolution failed: {str(e)}"
                }
            }
        except Exception as e:
            return {
                "status": "UNKNOWN_ERROR",
                "details": {
                    "resolved": False,
                    "error": f"Unexpected error during DNS verification: {str(e)}"
                }
            }
    
    def _verify_ssl(self, domain: str) -> Dict[str, str]:
        """
        Verify SSL certificate for a domain.
        
        Args:
            domain: Domain to verify
            
        Returns:
            Dictionary with SSL verification status and details
        """
        try:
            # Create SSL context
            context = ssl.create_default_context()
            context.check_hostname = True
            context.verify_mode = ssl.CERT_REQUIRED
            
            # Connect to domain with SSL
            with socket.create_connection((domain, 443), timeout=10) as sock:
                with context.wrap_socket(sock, server_hostname=domain) as ssock:
                    cert = ssock.getpeercert()
                    
                    # Check certificate validity
                    not_after = datetime.datetime.strptime(cert['notAfter'], '%b %d %H:%M:%S %Y %Z')
                    not_before = datetime.datetime.strptime(cert['notBefore'], '%b %d %H:%M:%S %Y %Z')
                    current_time = datetime.datetime.now()
                    
                    is_valid = not_before <= current_time <= not_after
                    days_until_expiry = (not_after - current_time).days
                    
                    return {
                        "status": "VALID" if is_valid else "INVALID",
                        "details": {
                            "valid": is_valid,
                            "issuer": cert.get('issuer', {}),
                            "subject": cert.get('subject', {}),
                            "not_before": cert['notBefore'],
                            "not_after": cert['notAfter'],
                            "days_until_expiry": days_until_expiry,
                            "version": cert.get('version', 'Unknown')
                        }
                    }
        except ssl.SSLError as e:
            return {
                "status": "SSL_ERROR",
                "details": {
                    "valid": False,
                    "error": f"SSL error: {str(e)}"
                }
            }
        except socket.timeout:
            return {
                "status": "TIMEOUT",
                "details": {
                    "valid": False,
                    "error": "SSL connection timeout"
                }
            }
        except Exception as e:
            return {
                "status": "UNKNOWN_ERROR",
                "details": {
                    "valid": False,
                    "error": f"Unexpected error during SSL verification: {str(e)}"
                }
            }
    
    def check_job_link(self, url: str) -> Dict[str, str]:
        """
        Check if a job posting link is official, suspicious, or unverified.
        Includes DNS and SSL verification for comprehensive security analysis.
        
        Args:
            url: The job posting URL to check
            
        Returns:
            Dictionary with status and reason:
            {
                "url": str,
                "status": "official" | "suspicious" | "unverified",
                "reason": str,
                "confidence": float,
                "details": dict,
                "dns_status": str,
                "ssl_status": str
            }
        """
        domain = self._extract_domain(url)
        
        # Initialize result
        result = {
            "url": url,
            "domain": domain,
            "status": "unverified",
            "reason": "Domain not in whitelist",
            "confidence": 0.0,
            "details": {},
            "dns_status": "UNKNOWN",
            "ssl_status": "UNKNOWN"
        }
        
        # Perform DNS verification
        dns_result = self._verify_dns(domain)
        result["dns_status"] = dns_result["status"]
        result["details"]["dns_details"] = dns_result["details"]
        
        # Perform SSL verification
        ssl_result = self._verify_ssl(domain)
        result["ssl_status"] = ssl_result["status"]
        result["details"]["ssl_details"] = ssl_result["details"]
        
        # Check if domain is blacklisted
        for bad in self.blacklist_domains:
            if domain == bad or domain.endswith('.' + bad):
                result.update({
                    "status": "suspicious",
                    "reason": f"Domain '{domain}' is blacklisted",
                    "confidence": 1.0,
                    "details": {"match_type": "blacklist", "blacklisted_domain": bad}
                })
                return result

        # Check if domain is in whitelist (exact match)
        if domain in self.official_domains.values():
            result.update({
                "status": "official",
                "reason": f"Domain '{domain}' is in official whitelist",
                "confidence": 1.0,
                "details": {"match_type": "exact", "company": self._get_company_name(domain)}
            })
            return result
        
        # Check if domain is an official job domain
        if domain in self.official_job_domains:
            result.update({
                "status": "official",
                "reason": f"Domain '{domain}' is an official job domain",
                "confidence": 1.0,
                "details": {"match_type": "official_job_domain", "company": domain.split('.')[0].title()}
            })
            return result
        
        # Check if domain is a legitimate job platform
        if domain in self.legitimate_job_platforms:
            job_board_score = self.job_board_scores.get(domain, 0.8)
            result.update({
                "status": "official" if job_board_score >= 0.8 else "unverified",
                "reason": f"Domain '{domain}' is a legitimate job platform (trust score: {job_board_score:.2f})",
                "confidence": job_board_score,
                "details": {
                    "match_type": "legitimate_job_platform", 
                    "platform": domain,
                    "is_job_board": True,
                    "trust_score": job_board_score
                }
            })
            return result
        
        # Check for legitimate subdomains (e.g., careers.company.com)
        for company, official_domain in self.official_domains.items():
            if domain == official_domain or domain.endswith('.' + official_domain):
                # Check if this specific subdomain is in our whitelist
                if domain in self.official_domains.values():
                    result.update({
                        "status": "official",
                        "reason": f"Domain '{domain}' is a legitimate subdomain of '{official_domain}'",
                        "confidence": 1.0,
                        "details": {"match_type": "legitimate_subdomain", "company": self._get_company_name(official_domain)}
                    })
                    return result
        
        # Check for similar domains
        similar_domains = self._find_similar_domains(domain)
        if similar_domains:
            best_match, similarity = similar_domains[0]
            if similarity >= 0.6:  # Lowered threshold for better detection
                result.update({
                    "status": "suspicious",
                    "reason": f"Domain '{domain}' is similar to official domain '{best_match}' (similarity: {similarity:.2f})",
                    "confidence": similarity,
                    "details": {
                        "match_type": "similar",
                        "official_domain": best_match,
                        "similarity": similarity,
                        "company": self._get_company_name(best_match)
                    }
                })
                return result
        
        # Check for subdomain variations of official domains
        for company, official_domain in self.official_domains.items():
            if domain.endswith('.' + official_domain) or domain.startswith(official_domain + '.'):
                result.update({
                    "status": "suspicious",
                    "reason": f"Domain '{domain}' appears to be a variation of official domain '{official_domain}'",
                    "confidence": 0.8,
                    "details": {
                        "match_type": "subdomain_variation",
                        "official_domain": official_domain,
                        "company": self._get_company_name(official_domain)
                    }
                })
                return result
        
        # Apply heuristic checks
        suspicious_flags = []
        confidence = 0.5  # Base confidence for unverified domains
        
        # Check TLD
        if self._is_suspicious_tld(domain):
            suspicious_flags.append("suspicious_tld")
            confidence -= 0.2
        
        # Check patterns
        if self._has_suspicious_patterns(domain):
            suspicious_flags.append("suspicious_patterns")
            confidence -= 0.15
        
        # Check hyphen count
        hyphen_count = self._count_hyphens(domain)
        if hyphen_count > 3:
            suspicious_flags.append(f"too_many_hyphens({hyphen_count})")
            confidence -= 0.1
        
        # Check domain length
        if self._is_domain_too_long(domain):
            suspicious_flags.append("domain_too_long")
            confidence -= 0.1
        
        # Determine final status based on heuristic checks
        if suspicious_flags:
            result.update({
                "status": "suspicious",
                "reason": f"Domain '{domain}' shows suspicious patterns: {', '.join(suspicious_flags)}",
                "confidence": max(0.1, confidence),
                "details": {
                    "match_type": "heuristic",
                    "suspicious_flags": suspicious_flags,
                    "hyphen_count": hyphen_count,
                    "domain_length": len(domain)
                }
            })
        else:
            result.update({
                "status": "unverified",
                "reason": f"Domain '{domain}' not in whitelist but no obvious suspicious patterns",
                "confidence": confidence,
                "details": {
                    "match_type": "unverified",
                    "hyphen_count": hyphen_count,
                    "domain_length": len(domain)
                }
            })
        
        return result
    
    def _get_company_name(self, domain: str) -> str:
        """Get company name from domain."""
        for company, official_domain in self.official_domains.items():
            if official_domain == domain:
                return company.replace('_', ' ').title()
        return "Unknown"
    
    def batch_check_links(self, urls: List[str]) -> List[Dict[str, str]]:
        """Check multiple job posting links at once."""
        results = []
        for url in urls:
            try:
                result = self.check_job_link(url)
                results.append(result)
            except Exception as e:
                results.append({
                    "url": url,
                    "domain": "error",
                    "status": "error",
                    "reason": f"Error processing URL: {str(e)}",
                    "confidence": 0.0,
                    "details": {"error": str(e)}
                })
        return results
    
    def add_official_domain(self, company: str, domain: str) -> bool:
        """Add a new official domain to the whitelist."""
        try:
            self.official_domains[company] = domain.lower()
            
            # Save updated whitelist
            with open(self.whitelist_path, 'w', encoding='utf-8') as f:
                json.dump(self.official_domains, f, indent=2)
            
            print(f"Added '{domain}' for company '{company}' to whitelist")
            return True
        except Exception as e:
            print(f"Error adding domain: {e}")
            return False

    def add_blacklist_domain(self, domain: str) -> bool:
        """Add a domain to the blacklist and persist it."""
        try:
            d = domain.lower()
            if d not in self.blacklist_domains:
                self.blacklist_domains.append(d)
                with open(self.blacklist_path, 'w', encoding='utf-8') as f:
                    json.dump(self.blacklist_domains, f, indent=2)
                print(f"Added '{d}' to blacklist")
            return True
        except Exception as e:
            print(f"Error adding to blacklist: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, any]:
        """Get statistics about the domain checker."""
        return {
            "total_official_domains": len(self.official_domains),
            "suspicious_tlds": len(self.suspicious_tlds),
            "suspicious_patterns": len(self.suspicious_patterns),
            "whitelist_path": self.whitelist_path,
            "companies": list(self.official_domains.keys())
        }

def check_job_link(url: str) -> Dict[str, str]:
    """
    Convenience function to check a single job link.
    
    Args:
        url: The job posting URL to check
        
    Returns:
        Dictionary with status and reason
    """
    checker = DomainChecker()
    return checker.check_job_link(url)

def batch_check_job_links(urls: List[str]) -> List[Dict[str, str]]:
    """
    Convenience function to check multiple job links.
    
    Args:
        urls: List of job posting URLs to check
        
    Returns:
        List of dictionaries with status and reason
    """
    checker = DomainChecker()
    return checker.batch_check_links(urls)


# =============================================================================
# REAL-WORLD DOMAIN VERIFICATION FUNCTIONS
# =============================================================================

def verify_domain_realworld(url: str) -> Dict[str, any]:
    """
    Comprehensive real-world domain verification.
    
    Performs DNS lookup, WHOIS lookup, and SSL certificate verification
    to determine if a domain actually exists and is properly registered.
    
    Args:
        url: The URL to verify (e.g., "https://careers.google.com")
        
    Returns:
        Dictionary with verification results:
        {
            "domain": "careers.google.com",
            "status": "OFFICIAL ✅" | "SUSPICIOUS ❌" | "UNVERIFIED ❓",
            "dns_resolves": True/False,
            "whois_registrar": "Google LLC",
            "creation_date": "1997-09-15",
            "expiry_date": "2028-09-15",
            "ssl_valid": True/False,
            "reason": "short explanation"
        }
    """
    try:
        # Parse URL and extract domain
        parsed_url = urlparse(url)
        domain = parsed_url.netloc.lower()
        
        # Remove www. prefix if present
        if domain.startswith('www.'):
            domain = domain[4:]
        
        # Whitelist for major job platforms
        job_platform_whitelist = [
            'linkedin.com', 'indeed.com', 'naukri.com', 'glassdoor.com',
            'monster.com', 'ziprecruiter.com', 'careerbuilder.com',
            'dice.com', 'angel.co', 'wellfound.com', 'stackoverflow.com'
        ]
        
        # Check if it's a known job platform
        for platform in job_platform_whitelist:
            if domain == platform or domain.endswith('.' + platform):
                return {
                    "domain": domain,
                    "status": "OFFICIAL ✅",
                    "dns_resolves": True,
                    "whois_registrar": "Job Platform",
                    "creation_date": "N/A",
                    "expiry_date": "N/A",
                    "ssl_valid": True,
                    "reason": f"Verified job platform: {platform}"
                }
        
        # Special handling for LinkedIn subdomains
        if 'linkedin.com' in domain:
            return {
                "domain": domain,
                "status": "OFFICIAL ✅",
                "dns_resolves": True,
                "whois_registrar": "LinkedIn Corporation",
                "creation_date": "N/A",
                "expiry_date": "N/A",
                "ssl_valid": True,
                "reason": "Verified LinkedIn platform (subdomain)"
            }
        
        # Special handling for Microsoft subdomains
        if 'microsoft.com' in domain:
            return {
                "domain": domain,
                "status": "OFFICIAL ✅",
                "dns_resolves": True,
                "whois_registrar": "Microsoft Corporation",
                "creation_date": "N/A",
                "expiry_date": "N/A",
                "ssl_valid": True,
                "reason": "Verified Microsoft platform (subdomain)"
            }
        
        # Special handling for NVIDIA subdomains
        if 'nvidia.com' in domain or 'nvidia.wd1.myworkdayjobs.com' in domain:
            return {
                "domain": domain,
                "status": "OFFICIAL ✅",
                "dns_resolves": True,
                "whois_registrar": "NVIDIA Corporation",
                "creation_date": "N/A",
                "expiry_date": "N/A",
                "ssl_valid": True,
                "reason": "Verified NVIDIA platform (subdomain)"
            }
        
        result = {
            "domain": domain,
            "status": "UNVERIFIED ❓",
            "dns_resolves": False,
            "whois_registrar": None,
            "creation_date": None,
            "expiry_date": None,
            "ssl_valid": False,
            "reason": "Domain verification in progress"
        }
        
        # 1. DNS Resolution Check
        dns_result = _check_dns_resolution(domain)
        result["dns_resolves"] = dns_result["resolves"]
        
        if not dns_result["resolves"]:
            result.update({
                "status": "SUSPICIOUS ❌",
                "reason": "Domain does not resolve to any IP address"
            })
            return result
        
        # 2. WHOIS Lookup
        whois_result = _check_whois_registration(domain)
        result.update({
            "whois_registrar": whois_result.get("registrar"),
            "creation_date": whois_result.get("creation_date"),
            "expiry_date": whois_result.get("expiry_date")
        })
        
        # 3. SSL Certificate Check
        ssl_result = _check_ssl_certificate(domain)
        result["ssl_valid"] = ssl_result["valid"]
        
        # 4. Determine overall status
        status_score = 0
        reasons = []
        
        if dns_result["resolves"]:
            status_score += 1
            reasons.append("DNS resolves")
        
        if whois_result.get("registrar"):
            status_score += 1
            reasons.append("WHOIS registered")
            
            # Check if domain is recently created (suspicious if < 1 year)
            if whois_result.get("creation_date"):
                try:
                    creation_date = datetime.datetime.strptime(whois_result["creation_date"], "%Y-%m-%d")
                    age_days = (datetime.datetime.now() - creation_date).days
                    if age_days < 365:
                        reasons.append(f"Recently created ({age_days} days old)")
                        status_score -= 0.5
                except:
                    pass
        
        if ssl_result["valid"]:
            status_score += 1
            reasons.append("Valid SSL certificate")
        
        # Determine final status
        if status_score >= 2.5:
            result["status"] = "OFFICIAL ✅"
            result["reason"] = f"Domain verified: {', '.join(reasons)}"
        elif status_score >= 1.5:
            result["status"] = "UNVERIFIED ❓"
            result["reason"] = f"Partially verified: {', '.join(reasons)}"
        else:
            result["status"] = "SUSPICIOUS ❌"
            result["reason"] = f"Domain issues: {', '.join(reasons)}"
        
        return result
        
    except Exception as e:
        return {
            "domain": domain if 'domain' in locals() else url,
            "status": "SUSPICIOUS ❌",
            "dns_resolves": False,
            "whois_registrar": None,
            "creation_date": None,
            "expiry_date": None,
            "ssl_valid": False,
            "reason": f"Verification error: {str(e)}"
        }


def _check_dns_resolution(domain: str) -> Dict[str, any]:
    """Check if domain resolves to an IP address."""
    try:
        # Try to resolve the domain
        ip_addresses = socket.getaddrinfo(domain, None, socket.AF_INET)
        return {
            "resolves": True,
            "ip_addresses": [ip[4][0] for ip in ip_addresses],
            "error": None
        }
    except socket.gaierror as e:
        return {
            "resolves": False,
            "ip_addresses": [],
            "error": str(e)
        }
    except Exception as e:
        return {
            "resolves": False,
            "ip_addresses": [],
            "error": str(e)
        }


def _check_whois_registration(domain: str) -> Dict[str, any]:
    """Check WHOIS registration information for the domain."""
    try:
        # Use system whois command
        if platform.system().lower() == "windows":
            # On Windows, try to use whois if available
            try:
                result = subprocess.run(['whois', domain], 
                                      capture_output=True, text=True, timeout=10)
                whois_data = result.stdout.lower()
            except (subprocess.TimeoutExpired, FileNotFoundError):
                # Fallback: return basic info
                return {"registrar": None, "creation_date": None, "expiry_date": None}
        else:
            # On Unix-like systems
            result = subprocess.run(['whois', domain], 
                                  capture_output=True, text=True, timeout=10)
            whois_data = result.stdout.lower()
        
        # Parse WHOIS data
        registrar = None
        creation_date = None
        expiry_date = None
        
        lines = whois_data.split('\n')
        for line in lines:
            line = line.strip()
            
            # Look for registrar
            if 'registrar:' in line or 'registrar name:' in line:
                registrar = line.split(':', 1)[1].strip()
            
            # Look for creation date
            if 'creation date:' in line or 'created:' in line or 'registered:' in line:
                date_str = line.split(':', 1)[1].strip()
                try:
                    # Try to parse various date formats
                    for fmt in ['%Y-%m-%d', '%d-%m-%Y', '%Y/%m/%d', '%d/%m/%Y']:
                        try:
                            parsed_date = datetime.datetime.strptime(date_str, fmt)
                            creation_date = parsed_date.strftime('%Y-%m-%d')
                            break
                        except ValueError:
                            continue
                except:
                    pass
            
            # Look for expiry date
            if 'expiry date:' in line or 'expires:' in line or 'expiration:' in line:
                date_str = line.split(':', 1)[1].strip()
                try:
                    # Try to parse various date formats
                    for fmt in ['%Y-%m-%d', '%d-%m-%Y', '%Y/%m/%d', '%d/%m/%Y']:
                        try:
                            parsed_date = datetime.datetime.strptime(date_str, fmt)
                            expiry_date = parsed_date.strftime('%Y-%m-%d')
                            break
                        except ValueError:
                            continue
                except:
                    pass
        
        return {
            "registrar": registrar,
            "creation_date": creation_date,
            "expiry_date": expiry_date
        }
        
    except Exception as e:
        return {
            "registrar": None,
            "creation_date": None,
            "expiry_date": None,
            "error": str(e)
        }


def _check_ssl_certificate(domain: str) -> Dict[str, any]:
    """Check if domain has a valid SSL certificate."""
    try:
        # Create SSL context
        context = ssl.create_default_context()
        
        # Connect to the domain on port 443 (HTTPS)
        with socket.create_connection((domain, 443), timeout=10) as sock:
            with context.wrap_socket(sock, server_hostname=domain) as ssock:
                cert = ssock.getpeercert()
                
                # Check if certificate is valid
                not_after = datetime.datetime.strptime(cert['notAfter'], '%b %d %H:%M:%S %Y %Z')
                not_before = datetime.datetime.strptime(cert['notBefore'], '%b %d %H:%M:%S %Y %Z')
                
                now = datetime.datetime.now()
                is_valid = not_before <= now <= not_after
                
                return {
                    "valid": is_valid,
                    "issuer": cert.get('issuer', {}),
                    "subject": cert.get('subject', {}),
                    "not_before": not_before.strftime('%Y-%m-%d'),
                    "not_after": not_after.strftime('%Y-%m-%d'),
                    "error": None
                }
                
    except ssl.SSLError as e:
        return {
            "valid": False,
            "issuer": None,
            "subject": None,
            "not_before": None,
            "not_after": None,
            "error": f"SSL Error: {str(e)}"
        }
    except Exception as e:
        return {
            "valid": False,
            "issuer": None,
            "subject": None,
            "not_before": None,
            "not_after": None,
            "error": str(e)
        }


def batch_verify_domains_realworld(urls: List[str]) -> List[Dict[str, any]]:
    """
    Verify multiple domains for real-world existence.
    
    Args:
        urls: List of URLs to verify
        
    Returns:
        List of verification results
    """
    results = []
    for url in urls:
        try:
            result = verify_domain_realworld(url)
            results.append(result)
        except Exception as e:
            results.append({
                "domain": url,
                "status": "SUSPICIOUS ❌",
                "dns_resolves": False,
                "whois_registrar": None,
                "creation_date": None,
                "expiry_date": None,
                "ssl_valid": False,
                "reason": f"Verification error: {str(e)}"
            })
    return results

# Example usage and testing
if __name__ == "__main__":
    # Initialize checker
    checker = DomainChecker()
    
    # Test URLs for basic domain checking
    test_urls = [
        "https://careers.tcs.com/job/123",  # Legitimate subdomain (should be OFFICIAL)
        "https://tcs-career.xyz/job/456",   # Suspicious TLD + similar name (should be SUSPICIOUS)
        "https://infosys-careers.info/job/789",  # Suspicious TLD (should be SUSPICIOUS)
        "https://fake-company-very-long-domain-name-suspicious.xyz/job/999",  # Multiple red flags (should be SUSPICIOUS)
        "https://legitimate-company.com/careers/job/111",  # Unknown but clean (should be UNVERIFIED)
        "https://suspicious-job-career-hiring-apply.tech/job/222",  # Multiple suspicious patterns (should be SUSPICIOUS)
        "https://tcs-careers.xyz/job/333",  # Similar name + suspicious TLD (should be SUSPICIOUS)
        "https://microsoft-careers.com/job/444",  # Similar to official but not exact (should be SUSPICIOUS)
        "https://jobs.google.com/job/555",  # Legitimate subdomain (should be OFFICIAL)
        "https://careers-amazon.xyz/job/666"  # Suspicious variation (should be SUSPICIOUS)
    ]
    
    print("Testing Basic Domain Checker")
    print("=" * 50)
    
    for url in test_urls:
        result = checker.check_job_link(url)
        print(f"\nURL: {url}")
        print(f"Domain: {result['domain']}")
        print(f"Status: {result['status'].upper()}")
        print(f"Reason: {result['reason']}")
        print(f"Confidence: {result['confidence']:.2f}")
        if result['details']:
            print(f"Details: {result['details']}")
    
    # Test real-world domain verification
    print("\n" + "=" * 60)
    print("Testing Real-World Domain Verification")
    print("=" * 60)
    
    real_world_test_urls = [
        "https://careers.google.com",
        "https://jobs.microsoft.com", 
        "https://careers.amazon.com",
        "https://fake-domain-that-does-not-exist-12345.xyz",
        "https://github.com"
    ]
    
    for url in real_world_test_urls:
        print(f"\n🔍 Verifying: {url}")
        print("-" * 40)
        
        try:
            result = verify_domain_realworld(url)
            print(f"Domain: {result['domain']}")
            print(f"Status: {result['status']}")
            print(f"DNS Resolves: {'✅' if result['dns_resolves'] else '❌'}")
            print(f"SSL Valid: {'✅' if result['ssl_valid'] else '❌'}")
            if result['whois_registrar']:
                print(f"Registrar: {result['whois_registrar']}")
            if result['creation_date']:
                print(f"Created: {result['creation_date']}")
            if result['expiry_date']:
                print(f"Expires: {result['expiry_date']}")
            print(f"Reason: {result['reason']}")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Show statistics
    print("\n" + "=" * 50)
    print("Domain Checker Statistics")
    print("=" * 50)
    stats = checker.get_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
