"""
LinkedIn Company Checker Module

A self-contained module for verifying company existence across multiple platforms
using Google site-specific search. Designed for integration with ML fraud detection pipelines.

Features:
- Single company verification (backward compatible)
- Multi-company, multi-platform verification
- Confidence scoring for ML feature generation
- Rate limiting to avoid being blocked
- Structured output for ML pipeline integration

Author: AI Assistant
Date: 2024
"""

import requests
from bs4 import BeautifulSoup
import time
import re
from typing import List, Dict, Union, Optional
import urllib.parse
from urllib.parse import quote_plus
from difflib import SequenceMatcher
import json


class LinkedInCompanyChecker:
    """
    A class to check company existence across multiple platforms using Google search.
    Designed for ML fraud detection feature generation.
    """
    
    def __init__(self, delay_range: tuple = (3, 7)):
        """
        Initialize the checker with configurable delay between requests.
        
        Args:
            delay_range: Tuple of (min_delay, max_delay) in seconds
        """
        self.delay_range = delay_range
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # Simple in-memory cache for verification results
        self.verification_cache = {}
        self.cache_expiry = 3600  # Cache results for 1 hour
        
        # Load company aliases and alternative names
        self.company_aliases = self._load_company_aliases()
        
        # Load legitimate job platforms
        self.legitimate_platforms = self._load_legitimate_platforms()
        
        # Job title synonyms and variations
        self.job_title_synonyms = self._load_job_title_synonyms()
    
    def _load_company_aliases(self) -> Dict[str, List[str]]:
        """Load company aliases and alternative naming conventions."""
        return {
            "walmart": ["walmart global tech", "walmart global tech india", "walmart labs", "walmart inc", "walmart stores"],
            "microsoft": ["microsoft corporation", "microsoft inc", "msft", "microsoft research", "microsoft research labs"],
            "google": ["google llc", "alphabet", "google inc", "google research", "google research labs"],
            "amazon": ["amazon.com", "amazon inc", "amazon web services", "aws"],
            "apple": ["apple inc", "apple computer", "apple corp"],
            "meta": ["facebook", "meta platforms", "facebook inc"],
            "netflix": ["netflix inc", "netflix streaming"],
            "uber": ["uber technologies", "uber inc"],
            "airbnb": ["airbnb inc", "airbnb"],
            "salesforce": ["salesforce.com", "salesforce inc"],
            "oracle": ["oracle corporation", "oracle inc"],
            "nvidia": ["nvidia corporation", "nvidia inc"],
            "adobe": ["adobe inc", "adobe systems"],
            "intel": ["intel corporation", "intel inc"],
            "ibm": ["international business machines", "ibm corporation"],
            "cisco": ["cisco systems", "cisco inc"],
            "dell": ["dell technologies", "dell inc"],
            "hp": ["hewlett packard", "hp inc", "hewlett-packard"],
            "vmware": ["vmware inc", "vmware corporation"],
            "red hat": ["redhat", "red hat inc"],
            "sap": ["sap se", "sap inc"],
            "accenture": ["accenture plc", "accenture inc"],
            "tcs": ["tata consultancy services", "tcs limited"],
            "infosys": ["infosys limited", "infosys technologies"],
            "wipro": ["wipro limited", "wipro technologies"],
            "cognizant": ["cognizant technology solutions", "cognizant inc"],
            "capgemini": ["capgemini se", "capgemini inc"],
            "deloitte": ["deloitte touche tohmatsu", "deloitte consulting"],
            "pwc": ["pricewaterhousecoopers", "pwc llp"],
            "ey": ["ernst & young", "ey llp"],
            "kpmg": ["kpmg llp", "kpmg international"],
            "unilever": ["unilever plc", "unilever inc", "unilever india", "unilever global", "unilever limited", "unilever private limited", "unilever india private limited"]
        }
    
    def _load_legitimate_platforms(self) -> List[str]:
        """Load list of legitimate job platforms."""
        return [
            "linkedin.com", "indeed.com", "naukri.com", "glassdoor.com",
            "monster.com", "ziprecruiter.com", "careerbuilder.com",
            "simplyhired.com", "dice.com", "angel.co", "wellfound.com",
            "instahyre.com", "shine.com", "timesjobs.com", "quikr.com",
            "jobs.lever.co", "greenhouse.io", "workday.com", "bamboohr.com",
            "smartrecruiters.com", "jobvite.com", "icims.com", "taleo.net",
            "workday.com", "adp.com", "paycom.com", "paylocity.com"
        ]
    
    def _load_job_title_synonyms(self) -> Dict[str, List[str]]:
        """Load job title synonyms and variations."""
        return {
            "software engineer": ["software developer", "software dev", "sde", "software development engineer", "programmer", "coder"],
            "data analyst": ["data scientist", "business analyst", "data engineer", "analytics engineer", "research analyst"],
            "senior engineer": ["senior software engineer", "senior developer", "lead engineer", "principal engineer", "staff engineer"],
            "product manager": ["product owner", "product lead", "product director", "pm"],
            "project manager": ["project lead", "program manager", "delivery manager", "scrum master"],
            "devops engineer": ["devops developer", "platform engineer", "site reliability engineer", "sre"],
            "full stack developer": ["full stack engineer", "fullstack developer", "web developer", "frontend developer", "backend developer"],
            "machine learning engineer": ["ml engineer", "ai engineer", "data scientist", "research engineer"],
            "cloud engineer": ["cloud architect", "cloud developer", "aws engineer", "azure engineer", "gcp engineer"],
            "qa engineer": ["quality assurance engineer", "test engineer", "qa tester", "automation engineer"],
            "ui/ux designer": ["user interface designer", "user experience designer", "product designer", "interaction designer"],
            "business analyst": ["business intelligence analyst", "data analyst", "systems analyst", "functional analyst"],
            "sales engineer": ["sales representative", "account executive", "business development", "sales manager"],
            "marketing manager": ["digital marketing manager", "growth manager", "brand manager", "content manager"],
            "hr manager": ["human resources manager", "talent acquisition", "recruiter", "people operations"],
            "senior data scientist": ["data scientist", "senior data analyst", "lead data scientist", "principal data scientist", "staff data scientist", "data science manager", "senior ml engineer"]
        }
    
    def _get_company_aliases(self, company_name: str) -> List[str]:
        """Get all possible aliases for a company name."""
        company_lower = company_name.lower().strip()
        aliases = [company_name]  # Include original name
        
        # Check for exact matches in aliases
        for main_name, alias_list in self.company_aliases.items():
            if main_name in company_lower or any(alias in company_lower for alias in alias_list):
                aliases.extend(alias_list)
                aliases.append(main_name.title())
        
        # Add common variations
        aliases.extend([
            company_name.replace(" Inc", "").replace(" Inc.", ""),
            company_name.replace(" Corp", "").replace(" Corp.", ""),
            company_name.replace(" Ltd", "").replace(" Ltd.", ""),
            company_name.replace(" LLC", "").replace(" L.L.C.", ""),
            company_name.replace(" Global", ""),
            company_name.replace(" Technologies", ""),
            company_name.replace(" Technology", ""),
            company_name.replace(" Systems", ""),
            company_name.replace(" Solutions", ""),
            company_name.replace(" Services", ""),
            company_name.replace(" India", ""),
            company_name.replace(" International", ""),
            company_name.replace(" Worldwide", "")
        ])
        
        # Remove duplicates and empty strings
        return list(set([alias.strip() for alias in aliases if alias.strip()]))
    
    def _get_job_title_variations(self, job_title: str) -> List[str]:
        """Get all possible variations of a job title."""
        job_lower = job_title.lower().strip()
        variations = [job_title]  # Include original title
        
        # Check for exact matches in synonyms
        for main_title, synonym_list in self.job_title_synonyms.items():
            if main_title in job_lower or any(synonym in job_lower for synonym in synonym_list):
                variations.extend(synonym_list)
                variations.append(main_title.title())
        
        # Add common variations
        variations.extend([
            job_title.replace("Senior ", "").replace("Sr. ", ""),
            job_title.replace("Junior ", "").replace("Jr. ", ""),
            job_title.replace("Lead ", "").replace("Principal ", ""),
            job_title.replace("Staff ", "").replace("Principal ", ""),
            job_title.replace("Manager", "").replace("Director", ""),
            job_title.replace("Engineer", "Developer"),
            job_title.replace("Developer", "Engineer"),
            job_title.replace("Analyst", "Specialist"),
            job_title.replace("Specialist", "Analyst")
        ])
        
        # Remove duplicates and empty strings
        return list(set([var.strip() for var in variations if var.strip()]))
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two strings."""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
    
    def _is_legitimate_platform(self, url: str) -> bool:
        """Check if a URL belongs to a legitimate job platform."""
        for platform in self.legitimate_platforms:
            if platform in url.lower():
                return True
        return False
    
    def _make_search_request(self, query: str) -> Optional[BeautifulSoup]:
        """
        Make a Google search request and return parsed HTML.
        
        Args:
            query: The search query string
            
        Returns:
            BeautifulSoup object or None if request fails
        """
        # Check cache first
        cache_key = query
        current_time = time.time()
        
        if cache_key in self.verification_cache:
            cached_result, timestamp = self.verification_cache[cache_key]
            if current_time - timestamp < self.cache_expiry:
                print(f"Using cached result for query: {query}")
                return cached_result
        
        try:
            # Construct Google search URL
            search_url = f"https://www.google.com/search?q={quote_plus(query)}"
            
            response = self.session.get(search_url, timeout=10)
            response.raise_for_status()
            
            result = BeautifulSoup(response.content, 'html.parser')
            
            # Cache the result
            self.verification_cache[cache_key] = (result, current_time)
            
            return result
            
        except Exception as e:
            print(f"Error making search request for '{query}': {e}")
            return None
    
    def _check_company_exists(self, company_name: str, platform: str) -> bool:
        """
        Check if a company exists on a specific platform using Google site search with fuzzy matching.
        
        Args:
            company_name: Name of the company to search for
            platform: Platform to search (e.g., "linkedin.com/company")
            
        Returns:
            True if company exists on platform, False otherwise
        """
        # Get all possible aliases for the company
        company_aliases = self._get_company_aliases(company_name)
        
        # Try each alias until we find a match
        for alias in company_aliases[:5]:  # Limit to first 5 aliases to avoid too many requests
            # Construct site-specific search query
            query = f"site:{platform} \"{alias}\""
            
            soup = self._make_search_request(query)
            if not soup:
                continue
            
            # Look for "did not match any documents" or similar indicators
            no_results_indicators = [
                "did not match any documents",
                "no results found",
                "your search did not match",
                "no pages found"
            ]
            
            page_text = soup.get_text().lower()
            
            # Check if any no-results indicators are present
            has_no_results = any(indicator in page_text for indicator in no_results_indicators)
            if has_no_results:
                continue
            
            # Look for actual search results
            results = soup.find_all('div', class_=re.compile(r'g|result'))
            
            # If we have results divs, company likely exists
            if results and len(results) > 0:
                return True
            
            # Additional check: look for company name variations in the page
            for check_alias in company_aliases:
                if self._calculate_similarity(check_alias, page_text) > 0.6:
                    return True
            
            # Check if original company name appears in the page
            if company_name.lower() in page_text:
                return True
                
        return False
    
    def _calculate_confidence_score(self, platform_results: Dict[str, bool]) -> float:
        """
        Calculate confidence score based on platform presence.
        
        Args:
            platform_results: Dictionary of platform -> exists (bool)
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        if not platform_results:
            return 0.0
        
        # Count platforms where company exists
        existing_platforms = sum(1 for exists in platform_results.values() if exists)
        total_platforms = len(platform_results)
        
        return existing_platforms / total_platforms
    
    def _add_delay(self):
        """Add random delay between requests to avoid being blocked."""
        import random
        delay = random.uniform(self.delay_range[0], self.delay_range[1])
        time.sleep(delay)

    def _check_job_title_exists(self, soup: BeautifulSoup, company: str, job_title: str) -> bool:
        """
        Check if a specific job title exists for a company in the search results using fuzzy matching.
        
        Args:
            soup: BeautifulSoup object of the search results page
            company: Company name
            job_title: Job title to search for
            
        Returns:
            True if job title is found for the company, False otherwise
        """
        try:
            # Get all possible variations of the job title
            job_title_variations = self._get_job_title_variations(job_title)
            
            # Get company aliases
            company_aliases = self._get_company_aliases(company)
            
            # Look for job listings or company pages
            job_elements = soup.find_all(['div', 'article', 'li'], class_=re.compile(r'job|listing|result|card'))
            
            # Also check general text content
            page_text = soup.get_text().lower()
            
            # Check each job title variation with each company alias
            for job_var in job_title_variations[:3]:  # Limit to first 3 variations
                for company_alias in company_aliases[:3]:  # Limit to first 3 aliases
                    company_lower = company_alias.lower()
                    job_title_lower = job_var.lower()
                    
                    # Check if both company and job title appear together
                    if company_lower in page_text and job_title_lower in page_text:
                        # Additional validation: check if they appear close to each other
                        text_parts = page_text.split()
                        company_indices = [i for i, word in enumerate(text_parts) if company_lower in word]
                        job_title_indices = [i for i, word in enumerate(text_parts) if job_title_lower in word]
                        
                        # Check if company and job title appear within 50 words of each other
                        for c_idx in company_indices:
                            for j_idx in job_title_indices:
                                if abs(c_idx - j_idx) <= 50:
                                    return True
                    
                    # Check specific job elements
                    for element in job_elements:
                        element_text = element.get_text().lower()
                        if company_lower in element_text and job_title_lower in element_text:
                            return True
                    
                    # Use fuzzy matching for more flexible matching
                    if (self._calculate_similarity(company_alias, page_text) > 0.7 and 
                        self._calculate_similarity(job_var, page_text) > 0.7):
                        return True
            
            return False
            
        except Exception as e:
            print(f"Error checking job title existence: {e}")
            return False


def check_linkedin_company(company_name: str) -> bool:
    """
    Check if a company exists on LinkedIn (backward compatibility function).
    
    Args:
        company_name: Name of the company to check
        
    Returns:
        True if company exists on LinkedIn, False otherwise
    """
    checker = LinkedInCompanyChecker()
    return checker._check_company_exists(company_name, "linkedin.com/company")


def check_companies_on_platforms(companies: List[str], platforms: List[str]) -> Dict[str, Dict[str, Union[bool, float]]]:
    """
    Check multiple companies across multiple platforms and return structured results.
    
    Args:
        companies: List of company names to check
        platforms: List of platforms to check (e.g., ["linkedin.com/company", "indeed.com"])
        
    Returns:
        Dictionary with company results and confidence scores
    """
    checker = LinkedInCompanyChecker()
    results = {}
    
    print(f"Checking {len(companies)} companies across {len(platforms)} platforms...")
    print("=" * 60)
    
    for i, company in enumerate(companies, 1):
        print(f"\n[{i}/{len(companies)}] Checking: {company}")
        print("-" * 40)
        
        company_results = {}
        
        for platform in platforms:
            print(f"  Checking {platform}...", end=" ")
            
            exists = checker._check_company_exists(company, platform)
            company_results[platform] = exists
            
            status = "✓ FOUND" if exists else "✗ NOT FOUND"
            print(status)
            
            # Add delay between requests
            checker._add_delay()
        
        # Calculate confidence score
        confidence_score = checker._calculate_confidence_score(company_results)
        company_results["confidence_score"] = confidence_score
        
        results[company] = company_results
        
        print(f"  Confidence Score: {confidence_score:.2f}")
    
    return results


def check_job_titles_for_company(company: str, job_title: str, platforms: List[str]) -> Dict[str, Union[bool, float, str]]:
    """
    Check if a company has posted jobs with a specific job title across platforms using fuzzy matching.
    
    Args:
        company: Company name to check
        job_title: Job title to search for
        platforms: List of platforms to check
        
    Returns:
        Dictionary with verification results
    """
    checker = LinkedInCompanyChecker()
    
    print(f"Checking job title '{job_title}' for company '{company}'...")
    print("=" * 60)
    
    job_results = {}
    total_platforms = len(platforms)
    found_platforms = 0
    
    # Get company aliases and job title variations for better matching
    company_aliases = checker._get_company_aliases(company)
    job_title_variations = checker._get_job_title_variations(job_title)
    
    print(f"  Using {len(company_aliases)} company aliases and {len(job_title_variations)} job title variations")
    
    for platform in platforms:
        try:
            # Try multiple search queries with different combinations
            search_queries = []
            
            # Primary search with original names
            search_queries.append(f"site:{platform} \"{company}\" \"{job_title}\"")
            
            # Try with company aliases
            for alias in company_aliases[:2]:  # Limit to first 2 aliases
                search_queries.append(f"site:{platform} \"{alias}\" \"{job_title}\"")
            
            # Try with job title variations
            for job_var in job_title_variations[:2]:  # Limit to first 2 variations
                search_queries.append(f"site:{platform} \"{company}\" \"{job_var}\"")
            
            found_on_platform = False
            
            for search_query in search_queries:
                print(f"  Checking {platform}...", end=" ")
                
                # Make search request
                soup = checker._make_search_request(search_query)
                
                if soup:
                    # Check if job title exists for this company on this platform
                    exists = checker._check_job_title_exists(soup, company, job_title)
                    
                    if exists:
                        found_on_platform = True
                        break
                
                # Add small delay between queries
                checker._add_delay()
            
            job_results[platform] = found_on_platform
            
            if found_on_platform:
                found_platforms += 1
                print("✓ FOUND")
            else:
                print("✗ NOT FOUND")
                
        except Exception as e:
            print(f"Error making search request: {e}")
            job_results[platform] = False
            print("✗ NOT FOUND")
        
        # Add delay between platforms
        if platform != platforms[-1]:  # Don't delay after the last platform
            checker._add_delay()
    
    # Calculate confidence score
    confidence_score = found_platforms / total_platforms if total_platforms > 0 else 0.0
    
    # Determine verification status with more lenient thresholds
    if confidence_score >= 0.5:  # Lowered from 0.75
        verification_status = "VERIFIED"
    elif confidence_score >= 0.25:
        verification_status = "PARTIAL"
    else:
        verification_status = "NOT_FOUND"
    
    result = {
        'company': company,
        'job_title': job_title,
        'verification_status': verification_status,
        'confidence_score': confidence_score,
        'platforms_found': found_platforms,
        'total_platforms': total_platforms,
        'verification_results': job_results.copy()
    }
    
    print(f"  Confidence Score: {confidence_score:.2f}")
    print(f"  Status: {verification_status}")
    print()
    
    return result


def generate_ml_features(verification_results: Dict[str, Dict[str, Union[bool, float]]]) -> Dict[str, Dict[str, Union[int, float]]]:
    """
    Convert verification results into ML-ready features.
    
    Args:
        verification_results: Results from check_companies_on_platforms()
        
    Returns:
        Dictionary with ML-ready features for each company
    """
    ml_features = {}
    
    for company, results in verification_results.items():
        features = {}
        
        # Binary features for each platform
        for platform, exists in results.items():
            if platform != "confidence_score":
                # Convert platform name to valid feature name
                feature_name = platform.replace(".", "_").replace("/", "_")
                features[f"exists_on_{feature_name}"] = 1 if exists else 0
        
        # Numeric features
        features["confidence_score"] = results.get("confidence_score", 0.0)
        
        # Count of platforms where company exists
        platform_count = sum(1 for platform, exists in results.items() 
                            if platform != "confidence_score" and exists)
        features["platforms_found_count"] = platform_count
        
        # Total platforms checked
        total_platforms = len([k for k in results.keys() if k != "confidence_score"])
        features["platforms_checked_count"] = total_platforms
        
        # Platform presence ratio
        features["platform_presence_ratio"] = platform_count / total_platforms if total_platforms > 0 else 0.0
        
        ml_features[company] = features
    
    return ml_features


def print_ml_features(ml_features: Dict[str, Dict[str, Union[int, float]]]):
    """
    Print ML features in a readable format.
    
    Args:
        ml_features: ML features from generate_ml_features()
    """
    print("\n" + "=" * 80)
    print("ML FEATURES FOR FRAUD DETECTION")
    print("=" * 80)
    
    for company, features in ml_features.items():
        print(f"\n{company}:")
        print("-" * 30)
        
        # Binary features
        binary_features = {k: v for k, v in features.items() if k.startswith("exists_on_")}
        for feature, value in binary_features.items():
            platform = feature.replace("exists_on_", "").replace("_", ".")
            print(f"  {platform}: {value}")
        
        # Numeric features
        print(f"  Confidence Score: {features['confidence_score']:.3f}")
        print(f"  Platforms Found: {features['platforms_found_count']}")
        print(f"  Platforms Checked: {features['platforms_checked_count']}")
        print(f"  Presence Ratio: {features['platform_presence_ratio']:.3f}")


if __name__ == "__main__":
    """
    Example usage and testing of the LinkedIn Company Checker.
    """
    print("LinkedIn Company Checker - ML Feature Generator")
    print("=" * 50)
    
    # Example companies to check
    sample_companies = [
        "OpenAI",
        "Google", 
        "Microsoft",
        "FakeCompany12345",  # This should not exist
        "Apple Inc"
    ]
    
    # Platforms to check
    platforms = [
        "linkedin.com/company",
        "indeed.com",
        "naukri.com",
        "glassdoor.com"
    ]
    
    print(f"\nTesting with {len(sample_companies)} companies across {len(platforms)} platforms...")
    
    # Perform verification
    results = check_companies_on_platforms(sample_companies, platforms)
    
    # Generate ML features
    ml_features = generate_ml_features(results)
    
    # Print ML features
    print_ml_features(ml_features)
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    total_companies = len(results)
    high_confidence = sum(1 for r in results.values() if r["confidence_score"] >= 0.75)
    medium_confidence = sum(1 for r in results.values() if 0.25 <= r["confidence_score"] < 0.75)
    low_confidence = sum(1 for r in results.values() if r["confidence_score"] < 0.25)
    
    print(f"Total Companies Checked: {total_companies}")
    print(f"High Confidence (≥0.75): {high_confidence}")
    print(f"Medium Confidence (0.25-0.74): {medium_confidence}")
    print(f"Low Confidence (<0.25): {low_confidence}")
    
    # Example of how to use in ML pipeline
    print("\n" + "=" * 80)
    print("ML PIPELINE INTEGRATION EXAMPLE")
    print("=" * 80)
    print("""
    # Example usage in your ML pipeline:
    
    from linkedin_company_checker import check_companies_on_platforms, generate_ml_features
    
    # Check companies
    companies = ["Company1", "Company2", "Company3"]
    platforms = ["linkedin.com/company", "indeed.com", "naukri.com"]
    
    verification_results = check_companies_on_platforms(companies, platforms)
    ml_features = generate_ml_features(verification_results)
    
    # Use features in your ML model
    for company, features in ml_features.items():
        # features contains:
        # - exists_on_linkedin_com_company: 0 or 1
        # - exists_on_indeed_com: 0 or 1
        # - exists_on_naukri_com: 0 or 1
        # - confidence_score: 0.0 to 1.0
        # - platforms_found_count: integer
        # - platform_presence_ratio: 0.0 to 1.0
        
        fraud_probability = your_ml_model.predict([features])
    """)
