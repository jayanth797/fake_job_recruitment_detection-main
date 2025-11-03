#!/usr/bin/env python3
"""
Company Whitelist Management Module

This module provides functionality to manage a dynamic whitelist of official companies
for the fake job detection system. It handles loading, checking, and updating the
whitelist with proper logging and file persistence.

Author: AI Assistant
Date: 2025-09-11
"""

import json
import os
import logging
from datetime import datetime
from typing import List, Set
import re

# Configure logging for whitelist updates
def _setup_logging():
    """Setup logging for whitelist updates."""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'whitelist_updates.log'), mode='a'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# Initialize logger
logger = _setup_logging()

class CompanyWhitelist:
    """
    Manages a dynamic whitelist of official companies.
    
    This class provides methods to load, check, and update a whitelist of companies
    that are known to be legitimate. The whitelist is stored in a JSON file and
    can be updated dynamically during runtime.
    """
    
    def __init__(self, whitelist_file: str = "data/official_companies.json"):
        """
        Initialize the CompanyWhitelist.
        
        Args:
            whitelist_file (str): Path to the JSON file storing the whitelist
        """
        self.whitelist_file = whitelist_file
        self.whitelist: Set[str] = set()
        self.auto_whitelist: Set[str] = set()
        self._ensure_data_directory()
        self._load_whitelist()
        self._initialize_auto_whitelist_criteria()
    
    def _ensure_data_directory(self):
        """Ensure the data directory exists."""
        data_dir = os.path.dirname(self.whitelist_file)
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            logger.info(f"Created data directory: {data_dir}")
    
    def _normalize_company_name(self, company_name: str) -> str:
        """
        Normalize company name for consistent comparison.
        
        Args:
            company_name (str): Raw company name
            
        Returns:
            str: Normalized company name
        """
        if not company_name:
            return ""
        
        # Convert to lowercase and strip whitespace
        normalized = company_name.strip().lower()
        
        # Remove common suffixes and prefixes
        suffixes_to_remove = [
            'ltd', 'limited', 'inc', 'incorporated', 'corp', 'corporation',
            'llc', 'llp', 'pvt', 'private', 'public', 'co', 'company',
            'technologies', 'tech', 'solutions', 'services', 'systems',
            'international', 'global', 'worldwide', 'group', 'holdings'
        ]
        noise_terms_to_strip = [
            'recruitment', 'recruiting', 'talent acquisition', 'talent', 'staffing',
            'careers', 'career', 'jobs', 'job', 'hr', 'h.r', 'team', 'hiring'
        ]
        
        # Remove suffixes
        for suffix in suffixes_to_remove:
            if normalized.endswith(f' {suffix}'):
                normalized = normalized[:-len(f' {suffix}')]

        # Strip common noise terms at both ends
        # leading noise
        for term in noise_terms_to_strip:
            if normalized.startswith(f'{term} '):
                normalized = normalized[len(term) + 1:]
        # trailing noise
        for term in noise_terms_to_strip:
            if normalized.endswith(f' {term}'):
                normalized = normalized[:-len(term) - 1]
        
        # Remove extra spaces
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        return normalized
    
    def _initialize_auto_whitelist_criteria(self):
        """Initialize criteria for automatic whitelisting."""
        # Major tech companies that should be automatically whitelisted
        self.major_tech_companies = {
            'microsoft', 'google', 'apple', 'amazon', 'meta', 'facebook', 'tesla', 'netflix',
            'uber', 'airbnb', 'twitter', 'linkedin', 'salesforce', 'oracle', 'ibm', 'intel',
            'nvidia', 'adobe', 'cisco', 'vmware', 'palantir', 'snowflake', 'databricks',
            'stripe', 'square', 'paypal', 'spotify', 'zoom', 'slack', 'dropbox', 'box',
            'openai', 'anthropic', 'nvidia', 'amd', 'qualcomm', 'broadcom', 'micron',
            'hp', 'dell', 'lenovo', 'asus', 'acer', 'samsung', 'lg', 'sony', 'panasonic'
        }
        
        # Major consulting and services companies
        self.major_consulting_companies = {
            'accenture', 'deloitte', 'pwc', 'kpmg', 'ey', 'ernst', 'mckinsey', 'bain',
            'bcg', 'booz', 'oliver wyman', 'at kearney', 'roland berger', 'capgemini',
            'cognizant', 'infosys', 'tcs', 'wipro', 'hcl', 'tech mahindra', 'mindtree',
            'lti', 'mphasis', 'persistent', 'zensar', 'hexaware', 'cyient', 'larsen',
            'toubro', 'larsen toubro', 'reliance', 'tata', 'adani', 'mahindra'
        }
        
        # Major financial companies
        self.major_financial_companies = {
            'jpmorgan', 'jpm', 'chase', 'bank of america', 'bofa', 'wells fargo',
            'goldman sachs', 'morgan stanley', 'citigroup', 'citi', 'barclays',
            'hsbc', 'deutsche bank', 'ubs', 'credit suisse', 'bnp paribas',
            'societe generale', 'santander', 'bbva', 'ing', 'rabobank', 'axa',
            'allianz', 'prudential', 'metlife', 'aig', 'berkshire hathaway',
            'blackrock', 'vanguard', 'fidelity', 'charles schwab', 'td ameritrade'
        }
        
        # Major retail and e-commerce companies
        self.major_retail_companies = {
            'walmart', 'target', 'costco', 'home depot', 'lowes', 'best buy',
            'macy', 'nordstrom', 'gap', 'nike', 'adidas', 'puma', 'under armour',
            'zara', 'h&m', 'uniqlo', 'ikea', 'wayfair', 'etsy', 'shopify',
            'ebay', 'alibaba', 'jd', 'flipkart', 'myntra', 'nykaa', 'bigbasket'
        }
        
        # Major automotive companies
        self.major_automotive_companies = {
            'toyota', 'honda', 'nissan', 'mazda', 'subaru', 'mitsubishi',
            'ford', 'general motors', 'gm', 'chrysler', 'dodge', 'jeep',
            'volkswagen', 'audi', 'bmw', 'mercedes', 'benz', 'porsche',
            'ferrari', 'lamborghini', 'maserati', 'volvo', 'saab', 'hyundai',
            'kia', 'genesis', 'tata motors', 'mahindra', 'bajaj', 'hero'
        }
        
        # Major pharmaceutical and healthcare companies
        self.major_pharma_companies = {
            'pfizer', 'johnson', 'j&j', 'merck', 'novartis', 'roche', 'sanofi',
            'gsk', 'glaxo', 'smithkline', 'bayer', 'abbott', 'bristol myers',
            'squibb', 'eli lilly', 'amgen', 'gilead', 'biogen', 'regeneron',
            'moderna', 'astrazeneca', 'boehringer', 'ingelheim', 'takeda',
            'daiichi sankyo', 'sun pharma', 'dr reddys', 'cipla', 'lupin'
        }
        
        # Combine all major companies
        self.all_major_companies = (
            self.major_tech_companies | 
            self.major_consulting_companies | 
            self.major_financial_companies | 
            self.major_retail_companies | 
            self.major_automotive_companies | 
            self.major_pharma_companies
        )
        
        # Domain patterns that indicate legitimate companies
        self.legitimate_domain_patterns = [
            r'^[a-z0-9-]+\.(com|org|net|edu|gov)$',
            r'^[a-z0-9-]+\.(co\.uk|com\.au|co\.in|co\.jp)$',
            r'^[a-z0-9-]+\.(jobs|careers|company)$'
        ]
        
        # Company name patterns that indicate legitimacy
        self.legitimate_name_patterns = [
            r'^[A-Z][a-z]+ [A-Z][a-z]+$',  # Two capitalized words
            r'^[A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+$',  # Three capitalized words
            r'^[A-Z][a-z]+(?: [A-Z][a-z]+)* (?:Inc|Corp|LLC|Ltd|Company)$',  # With legal suffix
        ]
        
        logger.info(f"Initialized auto-whitelist with {len(self.all_major_companies)} major companies")
    
    def _load_whitelist(self):
        """Load the whitelist from the JSON file."""
        try:
            if os.path.exists(self.whitelist_file):
                with open(self.whitelist_file, 'r', encoding='utf-8') as f:
                    companies = json.load(f)
                    self.whitelist = set(companies)
                logger.info(f"Loaded {len(self.whitelist)} companies from whitelist")
            else:
                # Initialize with default companies
                self._initialize_default_whitelist()
        except Exception as e:
            logger.error(f"Error loading whitelist: {e}")
            self._initialize_default_whitelist()
    
    def _initialize_default_whitelist(self):
        """Initialize the whitelist with default trusted companies."""
        default_companies = [
            "Infosys", "TCS", "Wipro", "Google", "Microsoft", "Amazon", 
            "Accenture", "Deloitte", "IBM", "Capgemini", "Cognizant",
            "Apple", "Meta", "Facebook", "Tesla", "Netflix", "OpenAI",
            "Anthropic", "NVIDIA", "Intel", "Oracle", "Salesforce",
            "Adobe", "Cisco", "VMware", "Palantir", "Snowflake", "Databricks",
            "Stripe", "Square", "PayPal", "Airbnb", "Uber", "Lyft", 
            "Twitter", "X", "LinkedIn", "Zoom", "Slack", "Dropbox", 
            "Box", "Spotify", "Twilio"
        ]
        
        self.whitelist = set(default_companies)
        self._save_whitelist()
        logger.info(f"Initialized whitelist with {len(default_companies)} default companies")
    
    def _save_whitelist(self):
        """Save the current whitelist to the JSON file."""
        try:
            with open(self.whitelist_file, 'w', encoding='utf-8') as f:
                json.dump(sorted(list(self.whitelist)), f, indent=2, ensure_ascii=False)
            logger.info(f"Saved whitelist with {len(self.whitelist)} companies")
        except Exception as e:
            logger.error(f"Error saving whitelist: {e}")
    
    def load_whitelist(self) -> List[str]:
        """
        Load the whitelist from file and return as a list.
        
        Returns:
            List[str]: List of whitelisted company names
        """
        self._load_whitelist()
        return sorted(list(self.whitelist))
    
    def is_whitelisted(self, company_name: str) -> bool:
        """
        Check if a company is whitelisted (manual or automatic).
        
        Args:
            company_name (str): Company name to check
            
        Returns:
            bool: True if company is whitelisted, False otherwise
        """
        if not company_name:
            return False
        
        normalized_name = self._normalize_company_name(company_name)
        
        # Check if any whitelisted company matches (case-insensitive)
        for whitelisted_company in self.whitelist:
            whitelisted_normalized = self._normalize_company_name(whitelisted_company)
            if normalized_name == whitelisted_normalized:
                return True
        
        # Check automatic whitelist
        if self._is_auto_whitelisted(company_name, normalized_name):
            # Add to auto-whitelist cache
            self.auto_whitelist.add(normalized_name)
            return True
        
        return False
    
    def _is_auto_whitelisted(self, company_name: str, normalized_name: str) -> bool:
        """
        Check if a company should be automatically whitelisted.
        
        Args:
            company_name (str): Original company name
            normalized_name (str): Normalized company name
            
        Returns:
            bool: True if company should be auto-whitelisted
        """
        # Strict auto-whitelist: ONLY exact match to a known major company name
        if normalized_name in self.all_major_companies:
            logger.info(f"Auto-whitelisting major company (exact): {company_name}")
            return True
        return False
    
    def _fuzzy_match(self, name1: str, name2: str, threshold: float = 0.8) -> bool:
        """
        Check if two company names are similar using fuzzy matching.
        
        Args:
            name1 (str): First company name
            name2 (str): Second company name
            threshold (float): Similarity threshold (0.0 to 1.0)
            
        Returns:
            bool: True if names are similar enough
        """
        from difflib import SequenceMatcher
        
        # Calculate similarity ratio
        similarity = SequenceMatcher(None, name1, name2).ratio()
        return similarity >= threshold
    
    def _matches_legitimate_patterns(self, company_name: str) -> bool:
        """
        Check if company name matches legitimate patterns.
        
        Args:
            company_name (str): Company name to check
            
        Returns:
            bool: True if matches legitimate patterns
        """
        for pattern in self.legitimate_name_patterns:
            if re.match(pattern, company_name):
                return True
        return False
    
    def auto_whitelist_from_domain(self, domain: str) -> bool:
        """
        Auto-whitelist a company based on its domain.
        
        Args:
            domain (str): Company domain
            
        Returns:
            bool: True if company was auto-whitelisted
        """
        if not domain:
            return False
        
        # Extract company name from domain
        domain_parts = domain.lower().split('.')
        if not domain_parts:
            return False
        
        # Get the main domain part (before .com, .org, etc.)
        main_domain = domain_parts[0]
        
        # Check if it matches legitimate domain patterns
        for pattern in self.legitimate_domain_patterns:
            if re.match(pattern, domain.lower()):
                # Add to auto-whitelist
                self.auto_whitelist.add(main_domain)
                logger.info(f"Auto-whitelisting company from domain: {main_domain} ({domain})")
                return True
        
        return False
    
    def add_to_whitelist(self, company_name: str) -> bool:
        """
        Add a new company to the whitelist if not already present.
        
        Args:
            company_name (str): Company name to add
            
        Returns:
            bool: True if successfully added, False if already present or invalid
        """
        if not company_name or not company_name.strip():
            logger.warning("Cannot add empty company name to whitelist")
            return False
        
        normalized_name = self._normalize_company_name(company_name)
        
        if normalized_name in self.whitelist:
            logger.info(f"Company '{company_name}' is already whitelisted")
            return False
        
        # Add the original name (not normalized) to preserve formatting
        self.whitelist.add(company_name.strip())
        self._save_whitelist()
        
        # Log the addition
        logger.info(f"Added company to whitelist: {company_name}")
        
        return True
    
    def get_all_whitelisted(self) -> List[str]:
        """
        Get all currently whitelisted companies.
        
        Returns:
            List[str]: Sorted list of all whitelisted company names
        """
        return sorted(list(self.whitelist))
    
    def remove_from_whitelist(self, company_name: str) -> bool:
        """
        Remove a company from the whitelist.
        
        Args:
            company_name (str): Company name to remove
            
        Returns:
            bool: True if successfully removed, False if not found
        """
        if not company_name:
            return False
        
        normalized_name = self._normalize_company_name(company_name)
        
        # Find and remove the company (case-insensitive)
        companies_to_remove = []
        for company in self.whitelist:
            if self._normalize_company_name(company) == normalized_name:
                companies_to_remove.append(company)
        
        if companies_to_remove:
            for company in companies_to_remove:
                self.whitelist.remove(company)
            self._save_whitelist()
            logger.info(f"Removed company from whitelist: {company_name}")
            return True
        
        logger.warning(f"Company '{company_name}' not found in whitelist")
        return False
    
    def get_whitelist_stats(self) -> dict:
        """
        Get statistics about the current whitelist.
        
        Returns:
            dict: Statistics including count, file path, last modified
        """
        stats = {
            'total_companies': len(self.whitelist),
            'whitelist_file': self.whitelist_file,
            'file_exists': os.path.exists(self.whitelist_file)
        }
        
        if os.path.exists(self.whitelist_file):
            stats['last_modified'] = datetime.fromtimestamp(
                os.path.getmtime(self.whitelist_file)
            ).isoformat()
        
        return stats


# Global instance for easy access
_whitelist_instance = None

def get_whitelist() -> CompanyWhitelist:
    """
    Get the global whitelist instance.
    
    Returns:
        CompanyWhitelist: Global whitelist instance
    """
    global _whitelist_instance
    if _whitelist_instance is None:
        _whitelist_instance = CompanyWhitelist()
    return _whitelist_instance

# Convenience functions for easy access
def load_whitelist() -> List[str]:
    """Load the whitelist and return as a list."""
    return get_whitelist().load_whitelist()

def is_whitelisted(company_name: str) -> bool:
    """Check if a company is whitelisted."""
    return get_whitelist().is_whitelisted(company_name)

def add_to_whitelist(company_name: str) -> bool:
    """Add a company to the whitelist."""
    return get_whitelist().add_to_whitelist(company_name)

def get_all_whitelisted() -> List[str]:
    """Get all whitelisted companies."""
    return get_whitelist().get_all_whitelisted()

def get_whitelist_stats() -> dict:
    """Get whitelist statistics."""
    return get_whitelist().get_whitelist_stats()


if __name__ == "__main__":
    # Example usage and testing
    print("🏢 Company Whitelist Management System")
    print("=" * 50)
    
    # Test the whitelist
    whitelist = CompanyWhitelist()
    
    # Show current whitelist
    print(f"📋 Current whitelist ({len(whitelist.get_all_whitelisted())} companies):")
    for company in whitelist.get_all_whitelisted()[:10]:  # Show first 10
        print(f"  ✅ {company}")
    if len(whitelist.get_all_whitelisted()) > 10:
        print(f"  ... and {len(whitelist.get_all_whitelisted()) - 10} more")
    
    # Test company checking
    test_companies = ["Microsoft", "Google", "FakeCompany123", "infosys", "MICROSOFT"]
    print(f"\n🔍 Testing company verification:")
    for company in test_companies:
        is_whitelisted = whitelist.is_whitelisted(company)
        status = "✅ WHITELISTED" if is_whitelisted else "❌ NOT WHITELISTED"
        print(f"  {company}: {status}")
    
    # Show statistics
    stats = whitelist.get_whitelist_stats()
    print(f"\n📊 Whitelist Statistics:")
    print(f"  Total Companies: {stats['total_companies']}")
    print(f"  File Path: {stats['whitelist_file']}")
    print(f"  File Exists: {stats['file_exists']}")
    if 'last_modified' in stats:
        print(f"  Last Modified: {stats['last_modified']}")
