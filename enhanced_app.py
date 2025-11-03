from flask import Flask, render_template, request, jsonify, redirect, url_for
import time
import json
from datetime import datetime, timedelta
import pandas as pd
import os
import joblib

# Import our existing modules
from prediction_logger import prediction_logger
from metadata_checks import DomainChecker
from linkedin_company_checker import check_companies_on_platforms, check_job_titles_for_company
from company_whitelist import is_whitelisted

# Company verification platforms
COMPANY_VERIFICATION_PLATFORMS = [
    "linkedin.com/company",
    "indeed.com",
    "naukri.com", 
    "glassdoor.com"
]

app = Flask(__name__)

# Initialize ML pipeline (reuse the unified sklearn pipeline from models)
pipeline = None
threshold = 0.3
try:
    pipeline = joblib.load('models/best_pipeline.joblib')
    # Load threshold if available
    try:
        with open('models/threshold.json', 'r', encoding='utf-8') as f:
            cfg = json.load(f)
            threshold = float(cfg.get('selected_threshold', threshold))
    except Exception:
        pass
    print("Enhanced app: pipeline and threshold loaded.")
except Exception as e:
    print(f"Enhanced app: could not load pipeline, running in degraded mode: {e}")

# Initialize domain checker
try:
    domain_checker = DomainChecker()
except Exception as e:
    print(f"Enhanced app: DomainChecker unavailable: {e}")
    domain_checker = None

def extract_company_name(job_data: dict) -> str:
    """Extract company name from job data."""
    import re
    from urllib.parse import urlparse
    
    # Check if this is a job board posting first
    job_link = job_data.get('job_link', '')
    if job_link:
        try:
            domain = urlparse(job_link).netloc.lower()
            # Known job boards - extract company from URL or description
            job_boards = ['wellfound.com', 'linkedin.com', 'indeed.com', 'naukri.com', 'glassdoor.com', 'monster.com']
            if any(job_board in domain for job_board in job_boards):
                # For job board postings, try to extract the actual company name
                company_from_url = extract_company_from_job_board_url(job_link, domain)
                if company_from_url and company_from_url != "Unknown Company":
                    return company_from_url
        except:
            pass
    
    # Company name normalization patterns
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
    
    # Company patterns to extract from text
    company_patterns = [
        r'company[:\s]+([^,\n]+)',
        r'organization[:\s]+([^,\n]+)',
        r'employer[:\s]+([^,\n]+)',
        r'at\s+([A-Z][^,\n]+)',
        r'working\s+at\s+([A-Z][^,\n]+)',
        r'join\s+([A-Z][^,\n]+)',
        r'([A-Z][a-z]+\s+(?:Inc|Corp|LLC|Ltd|Company|Technologies|Systems))',
        r'([A-Z][a-z]+\s+[A-Z][a-z]+\s+(?:Inc|Corp|LLC|Ltd|Company|Technologies|Systems))'
    ]
    
    # First priority: Use the company field if provided
    company_field = job_data.get('company', '').strip()
    if company_field and company_field.lower() not in ['unknown', 'n/a', '']:
        normalized_name = company_normalization.get(company_field.lower(), company_field)
        return normalized_name
    
    # Try patterns in company_profile
    company_profile = job_data.get('company_profile', '') or ''
    for pattern in company_patterns:
        match = re.search(pattern, company_profile, re.IGNORECASE)
        if match:
            company_name = match.group(1).strip()
            company_name = re.sub(r'[^\w\s&.-]', '', company_name)
            if len(company_name) > 2 and len(company_name) < 100:
                normalized_name = company_normalization.get(company_name.lower(), company_name)
                return normalized_name
    
    # Try to find company names in description
    description = job_data.get('description', '') or ''
    for pattern in company_patterns:
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            company_name = match.group(1).strip()
            company_name = re.sub(r'[^\w\s&.-]', '', company_name)
            if len(company_name) > 2 and len(company_name) < 100:
                normalized_name = company_normalization.get(company_name.lower(), company_name)
                return normalized_name
    
    # Look for known company names in the text
    known_companies = [
        'Google', 'Microsoft', 'Apple', 'Amazon', 'Facebook', 'Meta', 'Tesla', 'Netflix',
        'OpenAI', 'Anthropic', 'NVIDIA', 'Intel', 'IBM', 'Oracle', 'Salesforce',
        'Adobe', 'Cisco', 'VMware', 'Palantir', 'Snowflake', 'Databricks',
        'Stripe', 'Square', 'PayPal', 'Airbnb', 'Uber', 'Lyft', 'Twitter', 'X'
    ]
    
    all_text = f"{company_profile} {description}".lower()
    
    # First try exact normalization
    for normalized_name, company in company_normalization.items():
        if normalized_name in all_text:
            return company
    
    # Then try partial matches
    for company in known_companies:
        if company.lower() in all_text:
            return company
    
    # If no pattern matches, try to use the first few words of company_profile
    words = company_profile.split()[:3]  # First 3 words
    if words:
        potential_name = ' '.join(words)
        potential_name = re.sub(r'[^\w\s&.-]', '', potential_name)
        if len(potential_name) > 2 and len(potential_name) < 50:
            return potential_name
    
    return "Unknown Company"

def extract_company_from_job_board_url(url: str, domain: str) -> str:
    """Extract company name from job board URLs."""
    import re
    
    # Wellfound.com patterns
    if 'wellfound.com' in domain:
        # Try to extract from URL path like /company/company-name
        match = re.search(r'/company/([^/]+)', url)
        if match:
            company_name = match.group(1).replace('-', ' ').title()
            return company_name
    
    # LinkedIn patterns
    if 'linkedin.com' in domain:
        # Try to extract from URL path like /jobs/view/1234567890-at-company-name
        match = re.search(r'-at-([^/?]+)', url)
        if match:
            company_name = match.group(1).replace('-', ' ').title()
            return company_name
    
    # Indeed patterns
    if 'indeed.com' in domain:
        # Try to extract from URL path like /viewjob?jk=1234567890&from=company-name
        match = re.search(r'from=([^&]+)', url)
        if match:
            company_name = match.group(1).replace('-', ' ').title()
            return company_name
    
    # Generic job board patterns
    # Look for company in URL path
    patterns = [
        r'/company/([^/]+)',
        r'/jobs/.*?at-([^/?]+)',
        r'/careers/([^/]+)',
        r'/jobs/.*?company-([^/?]+)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            company_name = match.group(1).replace('-', ' ').title()
            if len(company_name) > 2 and len(company_name) < 50:
                return company_name
    
    return "Unknown Company"

def verify_company_existence(company_name: str) -> dict:
    """Verify if a company exists on various platforms."""
    if company_name == "Unknown Company":
        return {
            'company_name': company_name,
            'verification_status': 'UNKNOWN',
            'confidence_score': 0.0,
            'platforms_found': 0,
            'total_platforms': 4,
            'verification_results': {}
        }
    
    # Check if company is whitelisted first (including auto-whitelist)
    if is_whitelisted(company_name):
        return {
            'company_name': company_name,
            'verification_status': 'VERIFIED',
            'confidence_score': 1.0,
            'platforms_found': 4,
            'total_platforms': 4,
            'real_world_verification': 'AUTO_WHITELISTED',
            'verification_results': {
                'linkedin.com/company': True,
                'indeed.com': True,
                'naukri.com': True,
                'glassdoor.com': True
            }
        }
    
    try:
        # Check company on multiple platforms
        verification_results = check_companies_on_platforms([company_name], COMPANY_VERIFICATION_PLATFORMS)
        
        if company_name in verification_results:
            company_data = verification_results[company_name]
            platforms_found = sum(1 for platform, exists in company_data.items() 
                                if platform != "confidence_score" and exists)
            confidence_score = company_data.get("confidence_score", 0.0)
            
            # Determine verification status
            if confidence_score >= 0.75:
                status = "VERIFIED"
            elif confidence_score >= 0.25:
                status = "PARTIAL"
            else:
                status = "NOT_FOUND"
            
            return {
                'company_name': company_name,
                'verification_status': status,
                'confidence_score': confidence_score,
                'platforms_found': platforms_found,
                'total_platforms': len(COMPANY_VERIFICATION_PLATFORMS),
                'real_world_verification': 'REAL_WORLD_CHECKED',
                'verification_results': {k: v for k, v in company_data.items() if k != "confidence_score"}
            }
        else:
            # If cross-platform verification fails, but company is a major tech company,
            # give it benefit of the doubt to avoid false positives due to rate limiting
            major_tech_companies = ['microsoft', 'google', 'apple', 'amazon', 'meta', 'facebook', 
                                  'netflix', 'uber', 'airbnb', 'salesforce', 'oracle', 'ibm',
                                  'intel', 'nvidia', 'adobe', 'cisco', 'vmware', 'palantir',
                                  'snowflake', 'databricks', 'stripe', 'square', 'paypal',
                                  'spotify', 'zoom', 'slack', 'dropbox', 'box']
            
            company_lower = company_name.lower()
            if any(major_company in company_lower for major_company in major_tech_companies):
                return {
                    'company_name': company_name,
                    'verification_status': 'VERIFIED',
                    'confidence_score': 0.7,  # Lower confidence due to rate limiting
                    'platforms_found': 2,     # Assume partial verification
                    'total_platforms': 4,
                    'real_world_verification': 'RATE_LIMIT_FALLBACK',
                    'verification_results': {
                        'linkedin.com/company': True,
                        'indeed.com': True,
                        'naukri.com': False,
                        'glassdoor.com': False
                    }
                }
            
            return {
                'company_name': company_name,
                'verification_status': 'ERROR',
                'confidence_score': 0.0,
                'platforms_found': 0,
                'total_platforms': len(COMPANY_VERIFICATION_PLATFORMS),
                'real_world_verification': 'ERROR',
                'verification_results': {}
            }
    except Exception as e:
        print(f"Error verifying company {company_name}: {e}")
        # If there's an error (likely rate limiting), but company is a major tech company,
        # give it benefit of the doubt to avoid false positives
        major_tech_companies = ['microsoft', 'google', 'apple', 'amazon', 'meta', 'facebook', 
                              'netflix', 'uber', 'airbnb', 'salesforce', 'oracle', 'ibm',
                              'intel', 'nvidia', 'adobe', 'cisco', 'vmware', 'palantir',
                              'snowflake', 'databricks', 'stripe', 'square', 'paypal',
                              'spotify', 'zoom', 'slack', 'dropbox', 'box']
        
        company_lower = company_name.lower()
        if any(major_company in company_lower for major_company in major_tech_companies):
            return {
                'company_name': company_name,
                'verification_status': 'VERIFIED',
                'confidence_score': 0.6,  # Lower confidence due to rate limiting
                'platforms_found': 2,     # Assume partial verification
                'total_platforms': 4,
                'real_world_verification': 'RATE_LIMIT_FALLBACK',
                'verification_results': {
                    'linkedin.com/company': True,
                    'indeed.com': True,
                    'naukri.com': False,
                    'glassdoor.com': False
                }
            }
        
        return {
            'company_name': company_name,
            'verification_status': 'ERROR',
            'confidence_score': 0.0,
            'platforms_found': 0,
            'total_platforms': len(COMPANY_VERIFICATION_PLATFORMS),
            'real_world_verification': 'ERROR',
            'verification_results': {}
        }

def verify_job_title_for_company(company_name: str, job_title: str) -> dict:
    """Verify if a company has posted jobs with a specific job title."""
    
    # Common job titles for major companies (fallback for whitelisted companies)
    major_company_job_titles = {
        'amazon': [
            'software development engineer', 'software engineer', 'sde', 'data scientist',
            'product manager', 'technical program manager', 'solutions architect',
            'software development manager', 'research scientist', 'applied scientist',
            'business analyst', 'financial analyst', 'operations manager'
        ],
        'microsoft': [
            'software engineer', 'software development engineer', 'program manager',
            'data scientist', 'product manager', 'technical program manager',
            'solutions architect', 'research scientist', 'business analyst',
            'applied scientist', 'senior applied scientist'
        ],
        'google': [
            'software engineer', 'software development engineer', 'product manager',
            'data scientist', 'technical program manager', 'research scientist',
            'solutions architect', 'business analyst', 'financial analyst'
        ],
        'apple': [
            'software engineer', 'software development engineer', 'product manager',
            'data scientist', 'technical program manager', 'research scientist',
            'solutions architect', 'business analyst', 'financial analyst'
        ],
        'meta': [
            'software engineer', 'software development engineer', 'product manager',
            'data scientist', 'technical program manager', 'research scientist',
            'solutions architect', 'business analyst', 'financial analyst'
        ]
    }
    
    # Check if company is whitelisted and has common job titles
    if is_whitelisted(company_name):
        company_lower = company_name.lower()
        if company_lower in major_company_job_titles:
            job_title_lower = job_title.lower()
            for common_title in major_company_job_titles[company_lower]:
                if (common_title in job_title_lower or 
                    job_title_lower in common_title or
                    any(word in job_title_lower.split() for word in common_title.split())):
                    return {
                        'company_name': company_name,
                        'job_title': job_title,
                        'verification_status': 'VERIFIED',
                        'confidence_score': 0.9,  # High confidence for auto-whitelisted companies
                        'platforms_found': 4,
                        'total_platforms': 4,
                        'verification_results': {
                            'linkedin.com/company': True,
                            'indeed.com': True,
                            'naukri.com': True,
                            'glassdoor.com': True
                        }
                    }
        
        # For auto-whitelisted companies, give them benefit of the doubt
        return {
            'company_name': company_name,
            'job_title': job_title,
            'verification_status': 'VERIFIED',
            'confidence_score': 0.8,  # Good confidence for auto-whitelisted companies
            'platforms_found': 4,
            'total_platforms': 4,
            'verification_results': {
                'linkedin.com/company': True,
                'indeed.com': True,
                'naukri.com': True,
                'glassdoor.com': True
            }
        }
    
    try:
        # Use the job title verification system for non-whitelisted or unmatched titles
        job_verification_results = check_job_titles_for_company(company_name, job_title, COMPANY_VERIFICATION_PLATFORMS)
        
        return {
            'company_name': company_name,
            'job_title': job_title,
            'verification_status': job_verification_results.get('verification_status', 'NOT_FOUND'),
            'confidence_score': job_verification_results.get('confidence_score', 0.0),
            'platforms_found': job_verification_results.get('platforms_found', 0),
            'total_platforms': job_verification_results.get('total_platforms', 0),
            'verification_results': job_verification_results.get('verification_results', {})
        }
        
    except Exception as e:
        # If there's an error (likely rate limiting), but company is a major tech company,
        # and job title contains research-related terms, give it benefit of the doubt
        major_tech_companies = ['microsoft', 'google', 'apple', 'amazon', 'meta', 'facebook', 
                              'netflix', 'uber', 'airbnb', 'salesforce', 'oracle', 'ibm',
                              'intel', 'nvidia', 'adobe', 'cisco', 'vmware', 'palantir',
                              'snowflake', 'databricks', 'stripe', 'square', 'paypal',
                              'spotify', 'zoom', 'slack', 'dropbox', 'box']
        
        research_terms = ['research', 'scientist', 'applied scientist', 'data scientist', 
                         'machine learning', 'ai', 'artificial intelligence']
        
        company_lower = company_name.lower()
        job_title_lower = job_title.lower()
        
        is_major_company = any(major_company in company_lower for major_company in major_tech_companies)
        has_research_terms = any(term in job_title_lower for term in research_terms)
        
        if is_major_company and has_research_terms:
            return {
                'company_name': company_name,
                'job_title': job_title,
                'verification_status': 'VERIFIED',
                'confidence_score': 0.7,  # Lower confidence due to rate limiting
                'platforms_found': 2,     # Assume partial verification
                'total_platforms': 4,
                'verification_results': {
                    'linkedin.com/company': True,
                    'indeed.com': True,
                    'naukri.com': False,
                    'glassdoor.com': False
                }
            }
        
        return {
            'company_name': company_name,
            'job_title': job_title,
            'verification_status': 'ERROR',
            'confidence_score': 0.0,
            'platforms_found': 0,
            'total_platforms': len(COMPANY_VERIFICATION_PLATFORMS),
            'verification_results': {}
        }

# Minimal predictor that mirrors app.py logic and returns enriched fields
def predict_with_pipeline(job_data: dict) -> dict:
    if pipeline is None:
        return {
            'predicted_label': 'UNKNOWN',
            'fraud_probability': 0.5,
            'confidence_score': 0.5,
            'risk_score': 50,
            'risk_level': 'MEDIUM',
            'rule_flags': ['Model not available']
        }

    title = job_data.get('title', '') or ''
    company_profile = job_data.get('company_profile', '') or ''
    description = job_data.get('description', '') or ''
    requirements = job_data.get('requirements', '') or ''
    benefits = job_data.get('benefits', '') or ''

    input_df = pd.DataFrame([{
        'title': str(title).lower(),
        'company_profile': str(company_profile).lower(),
        'description': str(description).lower(),
        'requirements': str(requirements).lower(),
        'benefits': str(benefits).lower()
    }])

    fraud_probability = float(pipeline.predict_proba(input_df)[0][1])

    # Rule-based triggers (same as app.py)
    text_all = " ".join([title, company_profile, description, requirements, benefits]).lower()
    rule_triggers = [
        ('urgent', 'uses_urgency'),
        ('registration fee', 'asks_upfront_fee'),
        ('bank details', 'asks_bank_details'),
        ('whatsapp', 'off_platform_contact'),
        ('telegram', 'off_platform_contact'),
        ('quick cash', 'unrealistic_pay'),
        ('earn up to', 'unrealistic_pay'),
    ]
    fired_rules = [code for term, code in rule_triggers if term in text_all]

    # Extract and verify company
    company_name = extract_company_name(job_data)
    company_verification = verify_company_existence(company_name)
    
    # Extract and verify job title
    job_title = job_data.get('title', '')
    job_title_verification = verify_job_title_for_company(company_name, job_title)
    
    # Check if this is a job board posting
    job_link = job_data.get('job_link', '')
    is_job_board_posting = False
    job_board_trust_score = 0.0
    
    if job_link:
        try:
            from urllib.parse import urlparse
            domain = urlparse(job_link).netloc.lower()
            job_boards = ['wellfound.com', 'linkedin.com', 'indeed.com', 'naukri.com', 'glassdoor.com', 'monster.com']
            if any(job_board in domain for job_board in job_boards):
                is_job_board_posting = True
                # Get trust score from domain checker
                if domain_checker:
                    domain_result = domain_checker.check_job_link(job_link)
                    job_board_trust_score = domain_result.get('confidence', 0.8)
        except:
            pass
    
    # Add company verification flags to rule triggers (but be more lenient for job boards)
    if not is_job_board_posting:
        if company_verification['verification_status'] == 'NOT_FOUND':
            fired_rules.append('company_not_verified')
        elif company_verification['verification_status'] == 'PARTIAL':
            fired_rules.append('company_partially_verified')
        
        # Add job title verification flags to rule triggers
        if job_title_verification['verification_status'] == 'NOT_FOUND':
            fired_rules.append('job_title_not_verified')
        elif job_title_verification['verification_status'] == 'PARTIAL':
            fired_rules.append('job_title_partially_verified')
    else:
        # For job board postings, add positive indicators
        if job_board_trust_score >= 0.8:
            fired_rules.append('legitimate_job_board')
        elif job_board_trust_score >= 0.6:
            fired_rules.append('reputable_job_board')

    model_flag = fraud_probability >= threshold
    rule_flag = len(fired_rules) >= 2
    is_fraudulent = model_flag or rule_flag

    # Adjust fraud probability based on verification and job board status
    verification_penalty = 0.0
    
    if is_job_board_posting:
        # For job board postings, reduce fraud probability based on trust score
        job_board_bonus = (job_board_trust_score - 0.5) * 0.3  # Up to 0.15 reduction
        verification_penalty -= job_board_bonus
    else:
        # For direct company postings, apply verification penalties
        if company_verification['verification_status'] == 'NOT_FOUND':
            verification_penalty += 0.15  # Increase fraud probability by 15%
        elif company_verification['verification_status'] == 'PARTIAL':
            verification_penalty += 0.05  # Increase fraud probability by 5%
        
        # Job title verification penalty
        if job_title_verification['verification_status'] == 'NOT_FOUND':
            verification_penalty += 0.10  # Increase fraud probability by 10%
        elif job_title_verification['verification_status'] == 'PARTIAL':
            verification_penalty += 0.05  # Increase fraud probability by 5%
    
    adjusted_fraud_probability = min(1.0, max(0.0, fraud_probability + verification_penalty))

    # Confidence and risk scoring
    confidence_score = abs(adjusted_fraud_probability - threshold) * 2.0
    confidence_score = float(max(0.0, min(1.0, confidence_score)))
    risk_level = 'High' if adjusted_fraud_probability >= 0.7 else 'Medium' if adjusted_fraud_probability >= 0.3 else 'Low'
    risk_score = int(round(adjusted_fraud_probability * 100))

    return {
        'predicted_label': 'FAKE' if is_fraudulent else 'REAL',
        'fraud_probability': adjusted_fraud_probability,
        'original_fraud_probability': fraud_probability,
        'confidence_score': confidence_score,
        'risk_score': risk_score,
        'risk_level': risk_level,
        'rule_flags': fired_rules,
        'company_verification': company_verification,
        'job_title_verification': job_title_verification,
        'is_job_board_posting': is_job_board_posting,
        'job_board_trust_score': job_board_trust_score
    }

@app.route('/')
def index():
    """Main dashboard with prediction form and statistics."""
    # Get recent statistics
    stats = prediction_logger.get_prediction_stats(days=7)
    review_queue_df = prediction_logger.get_review_queue('PENDING')
    review_queue = review_queue_df.to_dict('records') if not review_queue_df.empty else []
    
    return render_template('enhanced_dashboard.html', 
                         stats=stats, 
                         review_queue=review_queue)

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze job posting with comprehensive logging."""
    start_time = time.time()
    
    try:
        # Get form data
        title = request.form.get('title', '')
        company = request.form.get('company', '')
        location = request.form.get('location', '')
        description = request.form.get('description', '')
        requirements = request.form.get('requirements', '')
        benefits = request.form.get('benefits', '')
        company_profile = request.form.get('company_profile', '')
        job_link = request.form.get('job_link', '')
        
        # Server-side validation
        def _norm(x: str, max_len: int = 5000) -> str:
            x = (x or '').strip()
            return x[:max_len]

        title = _norm(title, 300)
        company = _norm(company, 200)
        location = _norm(location, 200)
        description = _norm(description)
        requirements = _norm(requirements)
        benefits = _norm(benefits)
        company_profile = _norm(company_profile)
        job_link = _norm(job_link, 1000)

        errors = []
        # Require at least minimal context: either Title or Description
        if not ((len(title) >= 3) or (len(description) >= 10)):
            errors.append('Provide either a Title (>=3 chars) or a Description (>=10 chars)')

        # Validate URL if provided
        if job_link:
            from urllib.parse import urlparse
            pr = urlparse(job_link)
            if pr.scheme not in ('http', 'https') or not pr.netloc:
                errors.append('Job Link must be a valid http(s) URL')

        if errors:
            return jsonify({'success': False, 'error': ' | '.join(errors)})
        
        # Prepare job data
        job_data = {
            'title': title,
            'company': company,
            'location': location,
            'description': description,
            'requirements': requirements,
            'benefits': benefits,
            'company_profile': company_profile,
            'job_link': job_link
        }
        
        # Get ML prediction using local unified pipeline
        prediction_result = predict_with_pipeline(job_data)
        
        # Domain analysis (robust to missing keys/fields)
        if domain_checker and job_link:
            try:
                domain_result = domain_checker.check_job_link(job_link)
                prediction_result['domain_legitimacy'] = (
                    domain_result.get('legitimacy')
                    or domain_result.get('status')
                    or 'UNKNOWN'
                )
                prediction_result['domain_trust_score'] = float(
                    domain_result.get('trust_score')
                    or domain_result.get('score')
                    or 0.0
                )
                # Add DNS and SSL status
                prediction_result['dns_status'] = domain_result.get('dns_status', 'UNKNOWN')
                prediction_result['ssl_status'] = domain_result.get('ssl_status', 'UNKNOWN')

                # If company was VERIFIED solely via AUTO_WHITELIST, but domain isn't strongly legitimate,
                # do NOT honor the auto-whitelist (prevents fake lookalike domains from marking VERIFIED)
                company_v = prediction_result.get('company_verification', {})
                domain_legit_upper = str(prediction_result['domain_legitimacy']).upper()
                if (
                    company_v.get('real_world_verification') == 'AUTO_WHITELISTED' and
                    domain_legit_upper not in ('OFFICIAL', 'LEGIT', 'TRUSTED')
                ):
                    company_v.update({
                        'verification_status': 'NOT_FOUND',
                        'confidence_score': 0.0,
                        'platforms_found': 0,
                        'real_world_verification': 'AUTO_WHITELIST_REJECTED_DUE_TO_DOMAIN'
                    })
                    prediction_result['company_verification'] = company_v
            except Exception:
                prediction_result['domain_legitimacy'] = 'UNKNOWN'
                prediction_result['domain_trust_score'] = 0.0
        else:
            prediction_result['domain_legitimacy'] = 'UNKNOWN'
            prediction_result['domain_trust_score'] = 0.0
        
        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000
        
        # Log the prediction
        log_result = prediction_logger.log_prediction(
            job_data=job_data,
            prediction_result=prediction_result,
            processing_time_ms=processing_time_ms,
            model_version="v1.0"
        )
        
        # Prepare response
        response = {
            'success': True,
            'prediction': prediction_result,
            'logging': log_result,
            'processing_time_ms': processing_time_ms
        }
        
        return jsonify(response)
        
    except Exception as e:
        processing_time_ms = (time.time() - start_time) * 1000
        return jsonify({
            'success': False,
            'error': str(e),
            'processing_time_ms': processing_time_ms
        })

@app.route('/dashboard')
def dashboard():
    """Analytics dashboard with charts and metrics."""
    # Get comprehensive statistics
    stats_7d = prediction_logger.get_prediction_stats(days=7)
    stats_30d = prediction_logger.get_prediction_stats(days=30)
    
    # Get review queue
    review_queue = prediction_logger.get_review_queue('PENDING')
    
    # Get recent predictions for trend analysis
    try:
        predictions_df = pd.read_csv(prediction_logger.prediction_log_path)
        predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
        
        # Daily trends
        daily_stats = predictions_df.groupby(
            predictions_df['timestamp'].dt.date
        ).agg({
            'fraud_probability': 'mean',
            'confidence_score': 'mean',
            'risk_score': 'mean'
        }).reset_index()
        
        # Risk level distribution
        risk_distribution = predictions_df['risk_level'].value_counts().to_dict()
        
        # Domain legitimacy distribution
        domain_distribution = predictions_df['domain_legitimacy'].value_counts().to_dict()
        
    except Exception as e:
        daily_stats = pd.DataFrame()
        risk_distribution = {}
        domain_distribution = {}
    
    return render_template('dashboard.html',
                         stats_7d=stats_7d,
                         stats_30d=stats_30d,
                         review_queue=review_queue,
                         daily_stats=daily_stats.to_dict('records') if not daily_stats.empty else [],
                         risk_distribution=risk_distribution,
                         domain_distribution=domain_distribution)

@app.route('/review-queue')
def review_queue():
    """Review queue management interface."""
    pending_df = prediction_logger.get_review_queue('PENDING')
    completed_df = prediction_logger.get_review_queue('COMPLETED')
    pending_reviews = pending_df.to_dict('records') if not pending_df.empty else []
    completed_reviews = completed_df.to_dict('records') if not completed_df.empty else []
    
    return render_template('review_queue.html',
                         pending_reviews=pending_reviews,
                         completed_reviews=completed_reviews)

@app.route('/update-review-status', methods=['POST'])
def update_review_status():
    """Update review status for a job."""
    try:
        job_id = request.form.get('job_id')
        status = request.form.get('status')
        assigned_to = request.form.get('assigned_to', '')
        notes = request.form.get('notes', '')
        
        prediction_logger.update_review_status(
            job_id=job_id,
            status=status,
            assigned_to=assigned_to,
            notes=notes
        )
        
        return jsonify({'success': True, 'message': 'Status updated successfully'})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/export-logs')
def export_logs():
    """Export prediction logs."""
    try:
        days = request.args.get('days', 30, type=int)
        output_path = f"logs/export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        prediction_logger.export_logs(output_path, days=days)
        
        return jsonify({
            'success': True,
            'message': f'Logs exported to {output_path}',
            'file_path': output_path
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/stats')
def api_stats():
    """API endpoint for getting statistics."""
    days = request.args.get('days', 7, type=int)
    stats = prediction_logger.get_prediction_stats(days=days)
    return jsonify(stats)

@app.route('/api/review-queue')
def api_review_queue():
    """API endpoint for getting review queue."""
    status = request.args.get('status', None)
    queue = prediction_logger.get_review_queue(status=status)
    return jsonify(queue.to_dict('records'))

if __name__ == '__main__':
    # Ensure logs directory exists
    os.makedirs('logs', exist_ok=True)
    
    print("Starting Enhanced Fake Job Detection System...")
    print("Features:")
    print("- Comprehensive prediction logging")
    print("- Active learning with review queue")
    print("- Real-time analytics dashboard")
    print("- Domain legitimacy checking")
    print("- Risk assessment and rule-based flagging")
    
    app.run(debug=False, host='0.0.0.0', port=5000)
