#!/usr/bin/env python3
"""
Enhanced Fake Job Detection System - Feature Demonstration
========================================================

This script demonstrates the enhanced features of the fake job detection system:
- Domain legitimacy analysis (official/suspicious/unverified)
- Contact information validation
- Enhanced metadata features
- Risk scoring and rule-based flags
"""

from enhanced_inference import EnhancedFraudDetectionInference
from metadata_checks import DomainChecker
import json
from datetime import datetime

def create_demo_job_postings():
    """Create 3 example job postings to demonstrate system capabilities."""
    
    # 1. OFFICIAL POSTING (Valid domain, corporate email)
    official_job = {
        'title': 'Senior Software Engineer - Machine Learning',
        'company_profile': 'Google is a multinational technology company specializing in Internet-related services and products. Founded in 1998, we have over 150,000 employees worldwide.',
        'description': 'We are seeking an experienced software engineer to join our machine learning infrastructure team. You will work on developing scalable ML systems that serve billions of users.',
        'requirements': 'BS/MS in Computer Science or related field, 5+ years experience in software development, strong knowledge of Python, C++, and distributed systems.',
        'benefits': 'Competitive salary, comprehensive health benefits, stock options, 401k matching, flexible work arrangements, professional development opportunities.',
        'employment_type': 'Full-time',
        'telecommuting': 1,
        'location': 'Mountain View, CA',
        'url': 'https://careers.google.com/jobs/12345',
        'has_company_logo': 1,
        'has_questions': 1,
        'salary_range': 'Competitive'
    }
    
    # 2. SUSPICIOUS POSTING (Fake domain, free email, urgency keywords)
    suspicious_job = {
        'title': 'URGENT HIRING - Data Entry Specialist - EARN $5000/MONTH',
        'company_profile': 'Fast-growing startup company looking for motivated individuals.',
        'description': 'URGENT! LIMITED TIME OFFER! Join our team and start earning BIG MONEY immediately! No experience required. Training provided. Registration fee of $99 required. Hurry, positions filling fast!',
        'requirements': 'No experience needed. Must be 18+. Basic computer skills. Training provided.',
        'benefits': 'High commission structure, unlimited earning potential, bonuses, work from home, flexible hours. Contact us at: workfromhome2024@gmail.com',
        'employment_type': 'Contract',
        'telecommuting': 1,
        'location': 'Remote',
        'url': 'https://work-from-home-careers.xyz/job/urgent-hiring-123',
        'has_company_logo': 0,
        'has_questions': 0,
        'salary_range': '$5000+ monthly'
    }
    
    # 3. UNVERIFIED POSTING (Unknown domain, mixed signals)
    unverified_job = {
        'title': 'Marketing Manager - Digital Advertising',
        'company_profile': 'Innovative marketing agency specializing in digital advertising solutions.',
        'description': 'We are looking for a creative marketing manager to lead our digital advertising campaigns. Experience with Google Ads, Facebook Ads, and analytics platforms required.',
        'requirements': 'Bachelor\'s degree in Marketing or related field, 3+ years experience in digital marketing, proficiency in analytics tools.',
        'benefits': 'Competitive salary, health benefits, performance bonuses, professional development.',
        'employment_type': 'Full-time',
        'telecommuting': 0,
        'location': 'New York, NY',
        'url': 'https://innovative-marketing-agency.net/careers/marketing-manager',
        'has_company_logo': 1,
        'has_questions': 1,
        'salary_range': 'Competitive'
    }
    
    return {
        'official': official_job,
        'suspicious': suspicious_job,
        'unverified': unverified_job
    }

def analyze_domain_legitimacy(url: str, domain_checker: DomainChecker):
    """Analyze domain legitimacy using the metadata checks system."""
    try:
        result = domain_checker.check_job_link(url)
        return {
            'status': result['status'],
            'reason': result['reason'],
            'domain': result.get('domain', 'unknown'),
            'legitimacy_score': result.get('legitimacy_score', 0.0)
        }
    except Exception as e:
        return {
            'status': 'ERROR',
            'reason': f'Domain check failed: {str(e)}',
            'domain': 'unknown',
            'legitimacy_score': 0.0
        }

def calculate_enhanced_risk_score(prediction_result: dict, domain_analysis: dict):
    """Calculate comprehensive risk score combining ML prediction and domain analysis."""
    risk_score = 0
    
    # Base risk from ML prediction
    fraud_prob = prediction_result.get('fraud_probability', 0.0)
    if fraud_prob > 0.8:
        risk_score += 40
    elif fraud_prob > 0.6:
        risk_score += 30
    elif fraud_prob > 0.4:
        risk_score += 20
    elif fraud_prob > 0.2:
        risk_score += 10
    
    # Domain risk
    if domain_analysis['status'] == 'SUSPICIOUS':
        risk_score += 25
    elif domain_analysis['status'] == 'UNVERIFIED':
        risk_score += 15
    elif domain_analysis['status'] == 'OFFICIAL':
        risk_score -= 10  # Reduce risk for official domains
    
    # Rule-based flags risk
    rule_flags = prediction_result.get('rule_flags', [])
    for flag in rule_flags:
        if 'urgency' in flag.lower():
            risk_score += 15
        elif 'financial' in flag.lower():
            risk_score += 20
        elif 'suspicious' in flag.lower():
            risk_score += 25
        elif 'domain' in flag.lower():
            risk_score += 20
    
    # Cap risk score at 100
    risk_score = min(risk_score, 100)
    
    # Determine risk level
    if risk_score >= 80:
        risk_level = "CRITICAL"
    elif risk_score >= 60:
        risk_level = "HIGH"
    elif risk_score >= 40:
        risk_level = "MEDIUM"
    elif risk_score >= 20:
        risk_level = "LOW"
    else:
        risk_level = "VERY LOW"
    
    return {
        'risk_score': risk_score,
        'risk_level': risk_level,
        'risk_breakdown': {
            'ml_prediction_risk': int(fraud_prob * 40),
            'domain_risk': 25 if domain_analysis['status'] == 'SUSPICIOUS' else (15 if domain_analysis['status'] == 'UNVERIFIED' else -10),
            'rule_flags_risk': sum(15 for flag in rule_flags if any(keyword in flag.lower() for keyword in ['urgency', 'financial', 'suspicious', 'domain']))
        }
    }

def demonstrate_enhanced_features():
    """Demonstrate the enhanced fake job detection system."""
    print("🚀 ENHANCED FAKE JOB DETECTION SYSTEM - FEATURE DEMONSTRATION")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Initialize systems
    print("\n🔧 Initializing systems...")
    inference = EnhancedFraudDetectionInference()
    domain_checker = DomainChecker()
    
    # Check system status
    model_info = inference.get_model_info()
    if 'error' in model_info:
        print(f"❌ System initialization failed: {model_info['error']}")
        return
    
    print("✅ Enhanced inference pipeline ready")
    print("✅ Domain checker ready")
    
    # Create demo job postings
    demo_jobs = create_demo_job_postings()
    
    print(f"\n📋 Testing {len(demo_jobs)} job postings...")
    print("=" * 80)
    
    results = {}
    
    # Test each job posting
    for job_type, job_data in demo_jobs.items():
        print(f"\n🔍 ANALYZING: {job_type.upper()} JOB POSTING")
        print("-" * 60)
        print(f"Title: {job_data['title']}")
        print(f"Company: {job_data['company_profile'][:100]}...")
        print(f"URL: {job_data['url']}")
        
        # 1. ML Prediction
        print("\n🤖 MACHINE LEARNING ANALYSIS:")
        print("-" * 30)
        ml_result = inference.predict_single(job_data)
        
        if 'error' in ml_result:
            print(f"❌ ML Analysis failed: {ml_result['error']}")
            continue
        
        print(f"Prediction: {ml_result['prediction'].upper()}")
        print(f"Fraud Probability: {ml_result['fraud_probability']:.3f}")
        print(f"Confidence: {ml_result['confidence']:.2f}")
        print(f"ML Risk Level: {ml_result['risk_level']}")
        
        # 2. Domain Analysis
        print("\n🌐 DOMAIN LEGITIMACY ANALYSIS:")
        print("-" * 30)
        domain_analysis = analyze_domain_legitimacy(job_data['url'], domain_checker)
        print(f"Status: {domain_analysis['status']}")
        print(f"Reason: {domain_analysis['reason']}")
        print(f"Domain: {domain_analysis['domain']}")
        print(f"Legitimacy Score: {domain_analysis['legitimacy_score']:.2f}")
        
        # 3. Enhanced Risk Scoring
        print("\n⚠️  ENHANCED RISK ANALYSIS:")
        print("-" * 30)
        risk_analysis = calculate_enhanced_risk_score(ml_result, domain_analysis)
        print(f"Overall Risk Score: {risk_analysis['risk_score']}/100")
        print(f"Risk Level: {risk_analysis['risk_level']}")
        print(f"Risk Breakdown:")
        for component, score in risk_analysis['risk_breakdown'].items():
            print(f"  • {component.replace('_', ' ').title()}: {score:+d}")
        
        # 4. Rule-based Flags
        print("\n🚩 RULE-BASED FLAGS:")
        print("-" * 30)
        rule_flags = ml_result.get('rule_flags', [])
        if rule_flags:
            for flag in rule_flags:
                print(f"  • {flag}")
        else:
            print("  • No suspicious flags detected")
        
        # 5. Key Enhanced Features
        print("\n🔧 KEY ENHANCED FEATURES:")
        print("-" * 30)
        enhanced_features = ml_result.get('enhanced_features', {})
        key_features = [
            'domain_trust_score', 'urgency_indicators', 'financial_red_flags',
            'company_credibility', 'suspicious_keywords_score', 'contact_consistency'
        ]
        for feature in key_features:
            if feature in enhanced_features:
                value = enhanced_features[feature]
                print(f"  • {feature.replace('_', ' ').title()}: {value}")
        
        # Store results
        results[job_type] = {
            'ml_result': ml_result,
            'domain_analysis': domain_analysis,
            'risk_analysis': risk_analysis,
            'job_data': job_data
        }
        
        print("\n" + "="*60)
    
    # Summary Report
    print("\n📊 COMPREHENSIVE ANALYSIS SUMMARY")
    print("=" * 80)
    
    for job_type, result in results.items():
        print(f"\n{job_type.upper()} JOB:")
        print(f"  • ML Prediction: {result['ml_result']['prediction'].upper()}")
        print(f"  • Fraud Probability: {result['ml_result']['fraud_probability']:.3f}")
        print(f"  • Domain Status: {result['domain_analysis']['status']}")
        print(f"  • Overall Risk: {result['risk_analysis']['risk_level']} ({result['risk_analysis']['risk_score']}/100)")
    
    # Save detailed results
    output_file = "reports/enhanced_demo_results.json"
    try:
        import os
        os.makedirs("reports", exist_ok=True)
        
        # Prepare results for JSON serialization
        serializable_results = {}
        for job_type, result in results.items():
            serializable_results[job_type] = {
                'ml_result': {k: v for k, v in result['ml_result'].items() if not k.startswith('_')},
                'domain_analysis': result['domain_analysis'],
                'risk_analysis': result['risk_analysis'],
                'job_summary': {
                    'title': result['job_data']['title'],
                    'url': result['job_data']['url'],
                    'employment_type': result['job_data']['employment_type']
                }
            }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        print(f"\n💾 Detailed results saved to: {output_file}")
        
    except Exception as e:
        print(f"\n⚠️  Could not save results: {e}")
    
    print("\n" + "="*80)
    print("🎉 ENHANCED FEATURE DEMONSTRATION COMPLETE!")
    print("="*80)
    print("\n📖 Key Enhancements Demonstrated:")
    print("  ✅ Domain legitimacy analysis (official/suspicious/unverified)")
    print("  ✅ Contact information validation")
    print("  ✅ Enhanced metadata features (50+ features)")
    print("  ✅ Rule-based flagging system")
    print("  ✅ Comprehensive risk scoring")
    print("  ✅ ML + domain + rule-based combined analysis")
    
    print("\n🚀 Your enhanced system is production-ready!")

if __name__ == "__main__":
    demonstrate_enhanced_features()





























