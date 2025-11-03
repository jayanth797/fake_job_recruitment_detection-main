#!/usr/bin/env python3
"""
Integration Example: Metadata Checks + Fake Job Detection
========================================================

This script demonstrates how to integrate the metadata_checks.py module
with the existing enhanced fake job detection system to provide
comprehensive fraud detection.
"""

from metadata_checks import DomainChecker, check_job_link
from example_usage import EnhancedFraudDetectionPipeline
import json

class ComprehensiveFraudDetector:
    """Combines domain checking with content-based fake job detection."""
    
    def __init__(self):
        """Initialize both detection systems."""
        # Initialize domain checker
        self.domain_checker = DomainChecker()
        
        # Initialize content-based detector
        try:
            self.content_detector = EnhancedFraudDetectionPipeline(
                model_path='models/best_model.joblib',
                threshold_path='models/balanced_threshold.json',
                feature_info_path='models/feature_info.joblib'
            )
            print("✓ Content-based detector loaded successfully")
        except Exception as e:
            print(f"⚠ Content-based detector not available: {e}")
            self.content_detector = None
        
        print("✓ Domain checker loaded successfully")
        print(f"✓ Comprehensive fraud detector initialized")
    
    def analyze_job_posting(self, job_data: dict) -> dict:
        """
        Comprehensive analysis of a job posting.
        
        Args:
            job_data: Dictionary containing job information including 'url' field
            
        Returns:
            Comprehensive analysis results
        """
        results = {
            "job_data": job_data,
            "domain_analysis": None,
            "content_analysis": None,
            "overall_risk": "UNKNOWN",
            "recommendations": []
        }
        
        # 1. Domain Analysis
        if 'url' in job_data and job_data['url']:
            try:
                domain_result = self.domain_checker.check_job_link(job_data['url'])
                results["domain_analysis"] = domain_result
                
                # Add domain-based recommendations
                if domain_result['status'] == 'suspicious':
                    results["recommendations"].append(
                        f"⚠️  Domain '{domain_result['domain']}' shows suspicious patterns: {domain_result['reason']}"
                    )
                elif domain_result['status'] == 'unverified':
                    results["recommendations"].append(
                        f"❓ Domain '{domain_result['domain']}' is not verified - proceed with caution"
                    )
                elif domain_result['status'] == 'official':
                    results["recommendations"].append(
                        f"✅ Domain '{domain_result['domain']}' is verified as official"
                    )
                    
            except Exception as e:
                results["domain_analysis"] = {
                    "error": str(e),
                    "status": "error"
                }
                results["recommendations"].append(f"❌ Error analyzing domain: {e}")
        
        # 2. Content Analysis
        if self.content_detector:
            try:
                content_result = self.content_detector.predict(job_data)
                results["content_analysis"] = content_result
                
                # Add content-based recommendations
                if content_result['prediction'] == 'fake':
                    results["recommendations"].append(
                        f"🚨 Content analysis indicates this is likely a FAKE job posting (confidence: {content_result['confidence']:.2f})"
                    )
                    if content_result['rule_flags']:
                        results["recommendations"].append(
                            f"🚩 Suspicious content patterns detected: {', '.join(content_result['rule_flags'])}"
                        )
                elif content_result['prediction'] == 'real':
                    results["recommendations"].append(
                        f"✅ Content analysis indicates this appears to be a legitimate job posting"
                    )
                
                # Add risk level information
                if content_result['risk_level'] in ['HIGH', 'MEDIUM']:
                    results["recommendations"].append(
                        f"⚠️  High risk level: {content_result['risk_level']}"
                    )
                    
            except Exception as e:
                results["content_analysis"] = {
                    "error": str(e),
                    "prediction": "error"
                }
                results["recommendations"].append(f"❌ Error analyzing content: {e}")
        
        # 3. Overall Risk Assessment
        results["overall_risk"] = self._calculate_overall_risk(results)
        
        # 4. Final Recommendations
        results["recommendations"].extend(self._generate_final_recommendations(results))
        
        return results
    
    def _calculate_overall_risk(self, results: dict) -> str:
        """Calculate overall risk based on domain and content analysis."""
        risk_score = 0
        
        # Domain risk scoring
        if results["domain_analysis"]:
            domain_status = results["domain_analysis"].get('status', 'unknown')
            if domain_status == 'suspicious':
                risk_score += 3
            elif domain_status == 'unverified':
                risk_score += 1
            elif domain_status == 'official':
                risk_score += 0
        
        # Content risk scoring
        if results["content_analysis"]:
            content_prediction = results["content_analysis"].get('prediction', 'unknown')
            if content_prediction == 'fake':
                risk_score += 4
            elif content_prediction == 'real':
                risk_score += 0
            
            # Add risk level scoring
            risk_level = results["content_analysis"].get('risk_level', 'UNKNOWN')
            if risk_level == 'HIGH':
                risk_score += 2
            elif risk_level == 'MEDIUM':
                risk_score += 1
        
        # Determine overall risk
        if risk_score >= 6:
            return "CRITICAL"
        elif risk_score >= 4:
            return "HIGH"
        elif risk_score >= 2:
            return "MEDIUM"
        elif risk_score >= 1:
            return "LOW"
        else:
            return "VERY LOW"
    
    def _generate_final_recommendations(self, results: dict) -> list:
        """Generate final recommendations based on analysis."""
        recommendations = []
        
        # Overall risk recommendations
        overall_risk = results["overall_risk"]
        if overall_risk == "CRITICAL":
            recommendations.append("🚨 CRITICAL RISK: This job posting shows multiple red flags. DO NOT proceed.")
        elif overall_risk == "HIGH":
            recommendations.append("⚠️  HIGH RISK: Exercise extreme caution. Verify through official channels.")
        elif overall_risk == "MEDIUM":
            recommendations.append("⚠️  MEDIUM RISK: Proceed with caution and verify details.")
        elif overall_risk == "LOW":
            recommendations.append("✅ LOW RISK: This appears safe but always verify important details.")
        elif overall_risk == "VERY LOW":
            recommendations.append("✅ VERY LOW RISK: This appears to be a legitimate opportunity.")
        
        # General safety tips
        recommendations.append("🔒 Always verify company details through official websites")
        recommendations.append("💰 Never pay fees or provide bank details for job applications")
        recommendations.append("📧 Be cautious of urgent hiring or limited-time offers")
        
        return recommendations

def main():
    """Demonstrate the comprehensive fraud detection system."""
    print("Comprehensive Fake Job Detection System")
    print("=" * 50)
    
    # Initialize the comprehensive detector
    detector = ComprehensiveFraudDetector()
    
    # Test cases with URLs
    test_cases = [
        {
            'title': 'Senior Software Engineer - URGENT HIRING',
            'company_profile': 'Fast-growing tech startup',
            'description': 'Join our team and earn big money! Limited time offer. Send your bank details for direct deposit.',
            'requirements': 'No experience needed. Just need computer and internet.',
            'benefits': 'High commission, bonuses, training provided',
            'employment_type': 'Contract',
            'telecommuting': 1,
            'location': 'Remote',
            'url': 'https://fake-tech-startup-careers.xyz/job/123'
        },
        {
            'title': 'Data Scientist at Google',
            'company_profile': 'Google is a multinational technology company',
            'description': 'We are looking for experienced data scientists to join our team.',
            'requirements': 'PhD in Computer Science, 5+ years experience in ML/AI.',
            'benefits': 'Competitive salary, comprehensive benefits, stock options.',
            'employment_type': 'Full-time',
            'telecommuting': 1,
            'location': 'Mountain View, CA',
            'url': 'https://jobs.google.com/job/456'
        },
        {
            'title': 'Marketing Manager - Work from Home',
            'company_profile': 'Established marketing company',
            'description': 'Join our marketing team and earn commission on sales. Training provided.',
            'requirements': 'Basic marketing knowledge, good communication skills.',
            'benefits': 'Commission-based pay, flexible hours, training.',
            'employment_type': 'Part-time',
            'telecommuting': 1,
            'location': 'Remote',
            'url': 'https://legitimate-marketing.com/careers/job/789'
        }
    ]
    
    # Analyze each test case
    for i, test_case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"TEST CASE {i+1}: {test_case['title']}")
        print(f"{'='*60}")
        
        # Perform comprehensive analysis
        analysis = detector.analyze_job_posting(test_case)
        
        # Display results
        print(f"Overall Risk: {analysis['overall_risk']}")
        
        # Domain analysis
        if analysis['domain_analysis']:
            domain = analysis['domain_analysis']
            print(f"\n🌐 Domain Analysis:")
            print(f"  Status: {domain.get('status', 'unknown').upper()}")
            print(f"  Domain: {domain.get('domain', 'unknown')}")
            print(f"  Reason: {domain.get('reason', 'No reason provided')}")
            if 'confidence' in domain:
                print(f"  Confidence: {domain['confidence']:.2f}")
        
        # Content analysis
        if analysis['content_analysis']:
            content = analysis['content_analysis']
            print(f"\n📝 Content Analysis:")
            print(f"  Prediction: {content.get('prediction', 'unknown').upper()}")
            print(f"  Fraud Probability: {content.get('fraud_probability', 0):.3f}")
            print(f"  Risk Level: {content.get('risk_level', 'UNKNOWN')}")
            if 'rule_flags' in content and content['rule_flags']:
                print(f"  Rule Flags: {', '.join(content['rule_flags'])}")
        
        # Recommendations
        print(f"\n💡 Recommendations:")
        for rec in analysis['recommendations']:
            print(f"  {rec}")
    
    print(f"\n{'='*60}")
    print("COMPREHENSIVE ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print("This system combines:")
    print("  ✅ Domain verification and suspicious pattern detection")
    print("  ✅ Content-based fraud detection using ML")
    print("  ✅ Rule-based flagging for obvious fraud patterns")
    print("  ✅ Overall risk assessment and actionable recommendations")

if __name__ == "__main__":
    main()
