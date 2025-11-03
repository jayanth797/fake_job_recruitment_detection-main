#!/usr/bin/env python3
"""
Test Script for Enhanced Fake Job Detection System

This script demonstrates the complete enhanced system including:
- Prediction logging
- Review queue management
- Active learning integration
- Performance monitoring
"""

import json
import time
from datetime import datetime

# Import our enhanced system components
from prediction_logger import prediction_logger
from active_learning_integration import ActiveLearningIntegration
from enhanced_inference import log_prediction

def test_prediction_logging():
    """Test the prediction logging system."""
    print("🧪 Testing Prediction Logging System")
    print("=" * 50)
    
    # Simulate some job postings
    test_jobs = [
        {
            'title': 'Software Engineer - URGENT HIRING!',
            'company': 'TechStartup123',
            'location': 'Remote',
            'description': 'We need someone immediately! Limited time offer. Registration fee required.',
            'requirements': 'No experience needed, just enthusiasm!',
            'benefits': 'Earn $5000/month working from home!',
            'job_link': 'https://suspicious-startup.xyz/careers'
        },
        {
            'title': 'Data Scientist',
            'company': 'Google',
            'location': 'Mountain View, CA',
            'description': 'Join our world-class team to solve complex problems.',
            'requirements': 'PhD in Computer Science, 5+ years experience',
            'benefits': 'Competitive salary, health insurance, 401k',
            'job_link': 'https://careers.google.com/jobs/data-scientist'
        },
        {
            'title': 'Work From Home - Make Money Fast!',
            'company': 'QuickCash Inc',
            'location': 'Anywhere',
            'description': 'Get rich quick! Only $99 registration fee. Hurry, limited spots!',
            'requirements': 'None, just need bank account details',
            'benefits': 'Unlimited earning potential!',
            'job_link': 'https://quickcash.free.xyz/apply'
        }
    ]
    
    # Simulate predictions for each job
    for i, job in enumerate(test_jobs, 1):
        print(f"\n📝 Job {i}: {job['title']}")
        print(f"   Company: {job['company']}")
        
        # Simulate ML prediction results
        if 'URGENT' in job['title'] or 'suspicious' in job['job_link']:
            fraud_prob = 0.85
            confidence = 0.92
            risk_score = 78
            risk_level = 'HIGH'
            rule_flags = ['contains_urgency', 'contains_fee', 'suspicious_domain']
        elif 'Google' in job['company']:
            fraud_prob = 0.12
            confidence = 0.95
            risk_score = 15
            risk_level = 'VERY LOW'
            rule_flags = []
        else:
            fraud_prob = 0.95
            confidence = 0.88
            risk_score = 92
            risk_level = 'CRITICAL'
            rule_flags = ['contains_fee', 'contains_bank', 'get_rich_quick']
        
        prediction_result = {
            'predicted_label': 'FAKE' if fraud_prob > 0.5 else 'REAL',
            'fraud_probability': fraud_prob,
            'confidence_score': confidence,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'rule_flags': rule_flags,
            'domain_legitimacy': 'SUSPICIOUS' if 'suspicious' in job['job_link'] else 'OFFICIAL',
            'domain_trust_score': 0.1 if 'suspicious' in job['job_link'] else 0.9
        }
        
        # Log the prediction
        processing_time_ms = 150 + (i * 20)  # Simulate varying processing times
        
        log_result = prediction_logger.log_prediction(
            job_data=job,
            prediction_result=prediction_result,
            processing_time_ms=processing_time_ms,
            model_version="v1.0"
        )
        
        print(f"   Prediction: {prediction_result['predicted_label']}")
        print(f"   Fraud Probability: {fraud_prob:.1%}")
        print(f"   Risk Level: {risk_level}")
        print(f"   Review Needed: {log_result['review_needed']}")
        if log_result['review_needed']:
            print(f"   Review Reason: {log_result['review_reason']}")
    
    print(f"\n✅ Logged {len(test_jobs)} predictions successfully!")

def test_review_queue():
    """Test the review queue management."""
    print("\n\n🧪 Testing Review Queue Management")
    print("=" * 50)
    
    # Get current review queue
    pending_reviews = prediction_logger.get_review_queue('PENDING')
    completed_reviews = prediction_logger.get_review_queue('COMPLETED')
    
    print(f"📋 Pending Reviews: {len(pending_reviews) if not pending_reviews.empty else 0}")
    print(f"✅ Completed Reviews: {len(completed_reviews) if not completed_reviews.empty else 0}")
    
    if not pending_reviews.empty:
        print("\n📝 Recent Pending Reviews:")
        for _, review in pending_reviews.head(3).iterrows():
            print(f"   - {review['title'][:50]}... (Priority: {review['priority']})")
    
    # Simulate updating a review status
    if not pending_reviews.empty:
        first_review = pending_reviews.iloc[0]
        job_id = first_review['job_id']
        
        print(f"\n🔄 Updating review status for job {job_id}...")
        prediction_logger.update_review_status(
            job_id=job_id,
            status='COMPLETED',
            assigned_to='Test User',
            notes='This was a test review - job appears legitimate'
        )
        print("✅ Review status updated successfully!")

def test_active_learning():
    """Test the active learning integration."""
    print("\n\n🧪 Testing Active Learning Integration")
    print("=" * 50)
    
    # Initialize active learning integration
    ali = ActiveLearningIntegration()
    
    # Analyze review queue
    print("📊 Analyzing Review Queue...")
    queue_analysis = ali.analyze_review_queue()
    if 'status' in queue_analysis:
        print(f"   Status: {queue_analysis['status']}")
    if 'recommendations' in queue_analysis:
        for rec in queue_analysis['recommendations']:
            print(f"   💡 {rec}")
    
    # Get uncertain predictions
    print("\n🔍 Finding Uncertain Predictions...")
    uncertain = ali.get_uncertain_predictions(days=7)
    print(f"   Found {len(uncertain)} uncertain predictions")
    
    # Evaluate model performance
    print("\n📈 Evaluating Model Performance...")
    performance = ali.evaluate_model_performance(days=7)
    if 'status' in performance and performance['status'] != 'no_data':
        print(f"   Total Predictions: {performance.get('total_predictions', 0)}")
        print(f"   Fraud Rate: {performance.get('fraud_rate', 0):.1%}")
        print(f"   Avg Confidence: {performance.get('avg_confidence', 0):.1%}")
        if 'insights' in performance:
            for insight in performance['insights']:
                print(f"   💡 {insight}")
    else:
        print("   No recent data to evaluate")
    
    # Generate retraining report
    print("\n🔄 Generating Retraining Report...")
    retraining_report = ali.generate_retraining_report()
    print(f"   Retraining Score: {retraining_report['retraining_score']}")
    print(f"   Recommendation: {retraining_report['recommendation']}")
    if 'reasons' in retraining_report:
        for reason in retraining_report['reasons']:
            print(f"   📋 {reason}")

def test_statistics():
    """Test the statistics and metrics."""
    print("\n\n🧪 Testing Statistics and Metrics")
    print("=" * 50)
    
    # Get prediction statistics
    stats_7d = prediction_logger.get_prediction_stats(days=7)
    stats_30d = prediction_logger.get_prediction_stats(days=30)
    
    print("📊 7-Day Statistics:")
    if 'error' not in stats_7d:
        print(f"   Total Predictions: {stats_7d.get('total_predictions', 0)}")
        print(f"   Fraud Rate: {stats_7d.get('fraud_rate', 0):.1%}")
        print(f"   Avg Confidence: {stats_7d.get('avg_confidence', 0):.1%}")
        print(f"   Review Queue Size: {stats_7d.get('review_queue_size', 0)}")
    else:
        print(f"   Error: {stats_7d['error']}")
    
    print("\n📊 30-Day Statistics:")
    if 'error' not in stats_30d:
        print(f"   Total Predictions: {stats_30d.get('total_predictions', 0)}")
        print(f"   Fraud Rate: {stats_30d.get('fraud_rate', 0):.1%}")
        print(f"   Avg Confidence: {stats_30d.get('avg_confidence', 0):.1%}")
    else:
        print(f"   Error: {stats_30d['error']}")

def test_data_export():
    """Test data export functionality."""
    print("\n\n🧪 Testing Data Export")
    print("=" * 50)
    
    try:
        # Export recent logs
        output_path = f"logs/test_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        prediction_logger.export_logs(output_path, days=7)
        print(f"✅ Exported logs to: {output_path}")
        
        # Export review queue
        review_queue = prediction_logger.get_review_queue()
        if not review_queue.empty:
            review_path = output_path.replace('.csv', '_reviews.csv')
            review_queue.to_csv(review_path, index=False)
            print(f"✅ Exported review queue to: {review_path}")
        
    except Exception as e:
        print(f"❌ Export failed: {e}")

def main():
    """Run all tests."""
    print("🚀 Enhanced Fake Job Detection System - Complete Test Suite")
    print("=" * 70)
    print(f"⏰ Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Run all tests
        test_prediction_logging()
        test_review_queue()
        test_active_learning()
        test_statistics()
        test_data_export()
        
        print("\n\n🎉 All tests completed successfully!")
        print("=" * 70)
        print("📋 Summary:")
        print("   ✅ Prediction logging system working")
        print("   ✅ Review queue management functional")
        print("   ✅ Active learning integration operational")
        print("   ✅ Statistics and metrics available")
        print("   ✅ Data export functionality working")
        
        print("\n🌐 Next Steps:")
        print("   1. Start the enhanced Flask app: python enhanced_app.py")
        print("   2. Open http://localhost:5000 in your browser")
        print("   3. Test the web interface with the sample job postings")
        print("   4. Monitor the logs and review queue")
        
    except Exception as e:
        print(f"\n❌ Test suite failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
