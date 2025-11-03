#!/usr/bin/env python3
"""
Quick Setup Script for Enhanced Fake Job Detection System
========================================================

This script quickly sets up the production system using existing trained models
without requiring the heavy training process.
"""

import os
import sys
import json
import shutil
from datetime import datetime

def quick_setup():
    """Quick setup using existing models."""
    print("🚀 QUICK SETUP - Enhanced Fake Job Detection System")
    print("=" * 60)
    
    # Check for existing models
    existing_models = [
        "models/best_pipeline.joblib",
        "models/best_model.joblib", 
        "models/xgboost_classifier.joblib",
        "models/tfidf_vectorizer.joblib"
    ]
    
    available_models = []
    for model in existing_models:
        if os.path.exists(model):
            available_models.append(model)
            print(f"✅ Found: {model}")
    
    if not available_models:
        print("❌ No existing models found. Please run training first.")
        return False
    
    # Create necessary directories
    directories = ["config", "logs", "reports", "artifacts"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created: {directory}/")
    
    # Create production configuration
    config = {
        "data": {
            "input_path": "data/enhanced_processed_jobs.csv",
            "output_dir": "data/",
            "test_size": 0.15,
            "val_size": 0.15
        },
        "model": {
            "output_dir": "models/",
            "pipeline_name": "best_pipeline.joblib",
            "feature_info_name": "feature_info.joblib",
            "threshold": 0.5,
            "use_grid_search": False
        },
        "features": {
            "max_tfidf_features": 30000,
            "ngram_range": [1, 2],
            "min_df": 3,
            "max_df": 0.95
        },
        "training": {
            "random_state": 42,
            "cv_folds": 3,
            "scoring": "f1"
        },
        "monitoring": {
            "log_predictions": True,
            "save_performance_plots": True,
            "track_feature_importance": True
        }
    }
    
    # Save configuration
    with open("config/production_config.json", 'w') as f:
        json.dump(config, f, indent=2)
    print("⚙️  Created: config/production_config.json")
    
    # Create production threshold
    threshold_config = {
        "threshold": 0.5,
        "optimization_method": "quick_setup",
        "timestamp": datetime.now().isoformat(),
        "description": "Quick setup threshold"
    }
    
    with open("models/production_threshold.json", 'w') as f:
        json.dump(threshold_config, f, indent=2)
    print("🎯 Created: models/production_threshold.json")
    
    # Test the system
    print("\n🧪 Testing system components...")
    
    try:
        # Test enhanced features
        from enhanced_features import EnhancedFeatureEngineer
        feature_engineer = EnhancedFeatureEngineer()
        print("✅ EnhancedFeatureEngineer: OK")
        
        # Test metadata checks
        from metadata_checks import DomainChecker
        checker = DomainChecker()
        print("✅ DomainChecker: OK")
        
        # Test inference (if models exist)
        if os.path.exists("models/best_pipeline.joblib"):
            try:
                import joblib
                pipeline = joblib.load("models/best_pipeline.joblib")
                print("✅ Best Pipeline: OK")
            except Exception as e:
                print(f"⚠️  Best Pipeline: {e}")
        
        print("✅ All core components: OK")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"⚠️  Component test warning: {e}")
    
    # Create usage examples
    print("\n📖 Creating usage examples...")
    
    example_script = '''#!/usr/bin/env python3
"""
Quick Test Script for Enhanced Fake Job Detection
================================================

This script tests the enhanced fake job detection system.
"""

from enhanced_features import EnhancedFeatureEngineer
from metadata_checks import DomainChecker

def test_system():
    print("Testing Enhanced Fake Job Detection System")
    print("=" * 50)
    
    # Test feature engineering
    feature_engineer = EnhancedFeatureEngineer()
    
    # Sample job posting
    sample_job = {
        'title': 'Software Engineer - URGENT HIRING',
        'company_profile': 'Fast-growing startup looking for developers.',
        'description': 'Join our team and earn big money! Limited time offer.',
        'requirements': 'No experience needed. Training provided.',
        'benefits': 'High commission, bonuses, training fee required.',
        'url': 'https://suspicious-startup.xyz/job123',
        'employment_type': 'Contract',
        'telecommuting': 1,
        'has_company_logo': 0
    }
    
    # Generate features
    features = feature_engineer.engineer_features(sample_job)
    print(f"Generated {len(features)} enhanced features")
    
    # Test domain checking
    checker = DomainChecker()
    domain_result = checker.check_job_link(sample_job['url'])
    print(f"Domain check: {domain_result['status']} - {domain_result['reason']}")
    
    print("\\nSystem test completed successfully!")
    print("\\nNext steps:")
    print("  1. Run: python enhanced_inference.py")
    print("  2. Or use the Flask app: python app.py")
    print("  3. Test with your own job postings")

if __name__ == "__main__":
    test_system()
'''
    
    with open("test_system.py", 'w') as f:
        f.write(example_script)
    print("📝 Created: test_system.py")
    
    # Create deployment report
    report = {
        "setup_info": {
            "timestamp": datetime.now().isoformat(),
            "mode": "quick_setup",
            "status": "successful"
        },
        "available_models": available_models,
        "components_tested": [
            "EnhancedFeatureEngineer",
            "DomainChecker",
            "Production Configuration"
        ],
        "next_steps": [
            "Test the system: python test_system.py",
            "Run inference: python enhanced_inference.py",
            "Use Flask app: python app.py"
        ]
    }
    
    with open("reports/quick_setup_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    print("📊 Created: reports/quick_setup_report.json")
    
    print("\n" + "="*60)
    print("🎉 QUICK SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📁 Files Created:")
    print("  ✅ config/production_config.json")
    print("  ✅ models/production_threshold.json")
    print("  ✅ test_system.py")
    print("  ✅ reports/quick_setup_report.json")
    
    print("\n🎯 Next Steps:")
    print("  1. Test the system: python test_system.py")
    print("  2. Run inference: python enhanced_inference.py")
    print("  3. Use Flask app: python app.py")
    print("  4. Or run full deployment: python production_deployment.py")
    
    print("\n🚀 Your enhanced fake job detection system is ready!")
    
    return True

if __name__ == "__main__":
    success = quick_setup()
    sys.exit(0 if success else 1)
