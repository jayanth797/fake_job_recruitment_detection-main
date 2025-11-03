#!/usr/bin/env python3
"""
Test Script for Production Deployment System
============================================

This script tests the basic functionality of the production deployment system
to ensure all components can be imported and initialized correctly.
"""

import os
import sys
import traceback

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing module imports...")
    
    try:
        # Test enhanced features
        from enhanced_features import EnhancedFeatureEngineer
        print("✅ EnhancedFeatureEngineer imported successfully")
        
        # Test training pipeline
        from enhanced_train_pipeline import EnhancedFraudDetectionTrainer
        print("✅ EnhancedFraudDetectionTrainer imported successfully")
        
        # Test inference pipeline
        from enhanced_inference import EnhancedFraudDetectionInference
        print("✅ EnhancedFraudDetectionInference imported successfully")
        
        # Test production deployment
        from production_deployment import ProductionDeployment
        print("✅ ProductionDeployment imported successfully")
        
        # Test metadata checks
        from metadata_checks import DomainChecker
        print("✅ DomainChecker imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"❌ Unexpected error during import: {e}")
        traceback.print_exc()
        return False

def test_feature_engineer():
    """Test the enhanced feature engineer."""
    print("\n🔧 Testing EnhancedFeatureEngineer...")
    
    try:
        from enhanced_features import EnhancedFeatureEngineer
        
        # Initialize
        feature_engineer = EnhancedFeatureEngineer()
        print("✅ Feature engineer initialized")
        
        # Test feature summary
        summary = feature_engineer.get_feature_summary()
        print(f"✅ Feature summary generated: {summary.get('total_features', 'Unknown')} total features")
        
        # Test sample feature engineering
        sample_job = {
            'title': 'Test Job',
            'company_profile': 'Test company',
            'description': 'Test description',
            'requirements': 'Test requirements',
            'benefits': 'Test benefits',
            'url': 'https://test.com/job',
            'employment_type': 'Full-time',
            'telecommuting': 1,
            'has_company_logo': 1
        }
        
        features = feature_engineer.engineer_features(sample_job)
        print(f"✅ Sample features generated: {len(features)} features")
        
        return True
        
    except Exception as e:
        print(f"❌ Feature engineer test failed: {e}")
        traceback.print_exc()
        return False

def test_domain_checker():
    """Test the domain checker."""
    print("\n🌐 Testing DomainChecker...")
    
    try:
        from metadata_checks import DomainChecker
        
        # Initialize
        checker = DomainChecker()
        print("✅ Domain checker initialized")
        
        # Test domain checking
        test_urls = [
            "https://google.com/jobs",
            "https://suspicious-startup.xyz/job",
            "https://legitimate-company.com/careers"
        ]
        
        for url in test_urls:
            result = checker.check_job_link(url)
            print(f"✅ {url}: {result['status']} - {result['reason']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Domain checker test failed: {e}")
        traceback.print_exc()
        return False

def test_production_deployment():
    """Test the production deployment system."""
    print("\n🚀 Testing ProductionDeployment...")
    
    try:
        from production_deployment import ProductionDeployment
        
        # Initialize with test config
        deployment = ProductionDeployment("config/test_config.json")
        print("✅ Production deployment initialized")
        
        # Test directory creation
        if os.path.exists("config"):
            print("✅ Config directory created")
        if os.path.exists("logs"):
            print("✅ Logs directory created")
        if os.path.exists("reports"):
            print("✅ Reports directory created")
        
        # Test configuration loading
        config = deployment.config
        print(f"✅ Configuration loaded: {len(config)} sections")
        
        return True
        
    except Exception as e:
        print(f"❌ Production deployment test failed: {e}")
        traceback.print_exc()
        return False

def test_file_structure():
    """Test that all required files exist."""
    print("\n📁 Testing file structure...")
    
    required_files = [
        "enhanced_features.py",
        "enhanced_train_pipeline.py", 
        "enhanced_inference.py",
        "metadata_checks.py",
        "production_deployment.py",
        "requirements.txt"
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file} exists")
        else:
            print(f"❌ {file} missing")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("✅ All required files present")
        return True

def main():
    """Run all tests."""
    print("🧪 PRODUCTION DEPLOYMENT SYSTEM TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Module Imports", test_imports),
        ("Feature Engineer", test_feature_engineer),
        ("Domain Checker", test_domain_checker),
        ("Production Deployment", test_production_deployment)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Production deployment system is ready.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
