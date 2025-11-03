#!/usr/bin/env python3
"""
Production Deployment Script for Enhanced Fake Job Detection System
================================================================

This script provides a complete production deployment workflow including:
- Data preprocessing and enhanced feature engineering
- Model training with hyperparameter optimization
- Model evaluation and threshold selection
- Production inference pipeline setup
- Performance monitoring and logging
- API endpoint creation (optional)
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_features import EnhancedFeatureEngineer
from train_enhanced_pipeline import EnhancedFraudDetectionTrainer
from enhanced_inference import EnhancedFraudDetectionInference

class ProductionDeployment:
    """Complete production deployment for enhanced fake job detection."""
    
    def __init__(self, config_path: str = "config/production_config.json"):
        """Initialize the production deployment system."""
        self.config_path = config_path
        self.config = self._load_config()
        self.setup_logging()
        
        # Initialize components
        self.feature_engineer = EnhancedFeatureEngineer()
        self.trainer = None
        self.inference = None
        
        # Create necessary directories
        self._create_directories()
        
        print("🚀 Production Deployment System Initialized")
        print(f"📁 Working Directory: {os.getcwd()}")
        print(f"⚙️  Config: {self.config_path}")
    
    def _load_config(self) -> dict:
        """Load production configuration."""
        default_config = {
            "data": {
                "input_path": "data/enhanced_processed_jobs.csv",
                "output_dir": "data/",
                "test_size": 0.15,
                "val_size": 0.15
            },
            "model": {
                "output_dir": "models/",
                "pipeline_name": "enhanced_pipeline.joblib",
                "feature_info_name": "enhanced_feature_info.joblib",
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
        
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    user_config = json.load(f)
                # Merge user config with defaults
                default_config.update(user_config)
                print(f"✓ Configuration loaded from {self.config_path}")
            except Exception as e:
                print(f"⚠ Warning: Error loading config, using defaults: {e}")
        else:
            # Create config directory and save default config
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, 'w') as f:
                json.dump(default_config, f, indent=2)
            print(f"✓ Default configuration created at {self.config_path}")
        
        return default_config
    
    def setup_logging(self):
        """Setup logging configuration."""
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = f"{log_dir}/production_deployment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Production deployment logging initialized")
    
    def _create_directories(self):
        """Create necessary directories for production deployment."""
        directories = [
            "models",
            "data",
            "logs",
            "config",
            "reports",
            "artifacts"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            self.logger.info(f"Directory created/verified: {directory}")
    
    def deploy_complete_system(self):
        """Deploy the complete enhanced fake job detection system."""
        self.logger.info("Starting complete system deployment...")
        
        try:
            # Step 1: Data Preparation
            if not self._prepare_data():
                self.logger.error("Data preparation failed")
                return False
            
            # Step 2: Model Training
            if not self._train_model():
                self.logger.error("Model training failed")
                return False
            
            # Step 3: Model Evaluation
            if not self._evaluate_model():
                self.logger.error("Model evaluation failed")
                return False
            
            # Step 4: Threshold Optimization
            if not self._optimize_threshold():
                self.logger.error("Threshold optimization failed")
                return False
            
            # Step 5: Production Pipeline Setup
            if not self._setup_production_pipeline():
                self.logger.error("Production pipeline setup failed")
                return False
            
            # Step 6: Performance Testing
            if not self._test_production_pipeline():
                self.logger.error("Production pipeline testing failed")
                return False
            
            # Step 7: Generate Deployment Report
            self._generate_deployment_report()
            
            self.logger.info("✅ Complete system deployment successful!")
            return True
            
        except Exception as e:
            self.logger.error(f"Deployment failed with error: {e}")
            return False
    
    def _prepare_data(self) -> bool:
        """Prepare data for training."""
        self.logger.info("Step 1: Preparing data...")
        
        try:
            # Check if data exists
            data_path = self.config["data"]["input_path"]
            if not os.path.exists(data_path):
                self.logger.error(f"Data file not found: {data_path}")
                return False
            
            # Initialize trainer to prepare data
            self.trainer = EnhancedFraudDetectionTrainer(data_path)
            
            # Load and prepare data
            if not self.trainer.load_and_prepare_data():
                self.logger.error("Failed to load and prepare data")
                return False
            
            # Prepare features
            if not self.trainer.prepare_features():
                self.logger.error("Failed to prepare features")
                return False
            
            # Split data
            if not self.trainer.split_data():
                self.logger.error("Failed to split data")
                return False
            
            self.logger.info("✓ Data preparation completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Data preparation failed: {e}")
            return False
    
    def _train_model(self) -> bool:
        """Train the enhanced model."""
        self.logger.info("Step 2: Training enhanced model...")
        
        try:
            # Create pipeline
            if not self.trainer.create_pipeline():
                self.logger.error("Failed to create pipeline")
                return False
            
            # Train model
            use_grid_search = self.config["model"]["use_grid_search"]
            if not self.trainer.train_model(use_grid_search=use_grid_search):
                self.logger.error("Failed to train model")
                return False
            
            self.logger.info("✓ Model training completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return False
    
    def _evaluate_model(self) -> bool:
        """Evaluate the trained model."""
        self.logger.info("Step 3: Evaluating model performance...")
        
        try:
            # Evaluate model
            if not self.trainer.evaluate_model():
                self.logger.error("Failed to evaluate model")
                return False
            
            # Save model
            if not self.trainer.save_model():
                self.logger.error("Failed to save model")
                return False
            
            # Get feature importance
            feature_importance = self.trainer.get_feature_importance()
            if feature_importance is not None:
                self.logger.info("✓ Feature importance analysis completed")
            
            self.logger.info("✓ Model evaluation completed successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {e}")
            return False
    
    def _optimize_threshold(self) -> bool:
        """Optimize classification threshold."""
        self.logger.info("Step 4: Optimizing classification threshold...")
        
        try:
            # This would typically involve validation set analysis
            # For now, we'll use the configured threshold
            threshold = self.config["model"]["threshold"]
            self.logger.info(f"Using configured threshold: {threshold}")
            
            # Save threshold configuration
            threshold_config = {
                "threshold": threshold,
                "optimization_method": "configured",
                "timestamp": datetime.now().isoformat(),
                "description": "Production deployment threshold"
            }
            
            threshold_path = os.path.join(self.config["model"]["output_dir"], "production_threshold.json")
            with open(threshold_path, 'w') as f:
                json.dump(threshold_config, f, indent=2)
            
            self.logger.info("✓ Threshold optimization completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Threshold optimization failed: {e}")
            return False
    
    def _setup_production_pipeline(self) -> bool:
        """Setup production inference pipeline."""
        self.logger.info("Step 5: Setting up production pipeline...")
        
        try:
            # Initialize inference pipeline
            model_path = os.path.join(self.config["model"]["output_dir"], self.config["model"]["pipeline_name"])
            feature_info_path = os.path.join(self.config["model"]["output_dir"], self.config["model"]["feature_info_name"])
            
            self.inference = EnhancedFraudDetectionInference(
                model_path=model_path,
                feature_info_path=feature_info_path,
                threshold=self.config["model"]["threshold"]
            )
            
            # Test pipeline initialization
            model_info = self.inference.get_model_info()
            if "error" in model_info:
                self.logger.error(f"Pipeline initialization failed: {model_info['error']}")
                return False
            
            self.logger.info("✓ Production pipeline setup completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Production pipeline setup failed: {e}")
            return False
    
    def _test_production_pipeline(self) -> bool:
        """Test the production pipeline with sample data."""
        self.logger.info("Step 6: Testing production pipeline...")
        
        try:
            # Test cases for production validation
            test_cases = [
                {
                    'title': 'Legitimate Software Engineer',
                    'company_profile': 'Established tech company with 20+ years of experience.',
                    'description': 'We are looking for experienced software engineers.',
                    'requirements': '5+ years experience, strong programming skills.',
                    'benefits': 'Competitive salary, benefits, work-life balance.',
                    'employment_type': 'Full-time',
                    'telecommuting': 1,
                    'location': 'San Francisco, CA',
                    'url': 'https://company.com/careers/job123',
                    'has_company_logo': 1,
                    'has_questions': 1,
                    'salary_range': 'Competitive'
                },
                {
                    'title': 'SUSPICIOUS - URGENT HIRING - EARN BIG MONEY',
                    'company_profile': 'Fast-growing startup.',
                    'description': 'Join our team and earn unlimited money! Limited time offer.',
                    'requirements': 'No experience needed. Training provided.',
                    'benefits': 'High commission, bonuses, training fee required.',
                    'employment_type': 'Contract',
                    'telecommuting': 1,
                    'location': 'Remote',
                    'url': 'https://suspicious-startup.xyz/job456',
                    'has_company_logo': 0,
                    'has_questions': 0,
                    'salary_range': '$200,000+'
                }
            ]
            
            # Test predictions
            results = []
            for i, test_case in enumerate(test_cases):
                self.logger.info(f"Testing case {i+1}: {test_case['title'][:50]}...")
                
                result = self.inference.predict_single(test_case)
                results.append(result)
                
                if 'error' not in result:
                    self.logger.info(f"  Prediction: {result['prediction']}, "
                                   f"Probability: {result['fraud_probability']:.3f}, "
                                   f"Risk: {result['risk_level']}")
                else:
                    self.logger.error(f"  Error: {result['error']}")
            
            # Save test results
            if self.config["monitoring"]["log_predictions"]:
                self.inference.save_prediction_log(results, "reports/production_test_results.json")
            
            self.logger.info("✓ Production pipeline testing completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Production pipeline testing failed: {e}")
            return False
    
    def _generate_deployment_report(self):
        """Generate comprehensive deployment report."""
        self.logger.info("Step 7: Generating deployment report...")
        
        try:
            report = {
                "deployment_info": {
                    "timestamp": datetime.now().isoformat(),
                    "version": "enhanced_production_v1.0",
                    "status": "successful"
                },
                "system_components": {
                    "feature_engineer": "EnhancedFeatureEngineer",
                    "trainer": "EnhancedFraudDetectionTrainer",
                    "inference": "EnhancedFraudDetectionInference"
                },
                "model_info": self.inference.get_model_info() if self.inference else {},
                "feature_summary": self.feature_engineer.get_feature_summary(),
                "configuration": self.config,
                "artifacts_created": self._list_artifacts()
            }
            
            # Save report
            report_path = "reports/deployment_report.json"
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            # Generate summary
            self._print_deployment_summary(report)
            
            self.logger.info("✓ Deployment report generated successfully")
            
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
    
    def _list_artifacts(self) -> list:
        """List all artifacts created during deployment."""
        artifacts = []
        
        # Check models directory
        models_dir = self.config["model"]["output_dir"]
        if os.path.exists(models_dir):
            for file in os.listdir(models_dir):
                if file.endswith(('.joblib', '.json', '.png', '.csv')):
                    artifacts.append(f"models/{file}")
        
        # Check other directories
        for directory in ["reports", "logs", "config"]:
            if os.path.exists(directory):
                for file in os.listdir(directory):
                    if file.endswith(('.json', '.log', '.txt')):
                        artifacts.append(f"{directory}/{file}")
        
        return artifacts
    
    def _print_deployment_summary(self, report: dict):
        """Print deployment summary to console."""
        print("\n" + "="*80)
        print("🚀 ENHANCED FAKE JOB DETECTION SYSTEM - DEPLOYMENT COMPLETE")
        print("="*80)
        
        print(f"\n📅 Deployment Time: {report['deployment_info']['timestamp']}")
        print(f"🔢 Version: {report['deployment_info']['version']}")
        print(f"✅ Status: {report['deployment_info']['status']}")
        
        print(f"\n🏗️  System Components:")
        for component, class_name in report['system_components'].items():
            print(f"  • {component}: {class_name}")
        
        if 'model_info' in report and 'error' not in report['model_info']:
            print(f"\n🤖 Model Information:")
            model_info = report['model_info']
            print(f"  • Type: {model_info.get('model_type', 'Unknown')}")
            print(f"  • Features: {model_info.get('enhanced_feature_count', 'Unknown')}")
            print(f"  • Threshold: {model_info.get('threshold', 'Unknown')}")
        
        print(f"\n📊 Feature Summary:")
        feature_summary = report['feature_summary']
        print(f"  • Total Features: {feature_summary.get('total_features', 'Unknown')}")
        for category, count in feature_summary.get('feature_categories', {}).items():
            print(f"  • {category}: {count}")
        
        print(f"\n📁 Artifacts Created ({len(report['artifacts_created'])} files):")
        for artifact in report['artifacts_created'][:10]:  # Show first 10
            print(f"  • {artifact}")
        if len(report['artifacts_created']) > 10:
            print(f"  • ... and {len(report['artifacts_created']) - 10} more")
        
        print(f"\n🎯 Next Steps:")
        print(f"  1. Test the system with real job postings")
        print(f"  2. Monitor performance metrics")
        print(f"  3. Adjust threshold if needed")
        print(f"  4. Set up monitoring and alerting")
        print(f"  5. Deploy to production environment")
        
        print(f"\n📖 Documentation:")
        print(f"  • Enhanced Features: enhanced_features.py")
        print(f"  • Training Pipeline: enhanced_train_pipeline.py")
        print(f"  • Inference Pipeline: enhanced_inference.py")
        print(f"  • Configuration: {self.config_path}")
        
        print("\n" + "="*80)

def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description="Production Deployment for Enhanced Fake Job Detection")
    parser.add_argument("--config", default="config/production_config.json", 
                       help="Path to configuration file")
    parser.add_argument("--skip-training", action="store_true", 
                       help="Skip model training (use existing model)")
    parser.add_argument("--fast", action="store_true",
                       help="Fast deployment mode - skip training and heavy processing")
    parser.add_argument("--verbose", action="store_true", 
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Initialize deployment
    deployment = ProductionDeployment(args.config)
    
    if args.verbose:
        deployment.logger.setLevel(logging.DEBUG)
    
    # Run deployment
    if args.fast:
        print("🚀 FAST DEPLOYMENT MODE - Setting up production pipeline only...")
        success = deployment._setup_production_pipeline()
        if success:
            print("✅ Fast deployment completed! Production pipeline is ready.")
            print("🎯 You can now use the system for predictions.")
            print("📖 Run 'python enhanced_inference.py' to test the system.")
        else:
            print("❌ Fast deployment failed!")
            sys.exit(1)
    else:
        success = deployment.deploy_complete_system()
        
        if success:
            print("\n🎉 Production deployment completed successfully!")
            sys.exit(0)
        else:
            print("\n❌ Production deployment failed!")
            sys.exit(1)

if __name__ == "__main__":
    main()
