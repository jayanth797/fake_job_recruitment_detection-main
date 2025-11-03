"""
Active Learning Integration for Enhanced Fake Job Detection System

This module integrates the prediction logger with the enhanced inference pipeline
to support continuous learning and model improvement through human feedback.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import logging

from prediction_logger import prediction_logger
# Import our existing modules
from enhanced_inference import log_prediction
from prediction_logger import prediction_logger

class ActiveLearningIntegration:
    """
    Integrates prediction logging with enhanced inference for active learning.
    
    Features:
    - Automatic review queue management
    - Human feedback integration
    - Model performance monitoring
    - Continuous learning data preparation
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.6,
                 fraud_threshold: float = 0.4,
                 min_reviews_for_retraining: int = 50):
        
        self.confidence_threshold = confidence_threshold
        self.fraud_threshold = fraud_threshold
        self.min_reviews_for_retraining = min_reviews_for_retraining
        
        # Initialize logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize inference pipeline
        try:
            # Use the available logging function
            self.log_prediction_func = log_prediction
            self.logger.info("Enhanced inference logging loaded successfully")
        except Exception as e:
            self.logger.warning(f"Could not load inference logging: {e}")
            self.log_prediction_func = None
    
    def analyze_review_queue(self) -> Dict[str, any]:
        """
        Analyze the current review queue and provide insights.
        
        Returns:
            Dict with queue analysis and recommendations
        """
        try:
            pending_reviews = prediction_logger.get_review_queue('PENDING')
            completed_reviews = prediction_logger.get_review_queue('COMPLETED')
            
            if pending_reviews.empty and completed_reviews.empty:
                return {
                    'status': 'empty',
                    'message': 'No reviews in queue',
                    'recommendations': []
                }
            
            analysis = {
                'pending_count': len(pending_reviews) if not pending_reviews.empty else 0,
                'completed_count': len(completed_reviews) if not completed_reviews.empty else 0,
                'total_reviews': len(pending_reviews) + len(completed_reviews),
                'priority_distribution': {},
                'review_reasons': {},
                'avg_processing_time': 0,
                'recommendations': []
            }
            
            # Analyze pending reviews
            if not pending_reviews.empty:
                analysis['priority_distribution'] = pending_reviews['priority'].value_counts().to_dict()
                analysis['review_reasons'] = pending_reviews['review_reason'].value_counts().to_dict()
                
                # Calculate average processing time for pending reviews
                if 'timestamp' in pending_reviews.columns:
                    pending_reviews['timestamp'] = pd.to_datetime(pending_reviews['timestamp'])
                    now = datetime.now()
                    pending_reviews['age_hours'] = (now - pending_reviews['timestamp']).dt.total_seconds() / 3600
                    analysis['avg_processing_time'] = pending_reviews['age_hours'].mean()
            
            # Generate recommendations
            analysis['recommendations'] = self._generate_recommendations(analysis)
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error analyzing review queue: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """Generate actionable recommendations based on queue analysis."""
        recommendations = []
        
        if analysis['pending_count'] > 20:
            recommendations.append("High number of pending reviews - consider increasing review capacity")
        
        if analysis['pending_count'] > 0 and analysis['avg_processing_time'] > 24:
            recommendations.append("Reviews taking too long - implement SLA monitoring")
        
        if analysis['priority_distribution'].get('HIGH', 0) > 10:
            recommendations.append("Many high-priority reviews - escalate to senior reviewers")
        
        if analysis['completed_count'] >= self.min_reviews_for_retraining:
            recommendations.append("Sufficient reviews for retraining - consider model update")
        
        if not recommendations:
            recommendations.append("Queue status is healthy - continue current processes")
        
        return recommendations
    
    def get_uncertain_predictions(self, days: int = 7) -> pd.DataFrame:
        """
        Get predictions that are uncertain or suspicious for review.
        
        Args:
            days: Number of days to look back
            
        Returns:
            DataFrame of uncertain predictions
        """
        try:
            # Get recent predictions
            predictions_df = pd.read_csv(prediction_logger.prediction_log_path)
            predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
            
            # Filter by date
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_predictions = predictions_df[predictions_df['timestamp'] > cutoff_date]
            
            if recent_predictions.empty:
                return pd.DataFrame()
            
            # Filter uncertain predictions
            uncertain_mask = (
                (recent_predictions['confidence_score'] < self.confidence_threshold) |
                (recent_predictions['fraud_probability'] > self.fraud_threshold) |
                (recent_predictions['uncertainty_flag'] == True)
            )
            
            uncertain_predictions = recent_predictions[uncertain_mask].copy()
            
            # Sort by priority (high fraud probability first)
            uncertain_predictions = uncertain_predictions.sort_values(
                'fraud_probability', ascending=False
            )
            
            return uncertain_predictions
            
        except Exception as e:
            self.logger.error(f"Error getting uncertain predictions: {e}")
            return pd.DataFrame()
    
    def prepare_training_data(self, include_human_feedback: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data for model retraining, optionally including human feedback.
        
        Args:
            include_human_feedback: Whether to include reviewed predictions
            
        Returns:
            Tuple of (features, labels) for training
        """
        try:
            # Get all predictions
            predictions_df = pd.read_csv(prediction_logger.prediction_log_path)
            
            if predictions_df.empty:
                raise ValueError("No prediction data available")
            
            # Get original job data (this would need to be stored or retrieved)
            # For now, we'll use the logged prediction data
            training_data = predictions_df.copy()
            
            # If including human feedback, merge with review queue
            if include_human_feedback:
                review_queue = prediction_logger.get_review_queue()
                if not review_queue.empty:
                    # Merge on job_id
                    training_data = training_data.merge(
                        review_queue[['job_id', 'status', 'assigned_to', 'notes']], 
                        on='job_id', 
                        how='left'
                    )
                    
                    # Filter to only include reviewed predictions
                    reviewed_mask = training_data['status'].notna()
                    training_data = training_data[reviewed_mask]
            
            # Prepare features (this is a simplified version)
            # In a real implementation, you'd reconstruct the original features
            feature_columns = [
                'fraud_probability', 'confidence_score', 'risk_score',
                'domain_trust_score', 'processing_time_ms'
            ]
            
            # Filter to available columns
            available_features = [col for col in feature_columns if col in training_data.columns]
            
            if not available_features:
                raise ValueError("No feature columns available")
            
            X = training_data[available_features].fillna(0)
            
            # Prepare labels (use predicted labels for now)
            # In a real implementation, you'd use human-corrected labels
            y = training_data['predicted_label'].map({'FAKE': 1, 'REAL': 0})
            
            return X, y
            
        except Exception as e:
            self.logger.error(f"Error preparing training data: {e}")
            raise
    
    def evaluate_model_performance(self, days: int = 30) -> Dict[str, any]:
        """
        Evaluate model performance based on recent predictions and human feedback.
        
        Args:
            days: Number of days to evaluate
            
        Returns:
            Dict with performance metrics and insights
        """
        try:
            # Get recent predictions
            predictions_df = pd.read_csv(prediction_logger.prediction_log_path)
            predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
            
            # Filter by date
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_predictions = predictions_df[predictions_df['timestamp'] > cutoff_date]
            
            if recent_predictions.empty:
                return {'status': 'no_data', 'message': 'No recent predictions to evaluate'}
            
            # Basic metrics
            total_predictions = len(recent_predictions)
            fraud_predictions = len(recent_predictions[recent_predictions['predicted_label'] == 'FAKE'])
            fraud_rate = fraud_predictions / total_predictions
            
            avg_confidence = recent_predictions['confidence_score'].mean()
            avg_processing_time = recent_predictions['processing_time_ms'].mean()
            
            # Risk distribution
            risk_distribution = recent_predictions['risk_level'].value_counts().to_dict()
            
            # Domain legitimacy distribution
            domain_distribution = recent_predictions['domain_legitimacy'].value_counts().to_dict()
            
            # Review queue metrics
            review_queue = prediction_logger.get_review_queue('PENDING')
            pending_reviews = len(review_queue) if not review_queue.empty else 0
            
            # Performance insights
            insights = []
            
            if fraud_rate > 0.3:
                insights.append("High fraud rate detected - consider adjusting thresholds")
            
            if avg_confidence < 0.7:
                insights.append("Low average confidence - model may need retraining")
            
            if pending_reviews > 20:
                insights.append("Large review queue - increase review capacity")
            
            if avg_processing_time > 1000:  # 1 second
                insights.append("Slow processing - optimize inference pipeline")
            
            performance_metrics = {
                'total_predictions': total_predictions,
                'fraud_rate': fraud_rate,
                'avg_confidence': avg_confidence,
                'avg_processing_time': avg_processing_time,
                'risk_distribution': risk_distribution,
                'domain_distribution': domain_distribution,
                'pending_reviews': pending_reviews,
                'insights': insights,
                'evaluation_date': datetime.now().isoformat()
            }
            
            return performance_metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating model performance: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def generate_retraining_report(self) -> Dict[str, any]:
        """
        Generate a comprehensive report for model retraining decisions.
        
        Returns:
            Dict with retraining recommendations and data summary
        """
        try:
            # Get current performance
            performance = self.evaluate_model_performance()
            
            # Get review queue analysis
            queue_analysis = self.analyze_review_queue()
            
            # Get uncertain predictions
            uncertain_predictions = self.get_uncertain_predictions()
            
            # Determine retraining recommendation
            retraining_score = 0
            reasons = []
            
            if performance.get('avg_confidence', 1) < 0.7:
                retraining_score += 2
                reasons.append("Low average confidence")
            
            if queue_analysis.get('pending_count', 0) > 30:
                retraining_score += 1
                reasons.append("Large review queue")
            
            if len(uncertain_predictions) > 100:
                retraining_score += 1
                reasons.append("Many uncertain predictions")
            
            if performance.get('fraud_rate', 0) > 0.4:
                retraining_score += 2
                reasons.append("High fraud rate")
            
            # Recommendation
            if retraining_score >= 4:
                recommendation = "HIGH - Retraining recommended"
            elif retraining_score >= 2:
                recommendation = "MEDIUM - Consider retraining"
            else:
                recommendation = "LOW - No immediate retraining needed"
            
            report = {
                'retraining_score': retraining_score,
                'recommendation': recommendation,
                'reasons': reasons,
                'performance_metrics': performance,
                'queue_analysis': queue_analysis,
                'uncertain_predictions_count': len(uncertain_predictions),
                'report_generated': datetime.now().isoformat()
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Error generating retraining report: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def export_learning_data(self, output_path: str, days: int = None):
        """
        Export data for learning and analysis purposes.
        
        Args:
            output_path: Path to save the exported data
            days: Number of days to export (None for all)
        """
        try:
            # Export predictions
            prediction_logger.export_logs(output_path, days=days)
            
            # Export review queue
            review_queue = prediction_logger.get_review_queue()
            if not review_queue.empty:
                review_path = output_path.replace('.csv', '_reviews.csv')
                review_queue.to_csv(review_path, index=False)
                self.logger.info(f"Review queue exported to {review_path}")
            
            # Export performance metrics
            performance = self.evaluate_model_performance(days=days or 30)
            metrics_path = output_path.replace('.csv', '_metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(performance, f, indent=2)
            self.logger.info(f"Performance metrics exported to {metrics_path}")
            
            self.logger.info(f"Learning data exported successfully to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting learning data: {e}")
            raise

# Example usage and testing
if __name__ == "__main__":
    print("Active Learning Integration Test")
    print("=" * 40)
    
    # Initialize the integration
    ali = ActiveLearningIntegration()
    
    # Test queue analysis
    print("\n1. Review Queue Analysis:")
    queue_analysis = ali.analyze_review_queue()
    print(json.dumps(queue_analysis, indent=2))
    
    # Test performance evaluation
    print("\n2. Model Performance Evaluation:")
    performance = ali.evaluate_model_performance()
    print(json.dumps(performance, indent=2))
    
    # Test retraining report
    print("\n3. Retraining Report:")
    retraining_report = ali.generate_retraining_report()
    print(json.dumps(retraining_report, indent=2))
    
    # Test uncertain predictions
    print("\n4. Uncertain Predictions:")
    uncertain = ali.get_uncertain_predictions()
    print(f"Found {len(uncertain)} uncertain predictions")
    
    print("\nActive Learning Integration test completed!")
