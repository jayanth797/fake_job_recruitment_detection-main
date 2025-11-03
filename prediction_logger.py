import json
import pandas as pd
from datetime import datetime
import os
from typing import Dict, Any, List
import logging

class PredictionLogger:
    """
    Comprehensive logging system for fake job detection predictions.
    Supports active learning by flagging uncertain/suspicious posts for review.
    """
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        self.prediction_log_path = os.path.join(log_dir, "predictions.csv")
        self.review_queue_path = os.path.join(log_dir, "review_queue.csv")
        self.uncertain_threshold = 0.6  # Flag predictions below this confidence
        self.suspicious_threshold = 0.4  # Flag predictions above this fraud probability
        
        # Ensure log directory exists
        os.makedirs(log_dir, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, 'prediction.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize log files if they don't exist
        self._initialize_log_files()
    
    def _initialize_log_files(self):
        """Initialize CSV log files with proper headers."""
        if not os.path.exists(self.prediction_log_path):
            prediction_columns = [
                'timestamp', 'job_id', 'title', 'company', 'location',
                'fraud_probability', 'predicted_label', 'confidence_score',
                'domain_legitimacy', 'risk_score', 'risk_level',
                'rule_flags', 'uncertainty_flag', 'review_needed',
                'processing_time_ms', 'model_version'
            ]
            pd.DataFrame(columns=prediction_columns).to_csv(
                self.prediction_log_path, index=False
            )
        
        if not os.path.exists(self.review_queue_path):
            review_columns = [
                'timestamp', 'job_id', 'title', 'company', 'location',
                'fraud_probability', 'confidence_score', 'risk_score',
                'review_reason', 'priority', 'assigned_to', 'status'
            ]
            pd.DataFrame(columns=review_columns).to_csv(
                self.review_queue_path, index=False
            )
    
    def log_prediction(self, 
                      job_data: Dict[str, Any],
                      prediction_result: Dict[str, Any],
                      processing_time_ms: float,
                      model_version: str = "v1.0") -> Dict[str, Any]:
        """
        Log a complete prediction with all metadata.
        
        Args:
            job_data: Original job posting data
            prediction_result: ML model prediction results
            processing_time_ms: Time taken for prediction
            model_version: Version of the model used
            
        Returns:
            Dict with logging status and review flags
        """
        timestamp = datetime.now().isoformat()
        job_id = self._generate_job_id(job_data)
        
        # Extract key information
        fraud_prob = prediction_result.get('fraud_probability', 0.0)
        confidence = prediction_result.get('confidence_score', 0.0)
        risk_score = prediction_result.get('risk_score', 0.0)
        risk_level = prediction_result.get('risk_level', 'UNKNOWN')
        domain_legitimacy = prediction_result.get('domain_legitimacy', 'UNKNOWN')
        rule_flags = prediction_result.get('rule_flags', [])
        
        # Determine flags
        uncertainty_flag = confidence < self.uncertain_threshold
        suspicious_flag = fraud_prob > self.suspicious_threshold
        review_needed = uncertainty_flag or suspicious_flag
        
        # Create log entry
        log_entry = {
            'timestamp': timestamp,
            'job_id': job_id,
            'title': job_data.get('title', ''),
            'company': job_data.get('company', ''),
            'location': job_data.get('location', ''),
            'fraud_probability': fraud_prob,
            'predicted_label': prediction_result.get('predicted_label', 'UNKNOWN'),
            'confidence_score': confidence,
            'domain_legitimacy': domain_legitimacy,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'rule_flags': json.dumps(rule_flags),
            'uncertainty_flag': uncertainty_flag,
            'review_needed': review_needed,
            'processing_time_ms': processing_time_ms,
            'model_version': model_version
        }
        
        # Save to CSV log
        try:
            log_df = pd.DataFrame([log_entry])
            log_df.to_csv(self.prediction_log_path, mode='a', header=False, index=False)
            
            # Add to review queue if needed
            if review_needed:
                self._add_to_review_queue(job_data, prediction_result, timestamp, job_id)
            
            self.logger.info(f"Prediction logged for job {job_id} - Fraud: {fraud_prob:.3f}, Risk: {risk_level}")
            
            return {
                'logged': True,
                'job_id': job_id,
                'review_needed': review_needed,
                'review_reason': self._get_review_reason(uncertainty_flag, suspicious_flag)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to log prediction: {str(e)}")
            return {'logged': False, 'error': str(e)}
    
    def _generate_job_id(self, job_data: Dict[str, Any]) -> str:
        """Generate a unique job ID based on content hash."""
        import hashlib
        content = f"{job_data.get('title', '')}{job_data.get('company', '')}{job_data.get('location', '')}"
        return hashlib.md5(content.encode()).hexdigest()[:8]
    
    def _add_to_review_queue(self, job_data: Dict[str, Any], 
                            prediction_result: Dict[str, Any], 
                            timestamp: str, job_id: str):
        """Add job to review queue for human review."""
        fraud_prob = prediction_result.get('fraud_probability', 0.0)
        confidence = prediction_result.get('confidence_score', 0.0)
        risk_score = prediction_result.get('risk_score', 0.0)
        
        # Determine review reason and priority
        if confidence < self.uncertain_threshold:
            review_reason = "Low confidence prediction"
            priority = "MEDIUM"
        elif fraud_prob > self.suspicious_threshold:
            review_reason = "High fraud probability"
            priority = "HIGH"
        else:
            review_reason = "Rule-based flagging"
            priority = "MEDIUM"
        
        review_entry = {
            'timestamp': timestamp,
            'job_id': job_id,
            'title': job_data.get('title', ''),
            'company': job_data.get('company', ''),
            'location': job_data.get('location', ''),
            'fraud_probability': fraud_prob,
            'confidence_score': confidence,
            'risk_score': risk_score,
            'review_reason': review_reason,
            'priority': priority,
            'assigned_to': '',
            'status': 'PENDING'
        }
        
        try:
            review_df = pd.DataFrame([review_entry])
            review_df.to_csv(self.review_queue_path, mode='a', header=False, index=False)
            self.logger.info(f"Job {job_id} added to review queue: {review_reason}")
        except Exception as e:
            self.logger.error(f"Failed to add to review queue: {str(e)}")
    
    def _get_review_reason(self, uncertainty_flag: bool, suspicious_flag: bool) -> str:
        """Get human-readable review reason."""
        if uncertainty_flag and suspicious_flag:
            return "Low confidence + High fraud probability"
        elif uncertainty_flag:
            return "Low confidence prediction"
        elif suspicious_flag:
            return "High fraud probability"
        else:
            return "Rule-based flagging"
    
    def get_review_queue(self, status: str = None) -> pd.DataFrame:
        """Get jobs in review queue, optionally filtered by status."""
        try:
            review_df = pd.read_csv(self.review_queue_path)
            if status:
                review_df = review_df[review_df['status'] == status]
            return review_df.sort_values('timestamp', ascending=False)
        except Exception as e:
            self.logger.error(f"Failed to read review queue: {str(e)}")
            return pd.DataFrame()
    
    def update_review_status(self, job_id: str, status: str, assigned_to: str = None, notes: str = None):
        """Update review status for a job."""
        try:
            review_df = pd.read_csv(self.review_queue_path)
            mask = review_df['job_id'] == job_id
            
            if mask.any():
                review_df.loc[mask, 'status'] = status
                if assigned_to:
                    review_df.loc[mask, 'assigned_to'] = assigned_to
                
                # Add notes column if it doesn't exist
                if 'notes' not in review_df.columns:
                    review_df['notes'] = ''
                if notes:
                    review_df.loc[mask, 'notes'] = notes
                
                review_df.to_csv(self.review_queue_path, index=False)
                self.logger.info(f"Review status updated for job {job_id}: {status}")
            else:
                self.logger.warning(f"Job {job_id} not found in review queue")
                
        except Exception as e:
            self.logger.error(f"Failed to update review status: {str(e)}")
    
    def get_prediction_stats(self, days: int = 7) -> Dict[str, Any]:
        """Get prediction statistics for the last N days."""
        try:
            predictions_df = pd.read_csv(self.prediction_log_path)
            predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
            
            # Filter by date
            cutoff_date = datetime.now() - pd.Timedelta(days=days)
            recent_predictions = predictions_df[predictions_df['timestamp'] > cutoff_date]
            
            if recent_predictions.empty:
                return {'total_predictions': 0, 'message': 'No predictions in specified period'}
            
            stats = {
                'total_predictions': len(recent_predictions),
                'fraud_rate': recent_predictions['predicted_label'].value_counts().get('FAKE', 0) / len(recent_predictions),
                'avg_confidence': recent_predictions['confidence_score'].mean(),
                'avg_processing_time': recent_predictions['processing_time_ms'].mean(),
                'review_queue_size': len(self.get_review_queue('PENDING')),
                'risk_distribution': recent_predictions['risk_level'].value_counts().to_dict(),
                'domain_legitimacy_distribution': recent_predictions['domain_legitimacy'].value_counts().to_dict()
            }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Failed to get prediction stats: {str(e)}")
            return {'error': str(e)}
    
    def export_logs(self, output_path: str, days: int = None):
        """Export logs to CSV file, optionally filtered by date."""
        try:
            predictions_df = pd.read_csv(self.prediction_log_path)
            
            if days:
                predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
                cutoff_date = datetime.now() - pd.Timedelta(days=days)
                predictions_df = predictions_df[predictions_df['timestamp'] > cutoff_date]
            
            predictions_df.to_csv(output_path, index=False)
            self.logger.info(f"Logs exported to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to export logs: {str(e)}")

# Global logger instance
prediction_logger = PredictionLogger()























