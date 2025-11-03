# Enhanced Fake Job Detection System

A comprehensive, production-ready fake job detection system with comprehensive logging, web UI integration, and active learning capabilities.

## 🚀 Features

### Core ML Capabilities
- **Enhanced XGBoost Model**: TF-IDF + metadata + rule-based features
- **Domain Legitimacy Checking**: URL analysis and suspicious pattern detection
- **Risk Assessment**: Multi-level risk scoring (CRITICAL, HIGH, MEDIUM, LOW, VERY LOW)
- **Rule-based Flagging**: Automatic detection of suspicious patterns

### Comprehensive Logging System
- **Prediction Logging**: All predictions logged with metadata
- **Review Queue Management**: Automatic flagging of uncertain/suspicious posts
- **Performance Metrics**: Real-time monitoring of model performance
- **Data Export**: CSV exports for analysis and retraining

### Web UI Integration
- **Enhanced Dashboard**: Job analysis form with real-time results
- **Analytics Dashboard**: Charts and metrics visualization
- **Review Queue Interface**: Human review management system
- **Responsive Design**: Bootstrap-based modern interface

### Active Learning Support
- **Uncertainty Detection**: Automatic flagging of low-confidence predictions
- **Human Feedback Integration**: Review workflow for continuous improvement
- **Retraining Recommendations**: Data-driven suggestions for model updates
- **Performance Monitoring**: Continuous evaluation and insights

## 📁 Project Structure

```
fake_job_recruitment_detection-main/
├── models/                          # Trained models and artifacts
├── templates/                       # HTML templates for web UI
│   ├── enhanced_dashboard.html     # Main dashboard
│   ├── dashboard.html              # Analytics dashboard
│   └── review_queue.html           # Review queue management
├── logs/                           # Prediction logs and review queue
├── data/                           # Datasets and domain whitelists
├── app.py                          # Original Flask app
├── enhanced_app.py                 # Enhanced Flask app with logging
├── prediction_logger.py            # Comprehensive logging system
├── active_learning_integration.py  # Active learning integration
├── enhanced_inference.py           # Enhanced inference pipeline
├── metadata_checks.py              # Domain legitimacy checking
└── requirements.txt                # Python dependencies
```

## 🛠️ Installation & Setup

### 1. Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Model Training (if needed)
```bash
# Train the enhanced pipeline
python train_pipeline_full.py

# Or use existing models (recommended for quick start)
```

### 3. Start the Enhanced System
```bash
# Start the enhanced Flask app
python enhanced_app.py
```

The system will be available at `http://localhost:5000`

## 🎯 Usage Guide

### 1. Job Analysis
- Navigate to the main dashboard
- Fill in job posting details (title, company, description, etc.)
- Click "Analyze Job" to get comprehensive results
- View fraud probability, risk score, domain legitimacy, and rule flags

### 2. Analytics Dashboard
- Access via `/dashboard` route
- View real-time metrics and trends
- Monitor model performance over time
- Export data for analysis

### 3. Review Queue Management
- Access via `/review-queue` route
- Review flagged job postings
- Update review status and add notes
- Manage review assignments

### 4. Active Learning
```python
from active_learning_integration import ActiveLearningIntegration

# Initialize the integration
ali = ActiveLearningIntegration()

# Analyze review queue
queue_analysis = ali.analyze_review_queue()

# Get uncertain predictions
uncertain = ali.get_uncertain_predictions()

# Generate retraining report
retraining_report = ali.generate_retraining_report()
```

## 🔧 Configuration

### Prediction Logger Settings
```python
# In prediction_logger.py
class PredictionLogger:
    def __init__(self, 
                 log_dir: str = "logs",
                 uncertain_threshold: float = 0.6,    # Flag predictions below this confidence
                 suspicious_threshold: float = 0.4):  # Flag predictions above this fraud probability
```

### Active Learning Thresholds
```python
# In active_learning_integration.py
class ActiveLearningIntegration:
    def __init__(self, 
                 confidence_threshold: float = 0.6,
                 fraud_threshold: float = 0.4,
                 min_reviews_for_retraining: int = 50):
```

## 📊 API Endpoints

### Enhanced App Routes
- `GET /` - Main dashboard with job analysis form
- `POST /analyze` - Analyze job posting with comprehensive logging
- `GET /dashboard` - Analytics dashboard with charts
- `GET /review-queue` - Review queue management interface
- `POST /update-review-status` - Update review status
- `GET /export-logs` - Export prediction logs
- `GET /api/stats` - API endpoint for statistics
- `GET /api/review-queue` - API endpoint for review queue

### Response Format
```json
{
    "success": true,
    "prediction": {
        "predicted_label": "FAKE",
        "fraud_probability": 0.85,
        "confidence_score": 0.92,
        "risk_score": 78,
        "risk_level": "HIGH",
        "domain_legitimacy": "SUSPICIOUS",
        "rule_flags": ["contains_fee", "contains_urgency"]
    },
    "logging": {
        "logged": true,
        "job_id": "a1b2c3d4",
        "review_needed": true,
        "review_reason": "High fraud probability"
    }
}
```

## 📈 Monitoring & Analytics

### Key Metrics Tracked
- **Prediction Volume**: Total predictions per time period
- **Fraud Rate**: Percentage of jobs flagged as fake
- **Confidence Scores**: Average prediction confidence
- **Processing Time**: Performance metrics
- **Review Queue Size**: Pending human reviews
- **Risk Distribution**: Breakdown by risk level
- **Domain Legitimacy**: Distribution of domain types

### Charts & Visualizations
- **Daily Trends**: Fraud probability, confidence, and risk scores over time
- **Risk Distribution**: Pie chart of risk levels
- **Domain Analysis**: Distribution of domain legitimacy
- **Performance Metrics**: Processing time and accuracy trends

## 🔄 Active Learning Workflow

### 1. Automatic Flagging
- Low confidence predictions (< 0.6)
- High fraud probability (> 0.4)
- Rule-based suspicious patterns

### 2. Review Queue Management
- Priority-based sorting (HIGH, MEDIUM, LOW)
- Assignment tracking
- Status updates (PENDING, IN_PROGRESS, COMPLETED)

### 3. Continuous Improvement
- Human feedback integration
- Performance monitoring
- Retraining recommendations
- Data export for analysis

## 🚨 Rule-Based Detection

### Suspicious Pattern Flags
- **Financial Red Flags**: "registration fee", "bank details", "payment required"
- **Urgency Indicators**: "hurry", "limited time", "urgent hiring"
- **Suspicious Keywords**: "work from home", "earn money", "get rich quick"
- **Contact Anomalies**: Free email domains, missing contact information

### Domain Analysis
- **Official Domains**: Whitelisted legitimate company domains
- **Suspicious Patterns**: Hyphenated domains, unusual TLDs
- **Trust Scoring**: Domain age, SSL certificates, company verification

## 📝 Logging & Data Management

### Log Files
- `logs/predictions.csv` - All prediction results with metadata
- `logs/review_queue.csv` - Human review queue
- `logs/prediction.log` - Application logs

### Data Export
```python
# Export recent predictions
prediction_logger.export_logs("export.csv", days=30)

# Export review queue
review_queue = prediction_logger.get_review_queue()
review_queue.to_csv("review_export.csv")
```

## 🔍 Troubleshooting

### Common Issues
1. **Model Loading Errors**: Ensure trained models exist in `models/` directory
2. **Template Errors**: Check that all HTML templates are in `templates/` directory
3. **Import Errors**: Verify all required packages are installed
4. **Log Directory**: Ensure `logs/` directory exists and is writable

### Debug Mode
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🚀 Production Deployment

### Recommended Setup
- **Web Server**: Gunicorn or uWSGI
- **Reverse Proxy**: Nginx
- **Process Management**: Supervisor or systemd
- **Monitoring**: Prometheus + Grafana
- **Logging**: ELK Stack or similar

### Environment Variables
```bash
export FLASK_ENV=production
export FLASK_DEBUG=0
export LOG_LEVEL=INFO
export MODEL_PATH=/path/to/models
```

## 🤝 Contributing

### Development Workflow
1. Fork the repository
2. Create a feature branch
3. Implement changes with tests
4. Submit a pull request

### Code Standards
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include type hints where appropriate
- Write unit tests for new features

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built on top of existing fake job detection research
- Uses scikit-learn, XGBoost, and other open-source ML libraries
- Inspired by modern MLOps practices and active learning techniques

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the code examples and documentation

---

**Note**: This enhanced system builds upon the existing fake job detection infrastructure and adds production-grade features for logging, monitoring, and continuous improvement. The system is designed to be modular and extensible for future enhancements.
