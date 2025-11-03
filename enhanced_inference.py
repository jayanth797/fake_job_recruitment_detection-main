import os
import json
import logging
from datetime import datetime

# ========================
# Logging Setup
# ========================
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "predictions.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

REVIEW_FILE = os.path.join(LOG_DIR, "review_queue.json")


# ========================
# Logging Function
# ========================
def log_prediction(job_posting, prediction_result):
    """
    Logs prediction details and flags suspicious/uncertain cases for review.
    """
    record = {
        "timestamp": datetime.now().isoformat(),
        "job_posting": job_posting,
        "fraud_probability": prediction_result.get("fraud_probability"),
        "domain_status": prediction_result.get("domain_status"),
        "risk_score": prediction_result.get("risk_score"),
        "rule_flags": prediction_result.get("rule_flags"),
        "ml_prediction": prediction_result.get("ml_prediction")
    }

    # Save to log file
    logging.info(json.dumps(record))

    # Flag for review if suspicious or uncertain
    if record["risk_score"] >= 40 or 0.4 <= record["fraud_probability"] <= 0.6:
        add_to_review_queue(record)


def add_to_review_queue(record):
    """
    Stores suspicious/uncertain predictions for active learning.
    """
    if not os.path.exists(REVIEW_FILE):
        with open(REVIEW_FILE, "w") as f:
            json.dump([], f, indent=2)

    with open(REVIEW_FILE, "r+") as f:
        data = json.load(f)
        data.append(record)
        f.seek(0)
        json.dump(data, f, indent=2)


# ========================
# Example Integration Hook
# ========================
# Inside your existing inference function, after generating results, just call:
#
#   log_prediction(job_posting_text, result)
#
# This ensures every prediction is logged + flagged when needed.
