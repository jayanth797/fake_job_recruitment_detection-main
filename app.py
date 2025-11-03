from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import json

# Import your metadata/domain checker
from metadata_checks import check_job_link  

app = Flask(__name__)

# Load the model and dataset
print("Loading unified pipeline and dataset...")
try:
    pipeline = joblib.load('models/best_pipeline.joblib')
    dataset = pd.read_csv('data/processed_job_postings.csv')
    text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    print("Pipeline and dataset loaded successfully!")
except Exception as e:
    print(f"Error loading pipeline: {str(e)}")
    pipeline = None
    dataset = None
    text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']

def preprocess_text(text):
    if isinstance(text, str):
        return text.lower()
    return ''

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        # Get form data
        title = request.form.get('title', '')
        company_profile = request.form.get('company_profile', '')
        description = request.form.get('description', '')
        requirements = request.form.get('requirements', '')
        benefits = request.form.get('benefits', '')
        url = request.form.get('url', '')

        # Build input dataframe
        input_df = pd.DataFrame([{
            'title': preprocess_text(title),
            'company_profile': preprocess_text(company_profile),
            'description': preprocess_text(description),
            'requirements': preprocess_text(requirements),
            'benefits': preprocess_text(benefits)
        }])

        # ML Prediction
        fraud_probability = float(pipeline.predict_proba(input_df)[0][1])
        threshold = 0.3
        try:
            with open('models/threshold.json', 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                threshold = float(cfg.get('selected_threshold', threshold))
        except Exception:
            pass
        model_flag = fraud_probability >= threshold

        # Rule-based flags
        text_all = " ".join([
            title or '', company_profile or '', description or '', requirements or '', benefits or ''
        ]).lower()
        rule_triggers = [
            ('urgent', 'uses_urgency'),
            ('registration fee', 'asks_upfront_fee'),
            ('bank details', 'asks_bank_details'),
            ('whatsapp', 'off_platform_contact'),
            ('telegram', 'off_platform_contact'),
            ('quick cash', 'unrealistic_pay'),
            ('earn up to', 'unrealistic_pay'),
        ]
        fired_rules = [code for term, code in rule_triggers if term in text_all]
        rule_flag = len(fired_rules) >= 2

        # Final classification
        is_fraudulent = model_flag or rule_flag
        decision_basis = 'model' if model_flag and not rule_flag else 'rules' if rule_flag and not model_flag else 'combined'

        # Confidence score
        confidence_score = abs(fraud_probability - threshold) * 2.0
        confidence_score = float(max(0.0, min(1.0, confidence_score)))
        confidence_label = 'High' if confidence_score >= 0.7 else 'Medium' if confidence_score >= 0.4 else 'Low'

        # Website check
        website_result = "Not Provided"
        if url:
            domain_check = check_job_link(url)
            website_result = f"{domain_check['status'].upper()} ({domain_check['domain']})"

        # Prepare response
        analysis = {
            'fraud_probability': fraud_probability,
            'is_fraudulent': bool(is_fraudulent),
            'risk_level': 'High' if fraud_probability >= 0.7 else 'Medium' if fraud_probability >= 0.3 else 'Low',
            'confidence_score': confidence_score,
            'confidence_label': confidence_label,
            'decision_basis': decision_basis,
            'warning_signs': fired_rules,
            'website_check': website_result
        }

        return jsonify(analysis)

    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
