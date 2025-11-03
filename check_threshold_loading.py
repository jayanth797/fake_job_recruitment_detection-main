#!/usr/bin/env python3
"""
Check how the threshold is loaded in the system
"""

import json
import os

def check_threshold_loading():
    """Check how threshold is loaded and used"""
    print("🔍 Threshold Loading Analysis")
    print("=" * 30)
    
    # Check the threshold.json file
    threshold_file = 'models/threshold.json'
    print(f"1. Checking {threshold_file}:")
    
    if os.path.exists(threshold_file):
        try:
            with open(threshold_file, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            print(f"   File exists and is valid JSON")
            print(f"   Content: {cfg}")
            
            selected_threshold = cfg.get('selected_threshold', 'NOT_FOUND')
            print(f"   Selected threshold: {selected_threshold}")
            
            if 'f1_best' in cfg:
                f1_best = cfg['f1_best']
                print(f"   F1 best: Score={f1_best['score']}, Threshold={f1_best['thr']}")
            
            if 'f2_best' in cfg:
                f2_best = cfg['f2_best']
                print(f"   F2 best: Score={f2_best['score']}, Threshold={f2_best['thr']}")
                
        except Exception as e:
            print(f"   Error reading file: {e}")
    else:
        print(f"   File does not exist")
    
    # Check what the code does
    print("\n2. Code logic analysis:")
    print("   Default threshold = 0.3")
    print("   Try to load from threshold.json")
    print("   If successful, override default with selected_threshold from file")
    print("   If failed, keep default threshold (0.3)")
    
    # Simulate the loading process
    threshold = 0.3  # Default value
    print(f"\n3. Simulation:")
    print(f"   Initial threshold: {threshold}")
    
    try:
        with open(threshold_file, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
            new_threshold = float(cfg.get('selected_threshold', threshold))
            print(f"   Loaded threshold from file: {new_threshold}")
            threshold = new_threshold
    except Exception as e:
        print(f"   Failed to load from file: {e}")
        print(f"   Keeping default threshold: {threshold}")
    
    print(f"   Final threshold: {threshold}")
    
    # Check if there are any other places where threshold might be set
    print("\n4. Checking for other threshold references:")
    
    # Check if there are environment variables or other config files
    env_threshold = os.environ.get('FRAUD_THRESHOLD')
    if env_threshold:
        print(f"   Environment variable FRAUD_THRESHOLD: {env_threshold}")
    else:
        print("   No FRAUD_THRESHOLD environment variable found")

if __name__ == "__main__":
    check_threshold_loading()