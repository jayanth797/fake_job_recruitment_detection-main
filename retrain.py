"""
Automated retraining pipeline.

Steps:
- Read config.yaml for paths and versioning format
- Run training (train_pipeline_full.py) for specified models
- Run threshold selection if needed (LR/XGB already compute on val; kept for compatibility)
- Save artifacts to versioned directory (models/v{n}/)
- Optionally archive previous version

Exit codes:
- 0 on success
- non-zero on failure
"""

import os
import sys
import shutil
import datetime as dt
import subprocess
import yaml


def read_config(path: str = 'config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def next_version_dir(base: str = 'models') -> str:
    os.makedirs(base, exist_ok=True)
    existing = [d for d in os.listdir(base) if d.startswith('v') and os.path.isdir(os.path.join(base, d))]
    nums = []
    for d in existing:
        try:
            nums.append(int(d[1:]))
        except Exception:
            pass
    nxt = (max(nums) + 1) if nums else 1
    return os.path.join(base, f'v{nxt}')


def copy_current_to_versioned(dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    for name in ['best_lr.joblib', 'best_xgb.joblib', 'vectorizer.joblib',
                 'lr_threshold.json', 'xgb_threshold.json']:
        src = os.path.join('models', name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
    # DistilBERT
    bert_src = os.path.join('models', 'distilbert')
    if os.path.isdir(bert_src):
        bert_dst = os.path.join(dst_dir, 'distilbert')
        if os.path.exists(bert_dst):
            shutil.rmtree(bert_dst)
        shutil.copytree(bert_src, bert_dst)


def main():
    cfg = read_config('config.yaml')
    models = cfg['retrain'].get('models', ['xgb'])
    csv_path = cfg['retrain'].get('csv', 'final_jobs.csv')
    use_optuna = cfg['retrain'].get('optuna', False)

    # Run training
    cmd = ['venv\\Scripts\\python.exe', 'train_pipeline_full.py', '--csv', csv_path, '--models'] + models
    if use_optuna:
        cmd.append('--optuna')
    print('Running:', ' '.join(cmd))
    code = subprocess.call(cmd)
    if code != 0:
        print('Training failed'); sys.exit(code)

    # Select thresholds (models already save thresholds; kept to support external selectors)
    if os.path.exists('select_threshold.py'):
        subprocess.call(['venv\\Scripts\\python.exe', 'select_threshold.py'])

    # Version artifacts
    ver_dir = next_version_dir('models')
    copy_current_to_versioned(ver_dir)
    print('Artifacts versioned at:', ver_dir)

    # Optionally archive old models (placeholder)
    # e.g., compress directory, upload to object storage

    print('Retrain completed OK.')


if __name__ == '__main__':
    main()




