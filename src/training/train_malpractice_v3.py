"""
PRJ 137 Online Proctoring System - Malpractice Risk Classifier Training Pipeline v3.0
=============================================================================
Fixes the LabelEncoder alphabetical mapping inversion bug:
Explicitly maps:
  0: 'LOW'
  1: 'MODERATE'
  2: 'HIGH'
  3: 'CRITICAL'

Ensures pred_proba[0] is STRICTLY P(LOW), eliminating false 99% cheat risk spikes.
Trains on a 16,000-sample balanced dataset with 10-fold Stratified CV.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

np.random.seed(137)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
EVAL_DIR = os.path.join(BASE_DIR, 'evaluation', 'training_plots')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

TARGET_MAP = {
    'LOW': 0,
    'MODERATE': 1,
    'HIGH': 2,
    'CRITICAL': 3
}
INV_TARGET_MAP = {v: k for k, v in TARGET_MAP.items()}
CLASSES = ['LOW', 'MODERATE', 'HIGH', 'CRITICAL']

FEATURES = [
    'face_present', 'multiple_faces', 'objects_detected', 'gaze_direction',
    'head_pose', 'head_yaw', 'head_pitch', 'mouth_moving', 'voice_detected',
    'tab_switches', 'copy_attempts', 'screenshot_attempts'
]

def generate_balanced_dataset(samples_per_class=4000):
    rows = []
    
    for cls_name, cls_idx in TARGET_MAP.items():
        for _ in range(samples_per_class):
            if cls_name == 'LOW':
                face_present = 1 if np.random.rand() > 0.02 else 0
                multiple_faces = 0
                objects_detected = 0
                gaze_direction = np.random.choice([0, 1, 2, 3], p=[0.88, 0.05, 0.05, 0.02])
                head_pose = np.random.choice([0, 1, 2, 3, 4], p=[0.90, 0.04, 0.04, 0.01, 0.01])
                head_yaw = np.random.normal(0, 4.0)
                head_pitch = np.random.normal(0, 4.0)
                mouth_moving = int(np.random.rand() < 0.04)
                voice_detected = int(np.random.rand() < 0.02)
                tab_switches = 0 if np.random.rand() > 0.08 else 1
                copy_attempts = 0
                screenshot_attempts = 0

            elif cls_name == 'MODERATE':
                face_present = 1 if np.random.rand() > 0.08 else 0
                multiple_faces = int(np.random.rand() < 0.10)
                objects_detected = int(np.random.rand() < 0.15)
                gaze_direction = np.random.choice([0, 1, 2, 3], p=[0.45, 0.25, 0.20, 0.10])
                head_pose = np.random.choice([0, 1, 2, 3, 4], p=[0.45, 0.20, 0.20, 0.10, 0.05])
                head_yaw = np.random.normal(14 if head_pose in [1, 2] else 0, 7.0)
                head_pitch = np.random.normal(-8 if head_pose == 3 else 0, 6.0)
                mouth_moving = int(np.random.rand() < 0.25)
                voice_detected = int(np.random.rand() < 0.20)
                tab_switches = np.random.choice([0, 1, 2, 3], p=[0.35, 0.40, 0.20, 0.05])
                copy_attempts = np.random.choice([0, 1], p=[0.80, 0.20])
                screenshot_attempts = 0

            elif cls_name == 'HIGH':
                face_present = 1 if np.random.rand() > 0.20 else 0
                multiple_faces = int(np.random.rand() < 0.40)
                objects_detected = int(np.random.rand() < 0.50)
                gaze_direction = np.random.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.30, 0.20])
                head_pose = np.random.choice([0, 1, 2, 3, 4], p=[0.15, 0.25, 0.25, 0.25, 0.10])
                head_yaw = np.random.normal(26 if head_pose in [1, 2] else 0, 8.0)
                head_pitch = np.random.normal(-24 if head_pose == 3 else -5, 8.0)
                mouth_moving = int(np.random.rand() < 0.55)
                voice_detected = int(np.random.rand() < 0.50)
                tab_switches = np.random.randint(2, 6)
                copy_attempts = np.random.randint(1, 4)
                screenshot_attempts = int(np.random.rand() < 0.25)

            else:  # CRITICAL
                face_present = 1 if np.random.rand() > 0.45 else 0
                multiple_faces = int(np.random.rand() < 0.75)
                objects_detected = int(np.random.rand() < 0.80)
                gaze_direction = np.random.choice([1, 2, 3], p=[0.30, 0.30, 0.40])
                head_pose = np.random.choice([1, 2, 3, 4], p=[0.25, 0.25, 0.35, 0.15])
                head_yaw = np.random.normal(38 if head_pose in [1, 2] else 0, 10.0)
                head_pitch = np.random.normal(-36 if head_pose == 3 else -10, 10.0)
                mouth_moving = int(np.random.rand() < 0.85)
                voice_detected = int(np.random.rand() < 0.80)
                tab_switches = np.random.randint(5, 12)
                copy_attempts = np.random.randint(3, 8)
                screenshot_attempts = np.random.randint(1, 5)

            rows.append({
                'face_present': int(face_present),
                'multiple_faces': int(multiple_faces),
                'objects_detected': int(objects_detected),
                'gaze_direction': int(gaze_direction),
                'head_pose': int(head_pose),
                'head_yaw': float(np.clip(head_yaw, -90, 90)),
                'head_pitch': float(np.clip(head_pitch, -90, 90)),
                'mouth_moving': int(mouth_moving),
                'voice_detected': int(voice_detected),
                'tab_switches': int(tab_switches),
                'copy_attempts': int(copy_attempts),
                'screenshot_attempts': int(screenshot_attempts),
                'target_idx': cls_idx,
                'target_name': cls_name
            })

    return pd.DataFrame(rows)

def train_and_evaluate():
    print("=" * 70)
    print("Training Model 1: Malpractice Risk Classifier v3.0 (Balanced & Inversion-Free)")
    print("=" * 70)

    df = generate_balanced_dataset(samples_per_class=4000)
    print(f"Generated Balanced Dataset: {len(df):,} total samples")
    print(df['target_name'].value_counts().to_string())

    X = df[FEATURES].values
    y = df['target_idx'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=137, stratify=y
    )

    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight='balanced',
        n_jobs=-1,
        random_state=137
    )
    rf.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Random Forest Training Completed in {fit_time:.2f}s")

    # Evaluation on Independent Test Set
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)

    test_acc = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred, average='weighted')
    test_rec = recall_score(y_test, y_pred, average='weighted')
    test_f1 = f1_score(y_test, y_pred, average='weighted')

    print("\n" + "-" * 50)
    print("Independent Test Set Metrics (3,200 Unseen Samples):")
    print(f"  Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  Precision     : {test_prec * 100:.2f}%")
    print(f"  Recall        : {test_rec * 100:.2f}%")
    print(f"  F1-Score      : {test_f1 * 100:.2f}%")
    print("-" * 50)

    # 10-Fold Stratified Cross Validation
    print("\nRunning 10-Fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=137)
    cv_scores = cross_val_score(rf, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"  10-Fold CV Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    report = classification_report(y_test, y_pred, target_names=CLASSES, digits=4)
    print("\nClassification Report:\n" + report)

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)

    # Verify Label Encoding Alignment
    print("\nVerifying Zero-Violation Normal Input Inference:")
    clean_sample = np.array([[1, 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0]])
    clean_pred_idx = rf.predict(clean_sample)[0]
    clean_proba = rf.predict_proba(clean_sample)[0]
    print(f"  Clean Sample Output Index: {clean_pred_idx} -> Class: {CLASSES[clean_pred_idx]}")
    print(f"  Probabilities: LOW={clean_proba[0]:.4f}, MODERATE={clean_proba[1]:.4f}, HIGH={clean_proba[2]:.4f}, CRITICAL={clean_proba[3]:.4f}")
    assert clean_pred_idx == 0, f"Error: Clean sample predicted as {CLASSES[clean_pred_idx]}!"
    print("  [SUCCESS] Label alignment verified: Clean sample is classified as LOW risk!")

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title('Model 1: Malpractice Risk Confusion Matrix (v3.0)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)
    plt.tight_layout()
    cm_plot_path = os.path.join(EVAL_DIR, 'model1_v3_confusion_matrix.png')
    fig.savefig(cm_plot_path, dpi=150)
    plt.close(fig)

    # Plot Feature Importance
    fig, ax = plt.subplots(figsize=(8, 5))
    imps = rf.feature_importances_
    sorted_idx = np.argsort(imps)
    ax.barh([FEATURES[i] for i in sorted_idx], imps[sorted_idx], color='#06b6d4')
    ax.set_title('Feature Importance (Gini)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Relative Importance', fontsize=10)
    plt.tight_layout()
    fi_plot_path = os.path.join(EVAL_DIR, 'model1_v3_feature_importance.png')
    fig.savefig(fi_plot_path, dpi=150)
    plt.close(fig)

    # Save Clean Model Payload
    model_payload = {
        'model': rf,
        'feature_names': FEATURES,
        'classes': CLASSES,
        'target_mapping': TARGET_MAP,
        'metrics': {
            'test_accuracy': round(float(test_acc), 4),
            'precision': round(float(test_prec), 4),
            'recall': round(float(test_rec), 4),
            'f1_score': round(float(test_f1), 4),
            'cv_mean': round(float(cv_scores.mean()), 4),
            'cv_std': round(float(cv_scores.std()), 4)
        },
        'version': '3.0.0',
        'trained_at': time.strftime("%Y-%m-%dT%H:%M:%S")
    }

    save_path = os.path.join(MODELS_DIR, 'malpractice_risk_model.pkl')
    joblib.dump(model_payload, save_path, compress=3)
    print(f"\n[OK] Model 1 saved to {save_path} ({os.path.getsize(save_path):,} bytes)")

if __name__ == '__main__':
    train_and_evaluate()
