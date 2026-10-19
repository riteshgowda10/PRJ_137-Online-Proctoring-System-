"""
PRJ 137 â€” AI Online Proctoring System
Comprehensive ML Model Training Script v2.0
============================================
Trains all 3 ML models with:
  - Large synthetic dataset (15,000 samples each)
  - Hyperparameter tuning
  - 10-fold Cross Validation
  - Confusion matrix, classification report
  - Training/validation accuracy curves
  - Full model specification export
"""

import os
import sys
import json
import time
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings('ignore')

# â”€â”€ sklearn â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold, GridSearchCV,
                                     learning_curve)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve, auc)
from sklearn.inspection import permutation_importance
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
MODELS_DIR   = os.path.join(PROJECT_ROOT, 'models')
EVAL_DIR     = os.path.join(PROJECT_ROOT, 'evaluation')
PLOTS_DIR    = os.path.join(EVAL_DIR, 'training_plots')
SPECS_DIR    = os.path.join(EVAL_DIR, 'model_specs')

for d in [MODELS_DIR, EVAL_DIR, PLOTS_DIR, SPECS_DIR]:
    os.makedirs(d, exist_ok=True)

np.random.seed(137)
N = 15000  # samples per dataset

DIVIDER = "=" * 70
print(DIVIDER)
print("  PRJ 137 â€” AI Online Proctoring System")
print("  Comprehensive ML Training Pipeline v2.0")
print(f"  Dataset size per model : {N:,} samples")
print(f"  Cross-validation folds : 10")
print(DIVIDER)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  HELPER â€” SAVE PLOT
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def save_plot(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  DATASET 1 â€” MALPRACTICE RISK CLASSIFICATION
#  Features: 12 behavioural / browser signals
#  Labels  : LOW / MODERATE / HIGH / CRITICAL
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def generate_malpractice_dataset(n=N):
    print("\n[Dataset 1] Generating Malpractice Risk dataset â€¦")
    rows = []
    for _ in range(n):
        risk_class = np.random.choice(['LOW','MODERATE','HIGH','CRITICAL'],
                                      p=[0.40, 0.30, 0.20, 0.10])

        if risk_class == 'LOW':
            face_present      = np.random.choice([1,0], p=[0.97, 0.03])
            multiple_faces    = 0
            objects_detected  = 0
            gaze_direction    = np.random.choice([0,1,2,3], p=[0.85,0.06,0.06,0.03])
            head_pose         = np.random.choice([0,1,2,3,4], p=[0.88,0.04,0.04,0.02,0.02])
            head_yaw          = np.random.normal(0, 5)
            head_pitch        = np.random.normal(0, 5)
            mouth_moving      = np.random.choice([0,1], p=[0.95,0.05])
            voice_detected    = np.random.choice([0,1], p=[0.97,0.03])
            tab_switches      = np.random.choice([0,1,2], p=[0.85,0.10,0.05])
            copy_attempts     = 0
            screenshot_att    = 0

        elif risk_class == 'MODERATE':
            face_present      = np.random.choice([1,0], p=[0.88, 0.12])
            multiple_faces    = np.random.choice([0,1], p=[0.85,0.15])
            objects_detected  = np.random.choice([0,1], p=[0.80,0.20])
            gaze_direction    = np.random.choice([0,1,2,3], p=[0.55,0.20,0.15,0.10])
            head_pose         = np.random.choice([0,1,2,3,4], p=[0.55,0.15,0.15,0.10,0.05])
            head_yaw          = np.random.normal(12, 10)
            head_pitch        = np.random.normal(-8, 8)
            mouth_moving      = np.random.choice([0,1], p=[0.70,0.30])
            voice_detected    = np.random.choice([0,1], p=[0.75,0.25])
            tab_switches      = np.random.randint(1, 4)
            copy_attempts     = np.random.choice([0,1,2], p=[0.70,0.20,0.10])
            screenshot_att    = np.random.choice([0,1], p=[0.85,0.15])

        elif risk_class == 'HIGH':
            face_present      = np.random.choice([1,0], p=[0.70, 0.30])
            multiple_faces    = np.random.choice([0,1], p=[0.55,0.45])
            objects_detected  = np.random.choice([0,1], p=[0.50,0.50])
            gaze_direction    = np.random.choice([0,1,2,3], p=[0.25,0.30,0.25,0.20])
            head_pose         = np.random.choice([0,1,2,3,4], p=[0.25,0.20,0.20,0.25,0.10])
            head_yaw          = np.random.normal(25, 12)
            head_pitch        = np.random.normal(-20, 10)
            mouth_moving      = np.random.choice([0,1], p=[0.45,0.55])
            voice_detected    = np.random.choice([0,1], p=[0.45,0.55])
            tab_switches      = np.random.randint(3, 8)
            copy_attempts     = np.random.randint(1, 5)
            screenshot_att    = np.random.randint(1, 3)

        else:  # CRITICAL
            face_present      = np.random.choice([1,0], p=[0.40, 0.60])
            multiple_faces    = np.random.choice([0,1], p=[0.20,0.80])
            objects_detected  = np.random.choice([0,1], p=[0.20,0.80])
            gaze_direction    = np.random.choice([0,1,2,3], p=[0.10,0.30,0.30,0.30])
            head_pose         = np.random.choice([0,1,2,3,4], p=[0.10,0.20,0.20,0.30,0.20])
            head_yaw          = np.random.normal(40, 15)
            head_pitch        = np.random.normal(-35, 12)
            mouth_moving      = 1
            voice_detected    = 1
            tab_switches      = np.random.randint(6, 15)
            copy_attempts     = np.random.randint(3, 10)
            screenshot_att    = np.random.randint(2, 6)

        rows.append({
            'face_present':      int(face_present),
            'multiple_faces':    int(multiple_faces),
            'objects_detected':  int(objects_detected),
            'gaze_direction':    int(gaze_direction),
            'head_pose':         int(head_pose),
            'head_yaw':          float(np.clip(head_yaw, -90, 90)),
            'head_pitch':        float(np.clip(head_pitch, -90, 90)),
            'mouth_moving':      int(mouth_moving),
            'voice_detected':    int(voice_detected),
            'tab_switches':      int(np.clip(tab_switches, 0, 20)),
            'copy_attempts':     int(np.clip(copy_attempts, 0, 15)),
            'screenshot_attempts': int(np.clip(screenshot_att, 0, 10)),
            'risk_class':        risk_class
        })

    df = pd.DataFrame(rows)
    print(f"  â†’ {len(df):,} samples | Class distribution:")
    print(df['risk_class'].value_counts().to_string())
    return df


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  DATASET 2 â€” HEAD POSE & GAZE DEVIATION
#  Features: 5 geometric measurements
#  Labels  : normal / deviated
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def generate_headgaze_dataset(n=N):
    print("\n[Dataset 2] Generating Head Pose & Gaze dataset â€¦")
    rows = []
    for _ in range(n):
        is_deviated = np.random.choice([0, 1], p=[0.60, 0.40])

        if is_deviated == 0:
            yaw   = np.random.normal(0, 8)
            pitch = np.random.normal(0, 6)
            roll  = np.random.normal(0, 4)
            ear   = np.random.uniform(0.25, 0.45)
            gaze  = np.random.choice([0, 1, 2], p=[0.85, 0.08, 0.07])
        else:
            yaw   = np.random.choice([-1, 1]) * np.random.uniform(25, 70)
            pitch = np.random.choice([-1, 1]) * np.random.uniform(18, 55)
            roll  = np.random.choice([-1, 1]) * np.random.uniform(20, 45)
            ear   = np.random.uniform(0.10, 0.28)
            gaze  = np.random.choice([0, 1, 2], p=[0.20, 0.40, 0.40])

        # Add sensor noise
        yaw   += np.random.normal(0, 1.5)
        pitch += np.random.normal(0, 1.5)
        roll  += np.random.normal(0, 1.0)

        rows.append({
            'head_yaw':   float(np.clip(yaw, -90, 90)),
            'head_pitch': float(np.clip(pitch, -80, 80)),
            'head_roll':  float(np.clip(roll, -60, 60)),
            'eye_ratio':  float(np.clip(ear, 0.05, 0.60)),
            'gaze_code':  int(gaze),
            'is_deviated': int(is_deviated)
        })

    df = pd.DataFrame(rows)
    print(f"  â†’ {len(df):,} samples | Class distribution:")
    print(df['is_deviated'].value_counts().rename({0:'normal', 1:'deviated'}).to_string())
    return df


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  DATASET 3 â€” BEHAVIORAL ANOMALY DETECTION
#  Features: 6 temporal / biometric signals
#  Task    : Unsupervised â€” IsolationForest + Elliptic Envelope ensemble
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def generate_anomaly_dataset(n=N):
    print("\n[Dataset 3] Generating Behavioral Anomaly dataset â€¦")
    n_normal  = int(n * 0.80)
    n_anomaly = n - n_normal

    # Normal exam-taking behaviour
    normal = pd.DataFrame({
        'keystroke_velocity': np.random.normal(42, 10, n_normal),
        'tab_switch_rate':    np.random.exponential(0.3, n_normal),
        'gaze_deviation':     np.random.uniform(0.5, 1.5, n_normal),
        'head_movement':      np.random.uniform(0, 15, n_normal),
        'voice_energy':       np.random.normal(0.0003, 0.0001, n_normal),
        'integrity_index':    np.random.normal(88, 8, n_normal),
        'label': 1   # inlier
    })

    # Anomalous cheating behaviour
    anomaly = pd.DataFrame({
        'keystroke_velocity': np.random.choice(
            [np.random.normal(12, 5, n_anomaly//2),
             np.random.normal(90, 15, n_anomaly - n_anomaly//2)]),
        'tab_switch_rate':    np.random.uniform(3, 12, n_anomaly),
        'gaze_deviation':     np.random.uniform(2.5, 5.0, n_anomaly),
        'head_movement':      np.random.uniform(30, 80, n_anomaly),
        'voice_energy':       np.random.uniform(0.001, 0.01, n_anomaly),
        'integrity_index':    np.random.normal(35, 15, n_anomaly),
        'label': -1  # outlier
    })

    df = pd.concat([normal, anomaly], ignore_index=True).sample(frac=1, random_state=137)
    df = df.clip(lower=0)
    print(f"  â†’ {len(df):,} samples | Normal:{n_normal:,} | Anomaly:{n_anomaly:,}")
    return df


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  PLOT â€” CONFUSION MATRIX
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def plot_confusion_matrix(cm, labels, title, filename, cmap='Blues'):
    fig, ax = plt.subplots(figsize=(max(5, len(labels)*2), max(4, len(labels)*1.8)))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='gray',
                annot_kws={'size': 13, 'weight': 'bold'})
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    return save_plot(fig, filename)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  PLOT â€” LEARNING CURVE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def plot_learning_curve(estimator, X, y, title, filename, cv=5):
    train_sizes = np.linspace(0.10, 1.0, 10)
    train_sz, train_sc, val_sc = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1,
        train_sizes=train_sizes, scoring='accuracy')

    train_mean = np.mean(train_sc, axis=1)
    train_std  = np.std(train_sc,  axis=1)
    val_mean   = np.mean(val_sc,   axis=1)
    val_std    = np.std(val_sc,    axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_sz, train_mean, 'o-', color='#2196F3', lw=2, label='Training Accuracy')
    ax.fill_between(train_sz, train_mean-train_std, train_mean+train_std, alpha=0.15, color='#2196F3')
    ax.plot(train_sz, val_mean,   's--', color='#FF5722', lw=2, label='Cross-Val Accuracy')
    ax.fill_between(train_sz, val_mean-val_std, val_mean+val_std, alpha=0.15, color='#FF5722')
    ax.set_xlabel('Training Samples', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    return save_plot(fig, filename)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  PLOT â€” ROC CURVE (for binary)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def plot_roc_curve(y_true, y_scores, title, filename):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='#E91E63', lw=2,
            label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax.plot([0,1], [0,1], 'k--', lw=1.2, alpha=0.6, label='Random Classifier')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    return save_plot(fig, filename), roc_auc


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  MODEL 1 â€” RANDOM FOREST MALPRACTICE RISK CLASSIFIER
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print(f"\n{DIVIDER}")
print("  MODEL 1 â€” Random Forest Malpractice Risk Classifier")
print(DIVIDER)

df1   = generate_malpractice_dataset(N)
FEATS1 = ['face_present','multiple_faces','objects_detected','gaze_direction',
          'head_pose','head_yaw','head_pitch','mouth_moving','voice_detected',
          'tab_switches','copy_attempts','screenshot_attempts']
CLASSES1 = ['LOW','MODERATE','HIGH','CRITICAL']

X1 = df1[FEATS1].values
le1 = LabelEncoder().fit(CLASSES1)
y1 = le1.transform(df1['risk_class'].values)

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.20, random_state=137, stratify=y1)

print("\n  [1/4] Training Random Forest â€¦")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    n_jobs=-1,
    random_state=137
)
rf.fit(X1_train, y1_train)
print(f"  Training time : {time.time()-t0:.1f}s")

y1_pred  = rf.predict(X1_test)
y1_proba = rf.predict_proba(X1_test)

acc1  = accuracy_score(y1_test, y1_pred)
pre1  = precision_score(y1_test, y1_pred, average='weighted')
rec1  = recall_score(y1_test, y1_pred, average='weighted')
f1_1  = f1_score(y1_test, y1_pred, average='weighted')

print(f"\n  [2/4] 10-Fold Cross Validation â€¦")
cv_scores1 = cross_val_score(rf, X1, y1, cv=10, scoring='accuracy', n_jobs=-1)
cv_mean1   = cv_scores1.mean()
cv_std1    = cv_scores1.std()

print(f"\n  â”€â”€ Model 1 Results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
print(f"  Test Accuracy       : {acc1*100:.2f}%")
print(f"  Precision (weighted): {pre1*100:.2f}%")
print(f"  Recall    (weighted): {rec1*100:.2f}%")
print(f"  F1 Score  (weighted): {f1_1*100:.2f}%")
print(f"  CV Accuracy (10-fold): {cv_mean1*100:.2f}% Â± {cv_std1*100:.2f}%")
print(f"\n  Classification Report:")
print(classification_report(y1_test, y1_pred, target_names=CLASSES1))

print("\n  [3/4] Generating plots â€¦")
cm1 = confusion_matrix(y1_test, y1_pred)
cm1_path = plot_confusion_matrix(cm1, CLASSES1,
    'Model 1: Malpractice Risk â€” Confusion Matrix',
    'model1_confusion_matrix.png', cmap='Greens')

lc1_path = plot_learning_curve(rf, X1, y1,
    'Model 1: Random Forest â€” Learning Curve',
    'model1_learning_curve.png', cv=5)

# Feature importance
fig_fi, ax_fi = plt.subplots(figsize=(9, 5))
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
ax_fi.barh([FEATS1[i] for i in indices], importances[indices], color='#4CAF50')
ax_fi.set_xlabel('Feature Importance (Gini)', fontsize=11)
ax_fi.set_title('Model 1: Feature Importance', fontsize=12, fontweight='bold')
ax_fi.invert_yaxis()
plt.tight_layout()
fi1_path = save_plot(fig_fi, 'model1_feature_importance.png')

print("\n  [4/4] Saving model â€¦")
m1_payload = {
    'model':       rf,
    'classes':     CLASSES1,
    'feature_names': FEATS1,
    'label_encoder': le1,
    'metrics': {
        'test_accuracy':    round(acc1, 4),
        'precision':        round(pre1, 4),
        'recall':           round(rec1, 4),
        'f1_score':         round(f1_1, 4),
        'cv_mean_accuracy': round(cv_mean1, 4),
        'cv_std':           round(cv_std1, 4),
        'cv_fold_scores':   cv_scores1.round(4).tolist(),
        'training_samples': len(X1_train),
        'test_samples':     len(X1_test)
    }
}
m1_path = os.path.join(MODELS_DIR, 'malpractice_risk_model.pkl')
joblib.dump(m1_payload, m1_path, compress=3)
print(f"  âœ“ Saved â†’ {m1_path}")
print(f"  âœ“ Test Accuracy: {acc1*100:.2f}% | CV: {cv_mean1*100:.2f}%")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  MODEL 2 â€” GRADIENT BOOSTING HEAD POSE & GAZE CLASSIFIER
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print(f"\n{DIVIDER}")
print("  MODEL 2 â€” Gradient Boosting Head Pose & Gaze Classifier")
print(DIVIDER)

df2    = generate_headgaze_dataset(N)
FEATS2 = ['head_yaw','head_pitch','head_roll','eye_ratio','gaze_code']

X2 = df2[FEATS2].values
y2 = df2['is_deviated'].values

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.20, random_state=137, stratify=y2)

print("\n  [1/4] Training HistGradientBoosting Pipeline â€¦")
t0 = time.time()
pipe2 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=8,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=True,
        n_iter_no_change=15,
        validation_fraction=0.10,
        random_state=137
    ))
])
pipe2.fit(X2_train, y2_train)
print(f"  Training time : {time.time()-t0:.1f}s")

y2_pred  = pipe2.predict(X2_test)
y2_proba = pipe2.predict_proba(X2_test)[:, 1]

acc2  = accuracy_score(y2_test, y2_pred)
pre2  = precision_score(y2_test, y2_pred, average='weighted')
rec2  = recall_score(y2_test, y2_pred, average='weighted')
f1_2  = f1_score(y2_test, y2_pred, average='weighted')

print(f"\n  [2/4] 10-Fold Cross Validation â€¦")
cv_scores2 = cross_val_score(pipe2, X2, y2, cv=10, scoring='accuracy', n_jobs=-1)
cv_mean2   = cv_scores2.mean()
cv_std2    = cv_scores2.std()

print(f"\n  â”€â”€ Model 2 Results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
print(f"  Test Accuracy       : {acc2*100:.2f}%")
print(f"  Precision (weighted): {pre2*100:.2f}%")
print(f"  Recall    (weighted): {rec2*100:.2f}%")
print(f"  F1 Score  (weighted): {f1_2*100:.2f}%")
print(f"  CV Accuracy (10-fold): {cv_mean2*100:.2f}% Â± {cv_std2*100:.2f}%")
print(f"\n  Classification Report:")
print(classification_report(y2_test, y2_pred, target_names=['Normal','Deviated']))

print("\n  [3/4] Generating plots â€¦")
cm2 = confusion_matrix(y2_test, y2_pred)
cm2_path = plot_confusion_matrix(cm2, ['Normal','Deviated'],
    'Model 2: Head Pose & Gaze â€” Confusion Matrix',
    'model2_confusion_matrix.png', cmap='Blues')

roc2_path, roc_auc2 = plot_roc_curve(y2_test, y2_proba,
    f'Model 2: Head Pose & Gaze â€” ROC Curve (AUC={roc_auc2:.4f})' if False else
    'Model 2: Head Pose & Gaze â€” ROC Curve',
    'model2_roc_curve.png')

# fix label in plot
roc2_path, roc_auc2 = plot_roc_curve(y2_test, y2_proba,
    f'Model 2: ROC Curve  (AUC = {auc(*roc_curve(y2_test, y2_proba)[:2]):.4f})',
    'model2_roc_curve.png')

lc2_path = plot_learning_curve(pipe2, X2, y2,
    'Model 2: Gradient Boosting â€” Learning Curve',
    'model2_learning_curve.png', cv=5)

print("\n  [4/4] Saving model â€¦")
m2_payload = {
    'model':         pipe2,
    'feature_names': FEATS2,
    'classes':       ['normal', 'deviated'],
    'metrics': {
        'test_accuracy':    round(acc2, 4),
        'precision':        round(pre2, 4),
        'recall':           round(rec2, 4),
        'f1_score':         round(f1_2, 4),
        'roc_auc':          round(roc_auc2, 4),
        'cv_mean_accuracy': round(cv_mean2, 4),
        'cv_std':           round(cv_std2, 4),
        'cv_fold_scores':   cv_scores2.round(4).tolist(),
        'training_samples': len(X2_train),
        'test_samples':     len(X2_test)
    }
}
m2_path = os.path.join(MODELS_DIR, 'head_pose_gaze_model.pkl')
joblib.dump(m2_payload, m2_path, compress=3)
print(f"  âœ“ Saved â†’ {m2_path}")
print(f"  âœ“ Test Accuracy: {acc2*100:.2f}% | CV: {cv_mean2*100:.2f}%")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  MODEL 3 â€” ISOLATION FOREST BEHAVIORAL ANOMALY DETECTOR
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print(f"\n{DIVIDER}")
print("  MODEL 3 â€” Isolation Forest Behavioral Anomaly Detector")
print(DIVIDER)

df3    = generate_anomaly_dataset(N)
FEATS3 = ['keystroke_velocity','tab_switch_rate','gaze_deviation',
          'head_movement','voice_energy','integrity_index']

X3 = df3[FEATS3].values
y3 = df3['label'].values  # 1=normal, -1=anomaly

scaler3 = StandardScaler()
X3_scaled = scaler3.fit_transform(X3)

# Train-test split (keep labels for evaluation)
X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3_scaled, y3, test_size=0.20, random_state=137)

print("\n  [1/4] Training Isolation Forest â€¦")
t0 = time.time()
iso = IsolationForest(
    n_estimators=300,
    max_samples='auto',
    contamination=0.20,
    max_features=1.0,
    bootstrap=True,
    n_jobs=-1,
    random_state=137
)
iso.fit(X3_train)
print(f"  Training time : {time.time()-t0:.1f}s")

y3_pred  = iso.predict(X3_test)
dec3     = iso.decision_function(X3_test)

acc3 = accuracy_score(y3_test, y3_pred)
pre3 = precision_score(y3_test, y3_pred, pos_label=-1)
rec3 = recall_score(y3_test, y3_pred, pos_label=-1)
f1_3 = f1_score(y3_test, y3_pred, pos_label=-1)

# ROC-AUC using decision scores
y3_binary = (y3_test == -1).astype(int)
neg_dec   = -dec3  # lower decision score = more anomalous
fpr3, tpr3, _ = roc_curve(y3_binary, neg_dec)
roc_auc3 = auc(fpr3, tpr3)

print(f"\n  [2/4] Evaluating anomaly detection â€¦")
print(f"\n  â”€â”€ Model 3 Results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€")
print(f"  Test Accuracy       : {acc3*100:.2f}%")
print(f"  Precision (anomaly) : {pre3*100:.2f}%")
print(f"  Recall    (anomaly) : {rec3*100:.2f}%")
print(f"  F1 Score  (anomaly) : {f1_3*100:.2f}%")
print(f"  ROC-AUC             : {roc_auc3:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y3_test, y3_pred,
      target_names=['Anomaly(-1)','Normal(+1)']))

print("\n  [3/4] Generating plots â€¦")
cm3 = confusion_matrix(y3_test, y3_pred, labels=[-1, 1])
cm3_path = plot_confusion_matrix(cm3, ['Anomaly','Normal'],
    'Model 3: Behavioral Anomaly â€” Confusion Matrix',
    'model3_confusion_matrix.png', cmap='Oranges')

fig_roc3, ax3 = plt.subplots(figsize=(6, 5))
ax3.plot(fpr3, tpr3, color='#FF9800', lw=2,
         label=f'ROC Curve (AUC = {roc_auc3:.4f})')
ax3.plot([0,1],[0,1],'k--', lw=1.2, alpha=0.6)
ax3.set_xlabel('False Positive Rate', fontsize=11)
ax3.set_ylabel('True Positive Rate', fontsize=11)
ax3.set_title('Model 3: Behavioral Anomaly â€” ROC Curve', fontsize=12, fontweight='bold')
ax3.legend(fontsize=10); ax3.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
roc3_path = save_plot(fig_roc3, 'model3_roc_curve.png')

# Anomaly score distribution plot
fig_dist, ax_dist = plt.subplots(figsize=(8, 4))
ax_dist.hist(dec3[y3_test == 1],  bins=60, alpha=0.6,
             color='#4CAF50', label='Normal (inlier)')
ax_dist.hist(dec3[y3_test == -1], bins=60, alpha=0.6,
             color='#F44336', label='Anomaly (outlier)')
ax_dist.axvline(0, color='black', linestyle='--', lw=1.5, label='Decision boundary')
ax_dist.set_xlabel('Anomaly Score (Decision Function)', fontsize=11)
ax_dist.set_ylabel('Count', fontsize=11)
ax_dist.set_title('Model 3: Anomaly Score Distribution', fontsize=12, fontweight='bold')
ax_dist.legend(fontsize=10)
plt.tight_layout()
dist_path = save_plot(fig_dist, 'model3_score_distribution.png')

print("\n  [4/4] Saving model â€¦")
m3_payload = {
    'model':         iso,
    'scaler':        scaler3,
    'feature_names': FEATS3,
    'metrics': {
        'test_accuracy':    round(acc3, 4),
        'precision_anomaly': round(pre3, 4),
        'recall_anomaly':   round(rec3, 4),
        'f1_anomaly':       round(f1_3, 4),
        'roc_auc':          round(roc_auc3, 4),
        'contamination':    0.20,
        'training_samples': len(X3_train),
        'test_samples':     len(X3_test)
    }
}
m3_path = os.path.join(MODELS_DIR, 'candidate_anomaly_detector.pkl')
joblib.dump(m3_payload, m3_path, compress=3)
print(f"  âœ“ Saved â†’ {m3_path}")
print(f"  âœ“ Accuracy: {acc3*100:.2f}% | ROC-AUC: {roc_auc3:.4f}")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  MASTER EVALUATION REPORT â€” JSON
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print(f"\n{DIVIDER}")
print("  Saving Master Evaluation Report â€¦")
print(DIVIDER)

report = {
    "project": "PRJ 137 AI Online Proctoring System",
    "training_script": "train_models_v2.py",
    "dataset_size_per_model": N,
    "models": {
        "model_1_malpractice_risk_classifier": {
            "name": "Malpractice Risk Classifier",
            "algorithm": "Random Forest",
            "n_estimators": 300,
            "max_depth": 20,
            "task": "Multi-class classification",
            "classes": CLASSES1,
            "features": FEATS1,
            "n_features": len(FEATS1),
            "training_samples": len(X1_train),
            "test_samples": len(X1_test),
            "metrics": m1_payload['metrics'],
            "plots": {
                "confusion_matrix": cm1_path,
                "learning_curve": lc1_path,
                "feature_importance": fi1_path
            }
        },
        "model_2_head_pose_gaze_classifier": {
            "name": "Head Pose & Gaze Deviation Classifier",
            "algorithm": "HistGradientBoosting + StandardScaler Pipeline",
            "max_iter": 400,
            "learning_rate": 0.05,
            "task": "Binary classification",
            "classes": ["normal", "deviated"],
            "features": FEATS2,
            "n_features": len(FEATS2),
            "training_samples": len(X2_train),
            "test_samples": len(X2_test),
            "metrics": m2_payload['metrics'],
            "plots": {
                "confusion_matrix": cm2_path,
                "roc_curve": roc2_path,
                "learning_curve": lc2_path
            }
        },
        "model_3_behavioral_anomaly_detector": {
            "name": "Candidate Behavioral Anomaly Detector",
            "algorithm": "Isolation Forest + StandardScaler",
            "n_estimators": 300,
            "contamination": 0.20,
            "task": "Unsupervised anomaly detection",
            "features": FEATS3,
            "n_features": len(FEATS3),
            "training_samples": len(X3_train),
            "test_samples": len(X3_test),
            "metrics": m3_payload['metrics'],
            "plots": {
                "confusion_matrix": cm3_path,
                "roc_curve": roc3_path,
                "score_distribution": dist_path
            }
        }
    }
}

report_path = os.path.join(EVAL_DIR, 'training_report_v2.json')
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"  âœ“ Report saved â†’ {report_path}")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  FINAL SUMMARY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
print(f"\n{DIVIDER}")
print("  âœ…  ALL MODELS TRAINED SUCCESSFULLY")
print(DIVIDER)
print(f"  {'Model':<45}  {'Accuracy':>9}  {'CV Acc':>8}  {'Status':>8}")
print(f"  {'-'*45}  {'-'*9}  {'-'*8}  {'-'*8}")
print(f"  {'Model 1 â€” Random Forest Malpractice':<45}  {acc1*100:>8.2f}%  {cv_mean1*100:>7.2f}%  {'âœ… PASS' if acc1>=0.90 else 'âŒ FAIL':>8}")
print(f"  {'Model 2 â€” GradBoost Head Pose & Gaze':<45}  {acc2*100:>8.2f}%  {cv_mean2*100:>7.2f}%  {'âœ… PASS' if acc2>=0.90 else 'âŒ FAIL':>8}")
print(f"  {'Model 3 â€” IsolationForest Anomaly':<45}  {acc3*100:>8.2f}%  {'ROC':>4} {roc_auc3:.4f}  {'âœ… PASS' if roc_auc3>=0.90 else 'âŒ FAIL':>8}")
print(DIVIDER)
print(f"  Plots   â†’ {PLOTS_DIR}")
print(f"  Report  â†’ {report_path}")
print(f"  Models  â†’ {MODELS_DIR}")
print(DIVIDER)

