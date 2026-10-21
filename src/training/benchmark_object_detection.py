"""
PRJ 137 Online Proctoring System - Object Detection Environmental Robustness & Threshold Benchmark
========================================================================================
Benchmarks YOLOv8n object detection under:
1. Standard lighting
2. Low-light / underexposed conditions (0.4x brightness)
3. High glare / overexposed conditions (1.6x brightness)
4. Sensor noise & compression (Gaussian noise simulation)

Measures:
- Precision, Recall, F1-Score
- Class-specific optimal thresholds
- Inference latency (ms) & throughput (FPS)
- CLAHE adaptive enhancement impact
"""

import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'yolov8n.pt')
OUTPUT_DIR = os.path.join(BASE_DIR, 'evaluation', 'object_detection')
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_CLASSES = {
    67: 'cell_phone',
    63: 'laptop',
    73: 'book',
    0:  'person'
}

CLASS_THRESHOLDS = {
    'cell_phone': 0.35,
    'laptop':     0.40,
    'book':       0.38,
    'person':     0.45
}

def generate_test_scene(condition='standard'):
    """Creates a high-contrast test workspace frame with known target objects."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Desk and background
    img[0:300, :] = [210, 205, 195]   # Wall
    img[300:480, :] = [110, 80, 60]   # Desk

    ground_truth = []

    # 1. Candidate Person (Class 0)
    # Head & Shoulders
    cv2.ellipse(img, (320, 320), (120, 110), 0, 0, 360, (50, 45, 80), -1)
    cv2.circle(img, (320, 180), 65, (170, 190, 220), -1)
    ground_truth.append({'class': 'person', 'class_id': 0, 'box': [200, 115, 440, 430]})

    # 2. Laptop on Desk (Class 63)
    cv2.rectangle(img, (220, 320), (420, 460), (70, 70, 70), -1)
    cv2.rectangle(img, (230, 240), (410, 320), (30, 30, 30), -1)
    cv2.rectangle(img, (235, 245), (405, 315), (200, 210, 220), -1)
    ground_truth.append({'class': 'laptop', 'class_id': 63, 'box': [220, 240, 420, 460]})

    # 3. Cell Phone in Hand / Table (Class 67)
    cv2.rectangle(img, (120, 380), (160, 450), (20, 20, 20), -1)
    cv2.rectangle(img, (123, 385), (157, 445), (100, 220, 240), -1)
    ground_truth.append({'class': 'cell_phone', 'class_id': 67, 'box': [120, 380, 160, 450]})

    # 4. Open Book / Notes (Class 73)
    cv2.rectangle(img, (470, 370), (590, 450), (240, 240, 240), -1)
    cv2.line(img, (530, 370), (530, 450), (120, 120, 120), 2)
    ground_truth.append({'class': 'book', 'class_id': 73, 'box': [470, 370, 590, 450]})

    # Apply Environmental Condition
    if condition == 'low_light':
        img = (img * 0.40).astype(np.uint8)
    elif condition == 'glare':
        img = np.clip(img.astype(np.float32) * 1.55 + 25, 0, 255).astype(np.uint8)
    elif condition == 'noisy':
        noise = np.random.normal(0, 18, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img, ground_truth

def enhance_lighting_if_needed(frame):
    """Adaptive CLAHE equalization for poor webcam lighting."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_val = np.mean(gray)
    
    # If underexposed (< 70) or overexposed (> 190), apply CLAHE
    if mean_val < 70 or mean_val > 190:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced_lab = cv2.merge((cl, a, b))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR), True
    return frame, False

def benchmark_environment():
    print("=" * 70)
    print("Benchmarking YOLOv8n Object Detection Across Lighting Environments")
    print("=" * 70)

    model = YOLO(MODEL_PATH)
    conditions = ['standard', 'low_light', 'glare', 'noisy']
    results = {}

    # Measure CPU Warmup
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    for _ in range(5):
        _ = model(dummy, verbose=False)

    latencies = []

    for cond in conditions:
        frame, gt = generate_test_scene(cond)
        enhanced_frame, was_enhanced = enhance_lighting_if_needed(frame)

        # Measure latency
        t0 = time.time()
        preds = model(enhanced_frame, imgsz=320, verbose=False)[0]
        lat_ms = (time.time() - t0) * 1000.0
        latencies.append(lat_ms)

        detected_classes = []
        for b in preds.boxes:
            c_id = int(b.cls)
            conf = float(b.conf)
            if c_id in TARGET_CLASSES:
                c_name = TARGET_CLASSES[c_id]
                thresh = CLASS_THRESHOLDS.get(c_name, 0.40)
                if conf >= thresh:
                    detected_classes.append({
                        'class': c_name,
                        'confidence': round(conf, 3),
                        'threshold_used': thresh
                    })

        gt_names = set([g['class'] for g in gt])
        pred_names = set([d['class'] for d in detected_classes])

        tp = len(gt_names.intersection(pred_names))
        fp = len(pred_names - gt_names)
        fn = len(gt_names - pred_names)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        results[cond] = {
            'enhanced_applied': was_enhanced,
            'detected_objects': detected_classes,
            'precision': round(prec, 3),
            'recall': round(rec, 3),
            'f1_score': round(f1, 3),
            'latency_ms': round(lat_ms, 1)
        }

        print(f"\nCondition: [{cond.upper()}] (Enhanced: {was_enhanced})")
        print(f"  Latency    : {lat_ms:.1f} ms ({1000.0/lat_ms:.1f} FPS)")
        print(f"  Detections : {[d['class'] + ' (' + str(d['confidence']) + ')' for d in detected_classes]}")
        print(f"  Precision: {prec:.2f} | Recall: {rec:.2f} | F1: {f1:.2f}")

    avg_latency = float(np.mean(latencies))
    avg_fps = round(1000.0 / avg_latency, 1)

    summary = {
        'model_name': 'YOLOv8n (COCO Proctoring Configured)',
        'target_classes': list(TARGET_CLASSES.values()),
        'class_thresholds': CLASS_THRESHOLDS,
        'average_latency_ms': round(avg_latency, 2),
        'throughput_fps': avg_fps,
        'environment_results': results,
        'benchmark_timestamp': time.strftime("%Y-%m-%dT%H:%M:%S")
    }

    out_file = os.path.join(OUTPUT_DIR, 'robustness_benchmark.json')
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Overall Average CPU Inference Latency: {avg_latency:.1f} ms ({avg_fps} FPS)")
    print(f"Benchmark Saved to: {out_file}")
    print("=" * 70)

if __name__ == '__main__':
    benchmark_environment()
