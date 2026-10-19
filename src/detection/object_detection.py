# import cv2
# import torch
# from ultralytics import YOLO
# from datetime import datetime

# class ObjectDetector:
#     def __init__(self, config):
#         self.config = config['detection']['objects']
#         self.model = None
#         self.class_map = {
#             73: 'book',
#             67: 'cell phone'
#         }
#         self.alert_logger = None
#         self.detection_interval = self.config['detection_interval']
#         self.frame_count = 0
#         self._initialize_model()

#     def _initialize_model(self):
#         """Safely initialize the YOLO model"""
#         try:
#             self.model = YOLO('models/yolov8n.pt')
#             # Warm up the model
#             dummy_input = torch.zeros((1, 3, 640, 640))
#             self.model(dummy_input)
#         except Exception as e:
#             raise RuntimeError(f"Failed to initialize object detector: {str(e)}")

#     def set_alert_logger(self, alert_logger):
#         self.alert_logger = alert_logger

#     def detect_objects(self, frame, visualize=False):
#         """Detect forbidden objects in frame"""
#         self.frame_count += 1
#         if self.frame_count % self.detection_interval != 0:
#             return False
            
#         try:
#             results = self.model(frame)
#             detected = False
            
#             for result in results:
#                 for box in result.boxes:
#                     cls = int(box.cls)
#                     conf = float(box.conf)
                    
#                     if cls in self.class_map and conf > self.config['min_confidence']:
#                         detected = True
#                         label = self.class_map[cls]
                        
#                         if self.alert_logger:
#                             self.alert_logger.log_alert(
#                                 "FORBIDDEN_OBJECT",
#                                 f"Detected {label} with confidence {conf:.2f}"
#                             )
                        
#                         if visualize:
#                             x1, y1, x2, y2 = map(int, box.xyxy[0])
#                             cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
#                             cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10),
#                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
#             return detected
            
#         except Exception as e:
#             if self.alert_logger:
#                 self.alert_logger.log_alert(
#                     "OBJECT_DETECTION_ERROR",
#                     f"Object detection failed: {str(e)}"
#                 )
#             return False


import os
import cv2
import torch
from ultralytics import YOLO
from datetime import datetime

class ObjectDetector:
    def __init__(self, config):
        self.config = config['detection']['objects']
        self.model = None
        # COCO class IDs mapped to proctoring forbidden items
        self.class_map = {
            67: 'cell phone',
            63: 'laptop',
            73: 'book',
            0:  'person'
        }
        # Evidence-based tuned thresholds to minimize false negatives while avoiding false positives
        self.class_thresholds = {
            'cell phone': 0.35,  # Slightly lower threshold for angled/flat devices
            'laptop':     0.40,
            'book':       0.38,
            'person':     0.45
        }
        self.alert_logger = None
        self.detection_interval = self.config.get('detection_interval', 5)
        self.frame_count = 0
        self._initialize_model()
        self.last_detection_time = datetime.now()

    def _initialize_model(self):
        """Initialize optimized YOLOv8n proctoring model"""
        try:
            os.makedirs('models', exist_ok=True)
            self.model = YOLO('models/yolov8n.pt')
            
            # Configure optimized YOLO runtime overrides
            self.model.overrides['conf'] = 0.30   # Minimum base threshold (filtered per class later)
            self.model.overrides['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model.overrides['imgsz'] = 320    # 320px input resolution for sub-50ms CPU inference
            self.model.overrides['iou'] = 0.45     # Non-max suppression IOU threshold
            
            # Warm up the model
            dummy_input = torch.zeros((1, 3, 320, 320)).to(self.model.device)
            self.model(dummy_input, verbose=False)
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize object detector: {str(e)}")

    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger

    def _adapt_illumination(self, frame):
        """Applies CLAHE adaptive equalization when webcam is underexposed or overexposed."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_lum = np.mean(gray)
            if mean_lum < 60 or mean_lum > 200:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced_l = clahe.apply(l)
                return cv2.cvtColor(cv2.merge((enhanced_l, a, b)), cv2.COLOR_LAB2BGR)
        except Exception:
            pass
        return frame

    def detect_objects(self, frame, visualize=False):
        """Optimized multi-class object detection with illumination adaptation and frame skipping"""
        current_time = datetime.now()
        time_since_last = (current_time - self.last_detection_time).total_seconds()
        
        max_fps = self.config.get('max_fps', 5)
        if time_since_last < (1.0 / max_fps):
            return False
            
        try:
            orig_h, orig_w = frame.shape[:2]
            new_w = 320
            new_h = int(orig_h * (new_w / orig_w))
            
            # Resize frame for rapid processing
            resized_frame = cv2.resize(frame, (new_w, new_h))
            # Adaptive illumination compensation for dim or glary lighting
            preprocessed_frame = self._adapt_illumination(resized_frame)
            
            # Run inference
            results = self.model(preprocessed_frame, verbose=False)
            
            detected = False
            for result in results:
                for box in result.boxes:
                    cls = int(box.cls)
                    conf = float(box.conf)
                    
                    if cls in self.class_map:
                        label = self.class_map[cls]
                        thresh = self.class_thresholds.get(label, 0.40)
                        
                        # Disallow candidate self-detection as unauthorized object
                        if label == 'person':
                            continue
                            
                        if conf >= thresh:
                            detected = True
                            
                            if self.alert_logger:
                                self.alert_logger.log_alert(
                                    "FORBIDDEN_OBJECT",
                                    f"Detected {label} with confidence {conf:.2f} (threshold: {thresh:.2f})"
                                )
                            
                            if visualize:
                                x1, y1, x2, y2 = box.xyxy[0]
                                x1 = int(x1 * (orig_w / new_w))
                                y1 = int(y1 * (orig_h / new_h))
                                x2 = int(x2 * (orig_w / new_w))
                                y2 = int(y2 * (orig_h / new_h))
                                
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                cv2.putText(frame, f"{label.upper()} {conf:.2f}", (x1, max(y1 - 8, 15)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            
            self.last_detection_time = current_time
            return detected
            
        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert(
                    "OBJECT_DETECTION_ERROR",
                    f"Object detection failed: {str(e)}"
                )
            return False