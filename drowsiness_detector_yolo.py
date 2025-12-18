import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
from ultralytics import YOLO

# YOLOv8 face model details
FACE_MODEL_URL = "https://github.com/akanametov/yolov8-face/releases/download/v1.0/yolov8n-face.pt"
FACE_MODEL_FILE = "yolov8n-face.pt"


class YOLODrowsinessDetector:
    def __init__(self, yolo_model_path: str = FACE_MODEL_FILE):
        """Initialize YOLO-based drowsiness detector (face-specific)."""

        # Auto-download YOLOv8 face model if missing
        if not os.path.exists(yolo_model_path):
            print(f"[INFO] Face model '{yolo_model_path}' not found. Downloading...")
            try:
                urllib.request.urlretrieve(FACE_MODEL_URL, yolo_model_path)
                print(f"[INFO] Downloaded '{yolo_model_path}'.")
            except Exception as e:
                raise RuntimeError(f"Failed to download YOLOv8 face model: {e}")

        # Load YOLOv8 face model
        self.yolo_model = YOLO(yolo_model_path)
        print(f"✓ Loaded YOLO face model: {yolo_model_path}")

        # Initialize MediaPipe FaceMesh for landmark detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Eye & mouth landmark indices (468-point mesh)
        self.LEFT_EYE_IDXS = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]
        self.MOUTH_IDXS = [61, 291, 0, 17, 84, 181, 78, 82]

        # Thresholds (adjustable)
        self.EYE_AR_THRESH = 0.21
        self.MOUTH_AR_THRESH = 0.60
        self.EYE_AR_CONSEC_FRAMES = 15
        self.YAWN_CONSEC_FRAMES = 10

        # Counters
        self.eye_counter = 0
        self.yawn_counter = 0
        self.total_blinks = 0
        self.total_yawns = 0
        self.drowsy_count = 0
        self.frame_count = 0

        # Store extracted features
        self.features_history = []

        print("✓ YOLO + MediaPipe Drowsiness Detector initialized successfully")

    # ------------------------------------------------------
    # Landmark math
    # ------------------------------------------------------
    def eye_aspect_ratio(self, landmarks, eye_indices):
        """Compute Eye Aspect Ratio (EAR)."""
        v1 = dist.euclidean(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
        v2 = dist.euclidean(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
        h = dist.euclidean(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
        ear = (v1 + v2) / (2.0 * h)
        return ear

    def mouth_aspect_ratio(self, landmarks, mouth_indices):
        """Compute Mouth Aspect Ratio (MAR)."""
        v1 = dist.euclidean(landmarks[mouth_indices[2]], landmarks[mouth_indices[6]])
        v2 = dist.euclidean(landmarks[mouth_indices[3]], landmarks[mouth_indices[7]])
        h = dist.euclidean(landmarks[mouth_indices[0]], landmarks[mouth_indices[1]])
        mar = (v1 + v2) / (2.0 * h)
        return mar

    # ------------------------------------------------------
    # Face + landmarks detection
    # ------------------------------------------------------
    def detect_face_yolo(self, frame):
        """Detect face with YOLOv8-face model."""
        results = self.yolo_model(frame, verbose=False)

        if len(results) == 0 or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        best_box, best_conf = None, 0.0

        for box in boxes:
            conf = float(box.conf[0].cpu().numpy())
            if conf > best_conf:
                best_conf = conf
                best_box = box.xyxy[0].cpu().numpy()

        if best_conf > 0.5:
            return {"bbox": best_box, "confidence": best_conf}
        return None

    def extract_landmarks(self, frame):
        """Extract facial landmarks via MediaPipe FaceMesh."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return None

        h, w = frame.shape[:2]
        landmarks = []
        for landmark in results.multi_face_landmarks[0].landmark:
            x, y = int(landmark.x * w), int(landmark.y * h)
            landmarks.append((x, y))
        return landmarks

    # ------------------------------------------------------
    # Main processing function
    # ------------------------------------------------------
    def process_frame(self, frame):
        """Process a single frame, return result + annotated frame."""
        self.frame_count += 1
        drowsy = False
        message = "Alert"

        # Run YOLO face detection first
        face_detection = self.detect_face_yolo(frame)

        # Run MediaPipe for landmarks (even if YOLO fails)
        landmarks = self.extract_landmarks(frame)

        # Draw YOLO bounding box if available
        face_conf = 0.0
        if face_detection is not None:
            bbox = face_detection["bbox"]
            face_conf = face_detection["confidence"]
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])),
                          (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)

        if landmarks is None:
            return {
                "drowsy": False,
                "ear": 0,
                "mar": 0,
                "blinks": self.total_blinks,
                "yawns": self.total_yawns,
                "alerts": self.drowsy_count,
                "message": "No face landmarks detected",
                "face_detected": face_detection is not None,
                "confidence": face_conf,
            }, frame

        # Compute EAR + MAR
        left_ear = self.eye_aspect_ratio(landmarks, self.LEFT_EYE_IDXS)
        right_ear = self.eye_aspect_ratio(landmarks, self.RIGHT_EYE_IDXS)
        ear = (left_ear + right_ear) / 2.0
        mar = self.mouth_aspect_ratio(landmarks, self.MOUTH_IDXS)

        # Draw landmarks
        for idx in self.LEFT_EYE_IDXS + self.RIGHT_EYE_IDXS:
            cv2.circle(frame, landmarks[idx], 2, (0, 255, 0), -1)
        for idx in self.MOUTH_IDXS:
            cv2.circle(frame, landmarks[idx], 2, (0, 0, 255), -1)

        # Drowsiness logic
        if ear < self.EYE_AR_THRESH:
            self.eye_counter += 1
            if self.eye_counter >= self.EYE_AR_CONSEC_FRAMES:
                drowsy = True
                message = "⚠️ DROWSINESS ALERT!"
                self.drowsy_count += 1
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
                frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        else:
            if self.eye_counter >= 3:
                self.total_blinks += 1
            self.eye_counter = 0

        # Yawn detection
        if mar > self.MOUTH_AR_THRESH:
            self.yawn_counter += 1
            if self.yawn_counter >= self.YAWN_CONSEC_FRAMES:
                self.total_yawns += 1
                self.yawn_counter = 0
                message = "😮 YAWN DETECTED!"
        else:
            self.yawn_counter = 0

        # Visual overlays
        color = (0, 0, 255) if drowsy else (0, 255, 0)
        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"EAR: {ear:.3f} | MAR: {mar:.3f}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Blinks: {self.total_blinks} | Yawns: {self.total_yawns}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Collect features
        features = {
            "ear": ear,
            "mar": mar,
            "left_ear": left_ear,
            "right_ear": right_ear,
            "ear_diff": abs(left_ear - right_ear),
            "eye_counter": self.eye_counter,
            "yawn_counter": self.yawn_counter,
            "face_confidence": face_conf,
            "drowsy": 1 if drowsy else 0,
            "timestamp": time.time(),
        }
        self.features_history.append(features)

        result = {
            "drowsy": drowsy,
            "ear": float(ear),
            "mar": float(mar),
            "blinks": self.total_blinks,
            "yawns": self.total_yawns,
            "alerts": self.drowsy_count,
            "message": message,
            "face_detected": True,
            "confidence": face_conf,
            "features": features,
        }

        return result, frame
