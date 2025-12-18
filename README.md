# 🚗 Drowsiness Detection System (YOLOv8 + MediaPipe + ML + Flask Dashboard)

A complete **real-time driver drowsiness detection system** built with **YOLOv8 for face detection**, **MediaPipe for facial landmarks**, and **custom Machine Learning models** for state classification.
Includes a modern **Flask dashboard** for live monitoring and data management.

---

## 📁 Project Structure

```
drowsiness-detection-system/
├── app.py                        # Flask web dashboard server
├── drowsiness_detector_yolo.py   # Main detection module with YOLO
├── ml_model_trainer.py           # ML model training module
├── collect_data.py               # Data collection script
├── test_system.py                # Testing script
├── requirements.txt              # Python dependencies
├── dashboard_enhanced.html       # Web dashboard interface
├── README.md                     # Project documentation
├── yolov8n-face.pt               # YOLOv8 face detection model
└── (generated files)
    ├── drowsiness_features.json  # Collected training data
    ├── drowsiness_model.pkl      # Trained ML model
    ├── drowsiness_scaler.pkl     # Feature scaler
    └── all_drowsiness_models.pkl # All trained models
```

---

## ✨ Features

* ✅ YOLOv8-based face detection
* ✅ MediaPipe 468-point facial landmark detection
* ✅ Real-time Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) calculation
* ✅ Blink and Yawn detection
* ✅ Custom ML models (Random Forest, Gradient Boosting, Neural Network)
* ✅ Flask web dashboard with real-time updates via WebSocket
* ✅ Data collection and model training pipeline
* ✅ Visual alerts and statistics
* ✅ Enhanced dashboard UI (Chart.js + Socket.IO)

---

## 🚀 Installation

### 1. Clone or extract the project

```bash
cd drowsiness-detection-system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** This will install PyTorch, YOLOv8, MediaPipe, OpenCV, and other dependencies (~2–3 GB total size)

---

## 📖 Usage Guide

### Step 1: Collect Training Data

```bash
python collect_data.py
```

**Instructions during collection:**

* **Minutes 0–2:** Stay ALERT (normal eye movement)
* **Minutes 2–4:** Simulate DROWSINESS (close eyes, yawn)
* **Minutes 4–5:** Mix both states

Data will automatically save to `drowsiness_features.json`

---

### Step 2: Train Machine Learning Models

```bash
python ml_model_trainer.py
```

This step performs **feature preprocessing, model training, evaluation, and saving** of trained models for later real-time prediction.

#### 🧩 Breakdown of Training Steps:

1. **Data Loading (`load_data`)**
   Loads the dataset from `drowsiness_features.json` — this file contains frame-wise extracted facial features such as EAR, MAR, blink/yawn counters, and the corresponding `drowsy` labels.

2. **Feature Preparation (`prepare_data`)**
   Extracts only relevant columns like `ear`, `mar`, `left_ear`, `right_ear`, `ear_diff`, `eye_counter`, `yawn_counter`, and `face_confidence`.
   The target column (`drowsy`) is separated for supervised training.

3. **Data Splitting**
   The data is split into **training (80%)** and **testing (20%)** subsets with stratified sampling to maintain balanced class ratios.

4. **Feature Scaling**
   Uses `StandardScaler` to normalize numerical feature ranges. This ensures fair contribution of each feature and improves neural network convergence.

5. **Model Training**
   The script trains **three ML models**:

   * **Random Forest Classifier:** Ensemble of decision trees; handles non-linear relationships and feature interactions.
   * **Gradient Boosting Classifier:** Sequential tree boosting; good for fine-tuned, interpretable performance.
   * **Neural Network (MLPClassifier):** Multi-layer feed-forward neural net; captures complex non-linear correlations.

6. **Performance Evaluation**
   Each model’s test accuracy is printed along with summary metrics like confusion matrix and ROC AUC (if available).
   Cross-validation ensures generalization.

7. **Best Model Selection**
   Compares all three models and selects the one with highest test accuracy as the “best model.”

8. **Model Saving**
   Saves the best-performing model, scaler, and all trained models to:

   * `drowsiness_model.pkl` → Best overall model
   * `drowsiness_scaler.pkl` → Scaler used for normalization
   * `all_drowsiness_models.pkl` → All trained models for future experiments

After completion, the script prints out model accuracy summaries and stores them for use by the live dashboard (`app.py`).

---

### Step 3: Run Web Dashboard

```bash
python app.py
```

Then open your browser at **[http://localhost:5000](http://localhost:5000)**

**Dashboard Features:**

* Real-time YOLO face detection video feed
* Live EAR / MAR metrics & ML predictions
* Blink and yawn counters
* Save collected data
* Retrain models from the browser

---

### Step 4: Test System (Optional)

```bash
python test_system.py
```

Run the system standalone (without Flask UI). Press **q** to quit.

---

## 🔧 How It Works

### 1. Face Detection (YOLOv8)

* YOLO detects face bounding boxes with high accuracy.
* Processes video at ~30 FPS.

### 2. Landmark Detection (MediaPipe)

* Extracts 468 facial landmarks in real-time.
* Focuses on eyes and mouth regions for EAR/MAR.

### 3. Feature Extraction

| Feature         | Description                         |
| --------------- | ----------------------------------- |
| EAR             | Eye Aspect Ratio (eye openness)     |
| MAR             | Mouth Aspect Ratio (mouth openness) |
| Left/Right EAR  | Eye-specific EAR values             |
| ear_diff        | Difference between eyes (asymmetry) |
| eye_counter     | Blink counter                       |
| yawn_counter    | Yawn counter                        |
| face_confidence | YOLO face detection confidence      |

### 4. Detection Logic

* **Rule-based:**

  * EAR < 0.21 for 15+ frames → Drowsy
  * MAR > 0.60 for 10+ frames → Yawn
* **ML-based:**

  * Uses trained models to classify drowsiness using collected features.

---

## 🧠 Model Training Workflow

1. Collect data using `collect_data.py`.
2. Train ML models using `ml_model_trainer.py`.
3. Run `app.py` for real-time prediction and monitoring.

---

## 🧩 Core Modules Explained

### `app.py`

Handles:

* Flask web server
* Video streaming (via `/video_feed`)
* WebSocket events: start/stop detection, save data, train model

### `drowsiness_detector_yolo.py`

* Combines YOLOv8 and MediaPipe FaceMesh
* Calculates EAR, MAR, blinks, yawns
* Provides annotated video frames and features

### `ml_model_trainer.py`

* Trains ML models using collected data
* Evaluates accuracy and selects best model

### `collect_data.py`

* Captures live features and stores in JSON
* Guides user through alert/drowsy phases

### `test_system.py`

* Runs detection and ML prediction without Flask
* Shows session summary

---

## 🧰 Troubleshooting

| Issue              | Possible Fix                                      |
| ------------------ | ------------------------------------------------- |
| YOLO model missing | It will auto-download `yolov8n-face.pt`           |
| Camera not opening | Close other apps using the webcam                 |
| Flask not updating | Refresh page / restart app.py                     |
| No ML prediction   | Train the model first using `ml_model_trainer.py` |
| High CPU usage     | Lower webcam resolution (640x480 default)         |

---

## 🧠 Model Features Summary

| Feature         | Range    | Meaning                   |
| --------------- | -------- | ------------------------- |
| EAR             | 0.1–0.35 | Eye openness              |
| MAR             | 0.3–0.7  | Mouth openness            |
| ear_diff        | 0.0–0.1  | Eye asymmetry             |
| face_confidence | 0.6–1.0  | Face detection confidence |

---

## 📜 License

This project is open-source for educational and research purposes.

---

## 👨‍💻 Authors

Developed by **[Shaun Dias and Team @DopeDev32 ]**
Built using **Python, OpenCV, Flask, YOLOv8, MediaPipe, and scikit-learn.**


