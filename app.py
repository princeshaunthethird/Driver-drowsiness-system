import json
import time
from threading import Lock, Thread

import cv2
from drowsiness_detector_yolo import YOLODrowsinessDetector
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from ml_model_trainer import DrowsinessMLTrainer

app = Flask(__name__)
app.config['SECRET_KEY'] = 'drowsiness_detection_secret'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")
socketio.init_app(app, async_mode="threading")

detector = None
ml_trainer = DrowsinessMLTrainer()
camera = None
detection_active = False
lock = Lock()
current_stats = {
    'drowsy': False,
    'ear': 0,
    'mar': 0,
    'blinks': 0,
    'yawns': 0,
    'alerts': 0,
    'message': 'System Ready',
    'ml_prediction': None,
    'confidence': 0
}

def initialize_detector():
    global detector
    try:
        detector = YOLODrowsinessDetector()
        print("✓ Detector initialized successfully.")
    except Exception as e:
        print(f"✗ Error initializing detector: {e}")

def generate_frames(gray=False):
    global detector, camera, detection_active, current_stats
    while detection_active:
        success, frame = camera.read()
        if not success:
            break

        # Run detection
        result, annotated_frame = detector.process_frame(frame)

        with lock:
            current_stats = result.copy()
            if len(detector.features_history) > 0:
                try:
                    ml_pred = ml_trainer.predict(result['features'])
                    current_stats['ml_prediction'] = ml_pred
                except:
                    current_stats['ml_prediction'] = None

        # Convert to grayscale feed if requested
        if gray:
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2GRAY)

        # Encode the frame for streaming
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        # Send to browser
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # Emit metrics
        socketio.emit('update_metrics', current_stats)
        time.sleep(0.03)

@app.route('/')
def index():
    return render_template('dashboard_enhanced.html')

@app.route('/video_feed')
def video_feed():
    mode = request.args.get('mode', 'color')
    gray = (mode.lower() == 'gray')
    return Response(generate_frames(gray=gray),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@socketio.on('start_detection')
def start_detection():
    global camera, detection_active, detector
    if not detection_active:
        try:
            if detector is None:
                initialize_detector()

            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            detection_active = True

            thread = Thread(target=lambda: list(generate_frames()))
            thread.daemon = True
            thread.start()

            emit('status', {'message': 'Detection started', 'active': True})
        except Exception as e:
            emit('status', {'message': f'Error: {str(e)}', 'active': False})

@socketio.on('stop_detection')
def stop_detection():
    global camera, detection_active
    detection_active = False
    if camera is not None:
        camera.release()
        camera = None
    emit('status', {'message': 'Detection stopped', 'active': False})

@socketio.on('save_training_data')
def save_training_data():
    global detector
    if detector and len(detector.features_history) > 0:
        with open('drowsiness_features.json', 'w') as f:
            json.dump(detector.features_history, f)
        emit('status', {
            'message': f'Saved {len(detector.features_history)} samples for training',
            'samples': len(detector.features_history)
        })
    else:
        emit('status', {'message': 'No data to save', 'samples': 0})

@socketio.on('train_model')
def train_model():
    try:
        emit('status', {'message': 'Training started...', 'training': True})
        results = ml_trainer.train_all_models()
        emit('training_complete', {
            'message': 'Training complete!',
            'results': results,
            'training': False
        })
    except Exception as e:
        emit('status', {'message': f'Training error: {str(e)}', 'training': False})

@app.route('/stats')
def get_stats():
    with lock:
        return jsonify(current_stats)

if __name__ == '__main__':
    print("=" * 60)
    print(" DRIVER DROWSINESS DETECTION SYSTEM ")
    print("=" * 60)
    print("\nInitializing YOLO + MediaPipe detector...")
    initialize_detector()
    print("✓ System ready!")
    print("\nVisit: http://localhost:5000")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
