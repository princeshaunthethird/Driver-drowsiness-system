import cv2
from drowsiness_detector_yolo import YOLODrowsinessDetector
from ml_model_trainer import DrowsinessMLTrainer

def test_detection_system():
    '''Test the complete drowsiness detection system'''
    
    print("="*60)
    print("TESTING DROWSINESS DETECTION SYSTEM")
    print("="*60)
    
    print("\n1. Initializing YOLO detector...")
    detector = YOLODrowsinessDetector()
    
    print("\n2. Loading ML model...")
    ml_trainer = DrowsinessMLTrainer()
    try:
        ml_trainer.load_model()
        ml_available = True
        print("   ✓ ML model loaded")
    except:
        ml_available = False
        print("   ✗ ML model not found (train first)")
    
    print("\n3. Starting camera...")
    cap = cv2.VideoCapture(0)
    
    print("\n" + "="*60)
    print("System running! Press 'q' to quit")
    print("="*60)
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result, annotated_frame = detector.process_frame(frame)
        
        if ml_available and frame_count % 10 == 0:
            try:
                ml_pred = ml_trainer.predict(result['features'])
                
                ml_text = f"ML: {'DROWSY' if ml_pred['drowsy'] else 'ALERT'}"
                ml_conf = f"Conf: {ml_pred['confidence']*100:.1f}%"
                
                cv2.putText(annotated_frame, ml_text, 
                           (annotated_frame.shape[1] - 250, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                           (0, 0, 255) if ml_pred['drowsy'] else (0, 255, 0), 2)
                cv2.putText(annotated_frame, ml_conf,
                           (annotated_frame.shape[1] - 250, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            except:
                pass
        
        cv2.imshow('Drowsiness Detection Test', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("SESSION STATISTICS")
    print("="*60)
    print(f"Total frames processed: {frame_count}")
    print(f"Total blinks detected: {detector.total_blinks}")
    print(f"Total yawns detected: {detector.total_yawns}")
    print(f"Drowsiness alerts: {detector.drowsy_count}")
    print(f"Data samples collected: {len(detector.features_history)}")
    print("="*60)

if __name__ == '__main__':
    test_detection_system()
