import cv2
import json
import time
from drowsiness_detector_yolo import YOLODrowsinessDetector

def collect_training_data(duration_minutes=5):
    '''
    Collect training data for drowsiness detection
    
    Instructions:
    - First 2 minutes: Stay alert, look at camera normally
    - Next 2 minutes: Simulate drowsiness (close eyes, yawn)
    - Last 1 minute: Mix of both states
    '''
    
    print("="*60)
    print("DROWSINESS DATA COLLECTION")
    print("="*60)
    print(f"\nCollecting data for {duration_minutes} minutes")
    print("\nInstructions:")
    print("- Minutes 0-2: Stay ALERT (look at camera normally)")
    print("- Minutes 2-4: Simulate DROWSINESS (close eyes, yawn)")
    print("- Minutes 4-5: Mix of both states")
    print("\nPress 'q' to stop early")
    print("="*60)
    
    detector = YOLODrowsinessDetector()
    cap = cv2.VideoCapture(0)
    
    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    
    while time.time() < end_time:
        ret, frame = cap.read()
        if not ret:
            break
        
        result, annotated_frame = detector.process_frame(frame)
        
        elapsed = time.time() - start_time
        remaining = end_time - time.time()
        
        minutes_elapsed = int(elapsed / 60)
        if minutes_elapsed < 2:
            instruction = "STAY ALERT"
            color = (0, 255, 0)
        elif minutes_elapsed < 4:
            instruction = "SIMULATE DROWSINESS"
            color = (0, 0, 255)
        else:
            instruction = "MIX OF STATES"
            color = (255, 165, 0)
        
        cv2.putText(annotated_frame, instruction, (10, annotated_frame.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(annotated_frame, f"Time: {int(elapsed)}s / {int(remaining)}s remaining",
                   (10, annotated_frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Data Collection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n✓ Collected {len(detector.features_history)} samples")
    
    with open('drowsiness_features.json', 'w') as f:
        json.dump(detector.features_history, f)
    
    print("✓ Data saved to drowsiness_features.json")
    print("\nNext step: Run 'python ml_model_trainer.py' to train the model")

if __name__ == '__main__':
    collect_training_data(duration_minutes=5)
