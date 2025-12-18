import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import json

class DrowsinessMLTrainer:
    def __init__(self):
        self.models = {
            'random_forest': None,
            'gradient_boost': None,
            'neural_net': None
        }
        self.scaler = StandardScaler()
        self.feature_names = [
            'ear', 'mar', 'left_ear', 'right_ear', 
            'ear_diff', 'eye_counter', 'yawn_counter', 'face_confidence'
        ]
        self.best_model = None
        
    def load_data(self, features_file='drowsiness_features.json'):
        '''Load collected features'''
        with open(features_file, 'r') as f:
            features_list = json.load(f)
        
        df = pd.DataFrame(features_list)
        return df
    
    def prepare_data(self, df):
        '''Prepare features for training'''
        X = df[self.feature_names].values
        y = df['drowsy'].values
        return X, y
    
    def train_all_models(self, features_file='drowsiness_features.json'):
        '''Train multiple models and select the best'''
        print("=" * 60)
        print("TRAINING DROWSINESS DETECTION ML MODELS")
        print("=" * 60)
        
        df = self.load_data(features_file)
        X, y = self.prepare_data(df)
        
        print(f"\nDataset Info:")
        print(f"  Total samples: {len(X)}")
        print(f"  Drowsy samples: {np.sum(y)} ({np.sum(y)/len(y)*100:.1f}%)")
        print(f"  Alert samples: {len(y) - np.sum(y)} ({(len(y)-np.sum(y))/len(y)*100:.1f}%)")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        print("\n" + "="*60)
        print("1. RANDOM FOREST CLASSIFIER")
        print("="*60)
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        rf_score = rf_model.score(X_test_scaled, y_test)
        print(f"Test Accuracy: {rf_score:.4f}")
        
        # Train Gradient Boosting
        print("\n" + "="*60)
        print("2. GRADIENT BOOSTING CLASSIFIER")
        print("="*60)
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)
        gb_score = gb_model.score(X_test_scaled, y_test)
        print(f"Test Accuracy: {gb_score:.4f}")
        
        # Train Neural Network
        print("\n" + "="*60)
        print("3. NEURAL NETWORK (MLP)")
        print("="*60)
        nn_model = MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
        nn_model.fit(X_train_scaled, y_train)
        nn_score = nn_model.score(X_test_scaled, y_test)
        print(f"Test Accuracy: {nn_score:.4f}")
        
        self.models['random_forest'] = rf_model
        self.models['gradient_boost'] = gb_model
        self.models['neural_net'] = nn_model
        
        scores = {
            'random_forest': rf_score,
            'gradient_boost': gb_score,
            'neural_net': nn_score
        }
        
        best_model_name = max(scores, key=scores.get)
        self.best_model = self.models[best_model_name]
        
        print("\n" + "="*60)
        print(f"BEST MODEL: {best_model_name.upper()}")
        print(f"Best Accuracy: {scores[best_model_name]:.4f}")
        print("="*60)
        
        y_pred = self.best_model.predict(X_test_scaled)
        y_pred_proba = self.best_model.predict_proba(X_test_scaled)[:, 1]
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Alert', 'Drowsy']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"\nROC AUC Score: {roc_auc:.4f}")
        
        if hasattr(self.best_model, 'feature_importances_'):
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nFeature Importance:")
            print(feature_imp.to_string(index=False))
        
        self.save_models()
        
        return {
            'best_model': best_model_name,
            'accuracy': scores[best_model_name],
            'roc_auc': roc_auc
        }
    
    def save_models(self):
        '''Save trained models'''
        joblib.dump(self.best_model, 'drowsiness_model.pkl')
        joblib.dump(self.scaler, 'drowsiness_scaler.pkl')
        joblib.dump(self.models, 'all_drowsiness_models.pkl')
        print("\n✓ Models saved successfully!")
    
    def load_model(self):
        '''Load trained model'''
        self.best_model = joblib.load('drowsiness_model.pkl')
        self.scaler = joblib.load('drowsiness_scaler.pkl')
        print("✓ Model loaded successfully!")
    
    def predict(self, features):
        '''Make prediction on new features'''
        if self.best_model is None:
            self.load_model()
        
        X = np.array([features[name] for name in self.feature_names]).reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        
        prediction = self.best_model.predict(X_scaled)[0]
        probability = self.best_model.predict_proba(X_scaled)[0]
        
        return {
            'drowsy': bool(prediction),
            'probability': float(probability[1]),
            'confidence': float(max(probability))
        }

if __name__ == '__main__':
    trainer = DrowsinessMLTrainer()
    trainer.train_all_models()
