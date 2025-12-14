import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pickle

class GestureClassifier:
    def __init__(self):
        self.model = KNeighborsClassifier(n_neighbors=1)
        self.labels = []
        self.data = []
        self._train_initial_model()

    def _get_finger_states(self, landmarks):
        """
        Converts 21 landmarks into a simple 5-bit feature vector (1=Open, 0=Closed).
        This is a feature extraction step for our ML model.
        """
        # landmarks is a list of dicts: [{'x':..., 'y':...}, ...]
        # Thumb, Index, Middle, Ring, Pinky Tips vs Knuckles
        fingers = []
        
        # Thumb (Check X distance for openness)
        if abs(landmarks[4]['x'] - landmarks[5]['x']) > 0.05:
             fingers.append(1)
        else:
             fingers.append(0)

        # Other 4 fingers (Check Y distance: Tip higher than Pip)
        # Note: Y increases downwards in screen coordinates
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            if landmarks[tip]['y'] < landmarks[pip]['y']:
                fingers.append(1)
            else:
                fingers.append(0)
        
        return fingers

    def _train_initial_model(self):
        """
        Trains the KNN model on synthetic 'ideal' data for each gesture.
        Feature Vector: [Thumb, Index, Middle, Ring, Pinky]
        """
        # Define ideal finger states for each sign
        training_data = {
            "Hello": [1, 1, 1, 1, 1],
            "Yes":   [1, 0, 0, 0, 0],
            "No":    [0, 0, 0, 0, 0],
            "Peace": [0, 1, 1, 0, 0],
            "Okay":  [0, 0, 1, 1, 1], # Thumb+Index touch, others open
            "Rock On":[0, 1, 0, 0, 1],
            "Point": [0, 1, 0, 0, 0],
            "I Love You": [1, 1, 0, 0, 1],
            "Three": [1, 1, 1, 0, 0],    # Added: Thumb, Index, Middle open
            "Call Me": [1, 0, 0, 0, 1]   # Added: Thumb and Pinky open
        }

        X = []
        y = []

        for label, features in training_data.items():
            X.append(features)
            y.append(label)
        
        self.model.fit(X, y)
        print("✅ ML Model Trained on", len(y), "gestures.")

    def predict(self, landmarks):
        """
        Takes raw landmarks, extracts features, and predicts the sign.
        """
        try:
            features = self._get_finger_states(landmarks)
            # Special check for "Okay" (Pinch) because it's hard to capture with just open/close
            # Thumb tip (4) close to Index tip (8)
            thumb_index_dist = np.hypot(landmarks[4]['x'] - landmarks[8]['x'], 
                                      landmarks[4]['y'] - landmarks[8]['y'])
            
            if thumb_index_dist < 0.05 and features[2] == 1:
                return "Okay"
            
            prediction = self.model.predict([features])
            return prediction[0]
        except Exception as e:
            print("Prediction Error:", e)
            return "Waiting..."

# Create global instance
classifier = GestureClassifier()