import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import av

# 1. Load Model & Config
model = load_model('action.h5')
actions = np.array(['hello_right', 'hello_left', 'thanks_right', 'thanks_left', 'iloveyou_right', 'iloveyou_left', 'neutral'])

# 2. Setup MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# 3. Helper Functions (Same as before)
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))

def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

# 4. The Magic Video Processor Class
class SignLanguageTransformer(VideoTransformerBase):
    def __init__(self):
        self.sequence = []
        self.sentence = []
        self.predictions = []
        self.threshold = 0.8
        self.holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Make detections
        image, results = mediapipe_detection(img, self.holistic)
        draw_styled_landmarks(image, results)
        
        # Prediction Logic
        keypoints = extract_keypoints(results)
        self.sequence.append(keypoints)
        self.sequence = self.sequence[-30:]

        if len(self.sequence) == 30:
            res = model.predict(np.expand_dims(self.sequence, axis=0), verbose=0)[0]
            self.predictions.append(np.argmax(res))
            
            best_guess = np.argmax(res)
            confidence = res[best_guess]
            
            if np.unique(self.predictions[-5:])[0] == best_guess:
                if confidence > self.threshold:
                    word = actions[best_guess].split('_')[0].capitalize()
                    
                    if word != "Neutral":
                        if len(self.sentence) > 0:
                            if word != self.sentence[-1]:
                                self.sentence.append(word)
                        else:
                            self.sentence.append(word)

            if len(self.sentence) > 5:
                self.sentence = self.sentence[-5:]

        # Visualize
        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(self.sentence), (3,30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        return av.VideoFrame.from_ndarray(image, format="bgr24")

# 5. Streamlit Page Layout
st.title("🤟 Real-Time Sign Language Translator")
st.text("Turn on your webcam and start signing!")

webrtc_streamer(key="sign-language", video_transformer_factory=SignLanguageTransformer)