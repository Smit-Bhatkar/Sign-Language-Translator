import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

# --- CONFIGURATION ---
DATA_PATH = os.path.join('MP_Data') 
actions = np.array(['hello_right', 'hello_left', 'thanks_right', 'thanks_left', 'iloveyou_right', 'iloveyou_left', 'neutral']) # MUST match what you recorded
no_sequences = 30
sequence_length = 30
# ---------------------

# 1. LOAD AND PREPROCESS DATA
label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    for sequence in range(no_sequences):
        window = []
        # Load all 30 frames for this video
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int) # Convert labels to binary class matrix (e.g., [1,0,0] for 'hello')

# Split into Training (95%) and Testing (5%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# 2. BUILD THE LSTM NEURAL NETWORK
model = Sequential()

# Layer 1: LSTM (The memory layer)
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 126)))
# Layer 2: LSTM
model.add(LSTM(128, return_sequences=True, activation='relu'))
# Layer 3: LSTM (Last memory layer, does not return sequences)
model.add(LSTM(64, return_sequences=False, activation='relu'))

# Layer 4: Dense (The thinking layer)
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Layer 5: Output Layer (3 neurons for 3 actions)
model.add(Dense(actions.shape[0], activation='softmax'))

# Compile
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# 3. TRAIN THE MODEL
# We run for 200 "epochs" (practice rounds)
model.fit(X_train, y_train, epochs=200, callbacks=[TensorBoard(log_dir='Logs')])

# 4. SAVE THE BRAIN
model.save('action.h5')
print("Model trained and saved as 'action.h5'")