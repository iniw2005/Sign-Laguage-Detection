import cv2
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

img_size = 64
labels = [chr(i) for i in range(65, 91)]  # A-Z

# Load images from dataset
X_train = []
y_train = []

dataset_path = 'dataset'

for label_idx, letter in enumerate(labels):
    folder_path = r"C:\Users\Manjunath.V\Downloads"
    if os.path.exists(folder_path):
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (img_size, img_size))
                img = img.astype('float32') / 255.0
                # Flatten the image for Random Forest
                img_flat = img.flatten()
                X_train.append(img_flat)
                y_train.append(label_idx)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"Loaded {len(X_train)} images")
print(f"Training Random Forest model...")

# Train Random Forest classifier
model = RandomForestClassifier(n_estimators=100, n_jobs=-1, verbose=1)
model.fit(X_train, y_train)

# Create model directory and save
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sign_model.pkl")
joblib.dump(labels, "model/labels.pkl")

print("Model trained and saved to model/sign_model.pkl")

import os
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sign_model.h5")

print("✅ Model trained and saved!")