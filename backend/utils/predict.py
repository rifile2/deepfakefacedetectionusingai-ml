from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
from sklearn.metrics import classification_report, confusion_matrix

print("Loading model...")

# मॉडल लोड करें
model = load_model('D:/deepfake-detection/backend/preprocessing/best_model_finetuned.keras')

def preprocess_image(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

test_folder = "D:/deepfake-detection/1000-videos-split/1000_videos/test"
classes = ['fake', 'real']

threshold = 0.35  # यहां threshold सेट करें

y_true = []
y_pred = []

for cls in classes:
    print(f"Processing class: {cls}")
    cls_folder = os.path.join(test_folder, cls)
    for img_name in os.listdir(cls_folder):
        img_path = os.path.join(cls_folder, img_name)
        img = preprocess_image(img_path)
        pred_prob = model.predict(img)[0][0]
        predicted_class = classes[int(pred_prob > threshold)]
        y_true.append(cls)
        y_pred.append(predicted_class)

print("Prediction completed.")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=classes))

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
