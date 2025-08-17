from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the model
model = load_model('Dipterocarp Classifiyer Epoch 50 new dataset IMPROVED CODE.h5')

# Load and resize the image
img_path = 'test/images/143grandiflorus.jpg'
img = image.load_img(img_path, target_size=(224, 224))  # VGG16 expects 224x224

# Convert to array and normalize
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict class probabilities
predictions = model.predict(img_array)[0]  # shape: (num_classes,)

# Class labels
class_labels = [
    'Anosiptera Thurifera',
    'Dipterocarpus Grandiflorus',
    'Gisok-Gisok',
    'Hopea Philippinensis',
    'Shorea Almon',
    'Shorea Contorta'
]

# Get top prediction
predicted_class_index = np.argmax(predictions)
predicted_class_label = class_labels[predicted_class_index]
confidence = predictions[predicted_class_index] * 100

print(f"Predicted index: {predicted_class_index}")
print(f"Predicted class: {predicted_class_label}")
print(f"Confidence: {confidence:.2f}%")

# Show top N predictions
top_n = 6  # change to show more or fewer classes
top_indices = np.argsort(predictions)[::-1][:top_n]

print("\nTop predictions:")
for i in top_indices:
    print(f"{class_labels[i]}: {predictions[i] * 100:.2f}%")
