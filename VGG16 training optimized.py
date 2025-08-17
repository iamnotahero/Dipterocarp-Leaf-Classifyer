import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, f1_score, accuracy_score
import numpy as np
import matplotlib.pyplot as plt


# Load pre-trained VGG16 without the top (fully connected layers)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze initial layers for transfer learning
for layer in base_model.layers[:15]:  # Freeze first 15 layers, fine-tune rest
    layer.trainable = False

# Add custom layers
x = GlobalAveragePooling2D()(base_model.output)  # Better than Flatten for CNNs
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)  # Helps stabilize training
x = Dropout(0.4)(x)  # Slightly less aggressive dropout
x = Dense(6, activation='softmax')(x)  # Change to match number of classes

# Define final model
model = Model(inputs=base_model.input, outputs=x)
print(model.summary())

# Compile model
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    'train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    'val',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False  # Important for correct predictions
)

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1),
    ModelCheckpoint('best_vgg16_model.h5', save_best_only=True, monitor='val_accuracy', mode='max')
]

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=50,
    steps_per_epoch=len(train_data),
    validation_steps=len(val_data),
    callbacks=callbacks
)

# Evaluate model
loss, accuracy = model.evaluate(val_data)
print(f'Validation Accuracy (Keras): {accuracy * 100:.2f}%')

# Get predictions
y_pred = model.predict(val_data)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val_data.classes

# Calculate metrics
avg_accuracy = accuracy_score(y_true, y_pred_classes)
macro_f1 = f1_score(y_true, y_pred_classes, average='macro')

print(f"Average Accuracy (sklearn): {avg_accuracy * 100:.2f}%")
print(f"Macro F1-score: {macro_f1:.4f}")

# Optional detailed report
print("\nClassification Report:")
print(classification_report(y_true, y_pred_classes, target_names=list(val_data.class_indices.keys())))

# Plot Accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Plot Loss
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Save model

model.save('Dipterocarp Classifiyer Epoch 50 new dataset IMPROVED CODE val.h5')