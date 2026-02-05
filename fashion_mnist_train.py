import numpy as np
import keras
from keras import layers, models, optimizers #datasets, losses
import matplotlib.pyplot as plt
import tensorflow as tf


# ==========================
# Model / Data Parameters
# ==========================
num_classes = 10 # Fashion MNIST has 10 classes
input_shape = (28, 28, 1) # Images are 28x28 pixels, grayscale (1 channel)

print("\n1. Loading the Fashion MNIST dataset...")
# Load Fashion MNIST dataset (built-in in Keras)
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Scale images to the [0, 1] range
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

# Add channel dimension to images: (28,28) -> (28,28,1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)
print("x_train shape:", x_train.shape)
print(x_train.shape[0], "train samples")
print(x_test.shape[0], "test samples")

# Convert class vectors to binary class matrices
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

# Class names for Fashion MNIST
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# ==========================
# Visualize some training images
# ==========================
print("\n2. Visualizing some sample images...")
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_train[i].reshape(28, 28), cmap='gray') # Show grayscale image
    plt.title(class_names[y_train[i]]) # Show class name
    plt.axis('off') # Hide axes
plt.tight_layout()
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight') # Save figure
print("   - Sample images saved as 'sample_images.png'")
plt.close()


# ==========================
# Build the CNN model
# ==========================
print("\n3. Building the CNN model...")
#(similar to MNIST convnet but adapted for Fashion MNIST)
model = keras.Sequential(
    [
        keras.Input(shape=input_shape),  # Input layer
        
        # First convolutional block
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv1"),
        layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),
        layers.BatchNormalization(name="bn1"),
        
        # Second convolutional block
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2"),
        layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),
        layers.BatchNormalization(name="bn2"),
        
        # Third convolutional layer (improves accuracy)
        layers.Conv2D(128, kernel_size=(3, 3), activation="relu", name="conv3"),
        layers.BatchNormalization(name="bn3"),
        
        # Flatten the feature maps to feed the dense layers
        layers.Flatten(name="flatten"),
        layers.Dropout(0.5, name="dropout1"),  # Dropout for regularization
        layers.Dense(128, activation="relu", name="dense1"),
        layers.Dropout(0.3, name="dropout2"),
        layers.Dense(num_classes, activation="softmax", name="output"), # Output layer
    ],
    name="FashionMNIST_CNN"
)

# Show the model architecture
model.summary()

# ==========================
# Compile the model
# ==========================
print("\n4. Compiling the model...")
# Compile the model
model.compile(
    loss="categorical_crossentropy", # Multi-class classification loss
    optimizer=optimizers.Adam(learning_rate=0.001),   # Adam optimizer
    metrics=["accuracy"]  # Track accuracy
)

# ==========================
# Train the model
# ==========================
print("\n5. Training the model...")
print("   (This may take several minutes depending on your hardware)")
# Train the model
batch_size = 128
epochs = 30

history = model.fit(
    x_train, y_train_cat,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.1, # Use 10% of training data for validation
    verbose=1
)

# ==========================
# Evaluate the model
# ==========================
print("\n6. Evaluating the model on test data...")
score = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\n   RESULTS:")
print(f"   - Test loss: {score[0]:.4f}")
print(f"   - Test accuracy: {score[1]*100:.2f}%")

# ==========================
# Per-class accuracy
# ==========================
print("\n7. Calculating per-class accuracy...")
predictions = model.predict(x_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

correct_pred = {classname: 0 for classname in class_names}
total_pred = {classname: 0 for classname in class_names}

for true_label, pred_label in zip(y_test, predicted_labels):
    class_name = class_names[true_label]
    total_pred[class_name] += 1
    if true_label == pred_label:
        correct_pred[class_name] += 1

print("\n   Accuracy per class:")
for classname in class_names:
    accuracy = 100 * correct_pred[classname] / total_pred[classname]
    print(f'   - {classname:15s}: {accuracy:.1f}%')

# ==========================
# Save the model
# ==========================
print("\n8. Saving the model...")
model.save('models/fashion_mnist_model.keras')
print("   - Model saved as 'fashion_mnist_model.keras'")

# ==========================
# Plot training history
# ==========================
print("\n9. Generating training plots...")
plt.figure(figsize=(12, 4))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('plots/training_history.png', dpi=150, bbox_inches='tight')
print("   - Plots saved as 'training_history.png'")
plt.close()

# ==========================
# Summary messages
# ==========================
print("\n" + "="*60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("="*60)
print("\nGenerated files:")
print("  1. fashion_mnist_model.keras - Trained model")
print("  2. sample_images.png - Sample images from dataset")
print("  3. training_history.png - Training plots")
print("\nNext step: run 'export_to_onnx.py' to export the model to ONNX")
print("="*60)
