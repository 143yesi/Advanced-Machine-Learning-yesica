"""
Fashion MNIST Detection - Static Images
Test the ONNX model using static images from the Fashion MNIST dataset.
Optimized for macOS.
"""

import cv2
import numpy as np
import keras
from keras.datasets import fashion_mnist
import matplotlib.pyplot as plt
import os

# Class names
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

class_names_es = ['Camiseta', 'Pantalón', 'Jersey', 'Vestido', 'Abrigo',
                  'Sandalia', 'Camisa', 'Zapatilla', 'Bolso', 'Botín']

# Check ONNX model exists
model_path = 'models/fashion_mnist_model.onnx'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"ONNX model not found at {model_path}. Run 'fashion_mnist_train.py' and 'export_to_onnx.py' first.")

# Load ONNX model using OpenCV DNN
net = cv2.dnn.readNetFromONNX(model_path)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# Load Fashion MNIST test dataset
(_, _), (x_test, y_test) = fashion_mnist.load_data()

# Select random samples for testing
num_samples = 20
np.random.seed(42)
random_indices = np.random.choice(len(x_test), num_samples, replace=False)

results = []
correct = 0

# Inference
import time
start_time = time.time()

for idx in random_indices:
    image = x_test[idx]
    true_label = y_test[idx]
    
    # Normalize and reshape for model input
    input_blob = image.astype(np.float32).reshape(1, 28, 28, 1) / 255.0
    
    # Forward pass
    net.setInput(input_blob)
    predictions = net.forward()
    
    pred_label = np.argmax(predictions[0])
    confidence = predictions[0][pred_label] * 100
    is_correct = (pred_label == true_label)
    
    if is_correct:
        correct += 1
    
    results.append({
        'image': image,
        'true_label': true_label,
        'pred_label': pred_label,
        'confidence': confidence,
        'correct': is_correct
    })

elapsed_time = time.time() - start_time
accuracy = (correct / num_samples) * 100

# Display results
print(f"Processed {num_samples} images in {elapsed_time:.2f} seconds")
print(f"Accuracy: {accuracy:.1f}% ({correct}/{num_samples})")
print(f"Average time per image: {(elapsed_time / num_samples) * 1000:.2f} ms")

# Create visualization
fig = plt.figure(figsize=(16, 10))
fig.suptitle(f'Model Predictions - Accuracy: {accuracy:.1f}%', fontsize=18, fontweight='bold', y=0.98)

for i, res in enumerate(results):
    ax = plt.subplot(4, 5, i + 1)
    ax.imshow(res['image'], cmap='gray')
    
    true_name = class_names_es[res['true_label']]
    pred_name = class_names_es[res['pred_label']]
    
    if res['correct']:
        color = 'green'
        title = f"{pred_name}\n{res['confidence']:.1f}%"
        for spine in ax.spines.values():
            spine.set_color('green')
            spine.set_linewidth(3)
    else:
        color = 'red'
        title = f"Pred: {pred_name}\nReal: {true_name}\n{res['confidence']:.1f}%"
        for spine in ax.spines.values():
            spine.set_color('red')
            spine.set_linewidth(3)
    
    ax.set_title(title, color=color, fontsize=9, fontweight='bold', pad=10)
    ax.axis('off')

plt.tight_layout()

# Save visualization
os.makedirs('plots', exist_ok=True)
output_path = 'plots/test_predictions.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# Class-wise statistics
class_stats = {name: {'correct': 0, 'total': 0} for name in class_names}
for res in results:
    class_name = class_names[res['true_label']]
    class_stats[class_name]['total'] += 1
    if res['correct']:
        class_stats[class_name]['correct'] += 1

print("\nClass-wise statistics:")
for class_name in class_names:
    total = class_stats[class_name]['total']
    if total > 0:
        correct = class_stats[class_name]['correct']
        acc = (correct / total) * 100
        print(f"{class_name:15s}: {acc:5.1f}% ({correct}/{total})")

print(f"\nVisualization saved to: {output_path}")