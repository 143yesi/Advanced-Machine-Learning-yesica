import cv2
import numpy as np
import time
import os
import platform

# Fashion MNIST class names (English and Spanish)
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
class_names_es = ['Camiseta', 'Pantalón', 'Jersey', 'Vestido', 'Abrigo',
                  'Sandalia', 'Camisa', 'Zapatilla', 'Bolso', 'Botín']

# Print system info and instructions
print("="*60)
print("REAL-TIME FASHION MNIST DETECTION")
print(f"System: {platform.system()} {platform.machine()}")
print("Starting detection... (press Q or ESC to exit)")

# Check if ONNX model exists
model_path = os.path.join('models', 'fashion_mnist_model.onnx')
if not os.path.exists(model_path):
    print(f"ERROR: ONNX model not found at {model_path}")
    exit(1)

# Load ONNX model using OpenCV DNN module
net = cv2.dnn.readNetFromONNX(model_path)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)  # Use OpenCV backend
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)       # Use CPU

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit(1)

# Initialize variables for FPS calculation and prediction smoothing
prev_time = time.time()
fps = 0
frame_count = 0
prediction_buffer = []
buffer_size = 10

try:
    while True:
        # Capture frame from webcam
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        height, width = frame.shape[:2]
        
        # Define centered ROI (Region of Interest)
        roi_size = min(280, min(height, width) - 40)
        x1 = (width - roi_size) // 2
        y1 = (height - roi_size) // 2
        x2 = x1 + roi_size
        y2 = y1 + roi_size
        roi = frame[y1:y2, x1:x2]
        
        # Preprocess ROI: grayscale, invert, resize, normalize
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)  # Invert colors (MNIST has white background)
        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        input_blob = normalized.reshape(1, 28, 28, 1)
        
        # Run inference
        net.setInput(input_blob)
        predictions = net.forward()
        class_id = np.argmax(predictions[0])
        confidence = predictions[0][class_id] * 100
        
        # Smooth predictions using a buffer
        prediction_buffer.append((class_id, confidence))
        if len(prediction_buffer) > buffer_size:
            prediction_buffer.pop(0)
        if len(prediction_buffer) >= 15:
            classes_in_buffer = [p[0] for p in prediction_buffer]
            most_common = max(set(classes_in_buffer), key=classes_in_buffer.count)
            confidences = [p[1] for p in prediction_buffer if p[0] == most_common]
            class_id = most_common
            confidence = np.mean(confidences)
        
        # Draw ROI rectangle on frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Draw prediction panel
        panel_height = 120
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (width - 10, 10 + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (10, 10), (width - 10, 10 + panel_height), (0, 255, 0), 2)
        
        # Display prediction text
        label_en = class_names[class_id]
        label_es = class_names_es[class_id]
        conf_text = f"Conf: {confidence:.1f}%"
        cv2.putText(frame, f"{label_en} ({label_es})", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(frame, conf_text, (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Calculate and display FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else fps
        prev_time = current_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (width - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Show the frame
        cv2.imshow('Fashion MNIST - Real-time Detection', frame)
        
        # Exit controls: Q or ESC
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

except KeyboardInterrupt:
    pass
finally:
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

    # Print final session statistics
    print("="*60)
    print("SESSION STATISTICS")
    print("="*60)
    print(f"Frames processed: {frame_count}")
    print(f"FPS average: {fps:.1f}")
    print("="*60)
    print("APPLICATION FINISHED")