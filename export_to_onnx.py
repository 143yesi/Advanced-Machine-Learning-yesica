import tensorflow as tf
import tf2onnx
import onnx
import numpy as np
import os
from tensorflow.keras.models import Model

# ===============================
# Export Keras Model to ONNX
# ===============================

# 1. Load Keras model
keras_model_path = "models/fashion_mnist_model.keras"

# Check if the model file exists
if not os.path.exists(keras_model_path):
    print(f"ERROR: Model not found at {keras_model_path}")
    exit(1)

# Load the model
print(f"Loading Keras model from: {keras_model_path}")
try:
    model = tf.keras.models.load_model(keras_model_path)
    print(f"Model loaded successfully")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Convert Sequential to Functional model for ONNX export
func_model = Model(inputs=model.inputs, outputs=model.outputs)

# 2. Set ONNX export path
onnx_model_path = "models/fashion_mnist_model.onnx"
os.makedirs("models", exist_ok=True)

# Define input signature for tf2onnx
spec = (tf.TensorSpec((None, 28, 28, 1), tf.float32, name="input"),)

# Convert Keras model to ONNX
print(f"Converting model to ONNX format...")
try:
    model_proto, _ = tf2onnx.convert.from_keras(
        func_model,
        input_signature=spec,
        opset=13,
        output_path=onnx_model_path
    )
    print("Conversion successful")
except Exception as e:
    print(f"Error during conversion: {e}")
    exit(1)

# 3. Verify ONNX model
print("Verifying ONNX model...")
try:
    onnx_model = onnx.load(onnx_model_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model is valid")
    
    # Print model info
    print(f"Producer: {onnx_model.producer_name}")
    print(f"Opset version: {onnx_model.opset_import[0].version}")
    
    # Print input shapes
    for input_tensor in onnx_model.graph.input:
        shape = [dim.dim_value if dim.dim_value > 0 else 'batch'
                 for dim in input_tensor.type.tensor_type.shape.dim]
        print(f"Input: {input_tensor.name}, shape: {shape}")
    
    # Print output shapes
    for output_tensor in onnx_model.graph.output:
        shape = [dim.dim_value if dim.dim_value > 0 else 'batch'
                 for dim in output_tensor.type.tensor_type.shape.dim]
        print(f"Output: {output_tensor.name}, shape: {shape}")
except Exception as e:
    print(f"ONNX verification failed: {e}")
    exit(1)

# 4. Test inference with ONNX Runtime
print("Testing inference with ONNX Runtime...")
try:
    import onnxruntime as ort
    
    providers = ['CPUExecutionProvider']
    available_providers = ort.get_available_providers()
    if 'CoreMLExecutionProvider' in available_providers:
        providers = ['CoreMLExecutionProvider', 'CPUExecutionProvider']
        print("Apple Silicon detected - using CoreML acceleration")
    else:
        print("Using CPUExecutionProvider")
    
    # Create ONNX Runtime session
    sess = ort.InferenceSession(onnx_model_path, providers=providers)
    input_name = sess.get_inputs()[0].name
    
    # Create dummy input for testing
    dummy_input = np.random.randn(1, 28, 28, 1).astype(np.float32)
    
    # Run inference
    import time
    start = time.time()
    result = sess.run(None, {input_name: dummy_input})
    elapsed = (time.time() - start) * 1000  # in milliseconds
    
    print(f"Inference successful")
    print(f"Output shape: {result[0].shape}")
    print(f"Inference time: {elapsed:.2f} ms")
    print(f"Provider used: {sess.get_providers()[0]}")
except ImportError:
    print("ONNX Runtime not installed")
except Exception as e:
    print(f"Inference failed: {e}")

# 5. Generated ONNX file information
file_size = os.path.getsize(onnx_model_path) / (1024 * 1024)  # MB
print(f"ONNX file: {onnx_model_path}")
print(f"File size: {file_size:.2f} MB")

print("\n" + "="*60)
print("EXPORTACIÓN COMPLETADA CON ÉXITO")
print("="*60)
print("\nPróximo paso:")
print("   python realtime_detection.py  (con cámara)")
print("   python test_with_images.py    (sin cámara)")

