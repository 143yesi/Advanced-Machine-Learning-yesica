# Fashion MNIST CNN - Real-time Detection

Proyecto de clasificación de prendas de ropa usando Redes Neuronales Convolucionales (CNN) con Fashion MNIST.

## Autor
Yésica Ramírez

## Estructura del Proyecto

```
fashion-mnist-project/
│
├── fashion_mnist_train.py      # Script de entrenamiento del modelo
├── export_to_onnx.py           # Exportación del modelo a ONNX
├── realtime_detection.py       # Aplicación en tiempo real con cámara
├── test_with_images.py         # Prueba con imágenes estáticas
├── requirements.txt            # Dependencias del proyecto
└── README.md                   # Este archivo
```


### Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Pasos para ejecutar el proyecto

### 1. Entrenar el modelo

```bash
python fashion_mnist_train.py
```

Este script:
- Carga el dataset Fashion MNIST
- Construye y entrena un modelo CNN
- Evalúa el rendimiento en datos de prueba
- Guarda el modelo en formato Keras
- Genera visualizaciones del entrenamiento

**Archivos generados:**
- `fashion_mnist_model.keras` - Modelo entrenado
- `sample_images.png` - Ejemplos del dataset
- `training_history.png` - Gráficas de accuracy y loss

### 2. Exportar a ONNX

```bash
python export_to_onnx.py
```

Este script:
- Convierte el modelo Keras a formato ONNX
- Optimiza para inferencia en CPU
- Valida el modelo exportado
- Verifica la validez del modelo

**Archivo generado:**
- `fashion_mnist_model.onnx` - Modelo en formato ONNX

### 3. Detección en tiempo real

#### Opción A: Con cámara (tiempo real)

```bash
python realtime_detection.py
```

Este script:
- Abre la cámara web
- Procesa cada frame en tiempo real
- Clasifica la prenda de ropa detectada
- Muestra la predicción con confianza


#### Opción B: Sin cámara (prueba con imágenes)

```bash
python test_with_images.py
```

Este script:
- Usa imágenes del dataset de prueba
- Realiza predicciones con el modelo ONNX
- Genera una visualización con 20 predicciones aleatorias
- Calcula la precisión

**Archivo generado:**
- `test_predictions.png` - Visualización de predicciones

## Arquitectura del Modelo CNN

El modelo consiste en:

1. **Capa de entrada**: 28x28x1 (imagen en escala de grises)
2. **Bloque Convolucional 1**:
   - Conv2D: 32 filtros, kernel 3x3, ReLU
   - MaxPooling: 2x2
   - BatchNormalization
3. **Bloque Convolucional 2**:
   - Conv2D: 64 filtros, kernel 3x3, ReLU
   - MaxPooling: 2x2
   - BatchNormalization
4. **Bloque Convolucional 3**:
   - Conv2D: 128 filtros, kernel 3x3, ReLU
   - BatchNormalization
5. **Capas Densas**:
   - Flatten
   - Dropout: 0.5
   - Dense: 128 neuronas, ReLU
   - Dropout: 0.3
   - Dense: 10 neuronas (salida), Softmax

**Total de parámetros**: ~270,000

## Clases de Fashion MNIST

El modelo clasifica 10 tipos de prendas:

0. T-shirt/top (Camiseta)
1. Trouser (Pantalón)
2. Pullover (Jersey)
3. Dress (Vestido)
4. Coat (Abrigo)
5. Sandal (Sandalia)
6. Shirt (Camisa)
7. Sneaker (Zapatilla)
8. Bag (Bolso)
9. Ankle boot (Botín)

## Resultados Esperados

- **Accuracy en entrenamiento**: ~93-95%
- **Accuracy en validación**: ~90-92%
- **Accuracy en prueba**: ~90-91%

