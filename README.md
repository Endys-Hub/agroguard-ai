# AgroGuard AI

## Early Crop Disease Detection for African Farmers

## Overview

AgroGuard AI is an AI-powered system that detects crop diseases from leaf images in seconds, helping African farmers prevent losses and improve food security.

## Background

Agriculture is the backbone of many African economies employing ~60% of Africa’s population. However, crop diseases cause significant yield losses every year, threatening food security and farmer income.

Farmers in many rural areas lack access to agricultural specialists who can diagnose plant diseases quickly. As a result, infections often spread across farms before farmers realize the problem.

AgroGuard AI explores how artificial intelligence can help farmers identify crop diseases early using only a smartphone camera.

My motivation for this project is to explore how artificial intelligence can help smallholder farmers make faster decisions that protect their crops and improve food security across Africa.

### Key farming problems this project addresses:

1. Crop diseases are difficult for farmers to identify early
2. Agricultural experts are scarce in rural regions
3. Disease outbreaks can destroy large portions of harvests
4. Farmers often apply incorrect treatments due to misdiagnosis

Early detection is critical. AI-powered visual diagnosis can help farmers take action quickly and protect 
their crops.

To make the system strong, I leveraged on some real agricultural datasets.

1. PlantVillage Dataset (50,000+ plant images)
2. FAO Agricultural Data
3. Real-world crop images

### Target crops for the first version:
```
| Crop   | Importance in Africa           |
|--------|--------------------------------|
| Tomato | Important vegetable crop       |
| Potato | Key crop in East Africa        |
| Pepper | Widely farmed vegetable        |
```
Each crop will include healthy + multiple disease classes.

### Example classification labels:

- Tomato_Healthy
- Tomato_Early_Blight
- Tomato_Late_Blight

## Intended Users

- Smallholder farmers
- Agricultural extension officers
- Farming cooperatives
- Agricultural researchers & NGOs working on food security

## How is it used?

AgroGuard AI is designed as a simple mobile or web-based tool that allows farmers to quickly check the health of their crops.

### User workflow

1. A farmer takes a photo of a plant leaf using a smartphone.
2. The image is uploaded to the AgroGuard AI system.
3. The AI model analyzes the image.
4. The system predicts whether the plant is healthy or diseased.
5. The user receives a diagnosis and suggested actions.

## Data sources, AI methods, and Tech Stack

### Data Sources

AgroGuard AI relies on agricultural image datasets used in plant pathology research.

### Primary datasets include:

**PlantVillage Dataset**
- https://www.kaggle.com/datasets/emmarex/plantdisease

**FAO Agricultural Data**
- https://www.fao.org/faostat

**World Bank Agriculture Data**
- https://data.worldbank.org

These datasets include thousands of labeled images of plant leaves with diseases affecting crops such as:

- tomato
- potato
- pepper

### Example dataset structure:

```
dataset/
   tomato/
       healthy/
       early_blight/
       late_blight/
```

### AI Methods

AgroGuard AI uses deep learning for image classification.

Primary techniques include:

1. Transfer Learning
2. Image augmentation
3. Deep neural network classification
4. Convolutional Neural Networks (CNN)

Instead of training from scratch, the model uses transfer learning, which allows high accuracy even with moderate dataset sizes.

### Pretrained architecture:

- MobileNetV2

It is lightweight, has high accuracy, and it works well on mobile devices. 

## Training Pipeline

### Data preprocessing

Images resized to:

224 × 224

Normalize pixel values:

0–1

### Data augmentation

Farm images will vary in lighting, angles, and camera quality. This is simulated this using data augmentation.

Example:

```
ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7,1.3],
    validation_split=0.15
)
```

This makes the model generalize better.


### Model Architecture

I used transfer learning model with MobileNetV2.

```
MobileNetV2 (pretrained)
        ↓
GlobalAveragePooling
        ↓
BatchNormalization
        ↓
Dense Layer (256 neurons)
        ↓
Dropout
        ↓
Softmax Output Layer
```

### Example training implementation:

```
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

IMG_SIZE = 224

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
```

### Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Matplotlib / Seaborn
- Pillow

## Model Performance Summary

- **Number of Classes:** 8 (Tomato, Potato, Pepper diseases)
- **Dataset Size:** ~10,000 images (curated and balanced)
- **Training Accuracy:** ~95%
- **Validation Accuracy:** ~88–92%

The model demonstrates strong generalization across multiple crop types using transfer learning with MobileNetV2.

## Model Evaluation

### Model Training Accuracy/Loss Graph

### Model Training Accuracy:

![Training Accuracy](results/training_accuracy.png)

### Model Training Loss:

![Training Loss](results/training_loss.png)

### Confusion Matrix:

![Confusion matrix](results/confusion_matrix.png)

### Pipeline diagram

```
 ┌────────────────────┐
                │  Leaf Image Input  │
                │ (Farmer Smartphone)│
                └─────────┬──────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │  Image Preprocessing │
               │  • Resize (224x224)  │
               │  • Normalization     │
               └─────────┬────────────┘
                         │
                         ▼
              ┌─────────────────────────┐
              │   Data Augmentation     │
              │ • Rotation              │
              │ • Zoom                  │
              │ • Flip                  │
              │ • Brightness Variation │
              └─────────┬──────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │  Feature Extraction     │
              │  MobileNetV2 Backbone   │
              │  (Transfer Learning)    │
              └─────────┬──────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │  Classification Layer   │
              │  Dense + Softmax        │
              │  Multi-Crop Disease     │
              └─────────┬──────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │   Prediction Output     │
              │ Disease + Confidence    │
              └─────────────────────────┘

```

### Sample predictions:

**Potato (early blight)**

![Potato early blight](results/sample_predictions/potato_early_blight.png)

**Potato (healthy)**

![Potato healthy](results/sample_predictions/potato_healthy.png)

**Potato (late blight)**

![Potato late blight](results/sample_predictions/potato_late_blight.png)

## Demo Application

### Workflow:

```
Upload Leaf Image
      ↓
AI Model Prediction
      ↓
Display Disease + Confidence
```
### Example code:

```
import streamlit as st
from PIL import Image
import tensorflow as tf

model = tf.keras.models.load_model("models/agroguard_model.h5")

st.title("AgroGuard AI")

uploaded = st.file_uploader("Upload a leaf image")

if uploaded:
    image = Image.open(uploaded)
    st.image(image)

    prediction = model.predict(process(image))
    st.write("Prediction:", prediction)
```
### Running the demo:

`streamlit run app/streamlit_app.py`

### Sample 

![Sample App](docs/agroguard-app1.png)

![Sample App](docs/agroguard-app2.png)

### Screenshot of local environment during development:

![Local Environment](docs/agroguard-local-env.png)

## Challenges

AgroGuard AI does not solve every crop disease problem. Some limitations may include:

1. Some diseases appear visually similar
2. Lighting conditions can affect image quality
3. Smartphones may vary in camera quality
4. Certain diseases require laboratory testing for confirmation

Generally, AI predictions should be used as decision support not as a replacement for professional agricultural advice.

## Future Improvements

Future versions of AgroGuard AI could evolve into a full agricultural intelligence platform.

### Possible improvements may include:

- Pest detection models.
- Integration with satellite crop monitoring.
- Integration with agricultural extension services.
- Multilingual support for African languages.

With additional data and partnerships, the system could scale to support more African crops and more farmers across multiple African countries.

### This project demonstrated:

Machine Learning, Deep learning, Transfer learning, Computer Vision, Data Science, Dataset preprocessing, Training pipelines, Evaluation metrics, Software Engineering, Modular code, Reproducible training, Structured repository, Social Impact, Agriculture and food security, African development.

## Acknowledgments

**PlantVillage Dataset**
- https://www.kaggle.com/datasets/emmarex/plantdisease

**Food and Agriculture Organization**
- https://www.fao.org

**World Bank Open Data**
- https://data.worldbank.org

Research inspiration from global work in AI-powered precision agriculture.

## Project Owner

- **Name:** Ndudi-Okehi Ndudi
- **Email:** ndudiokehi@gmail.com
- **Linkedin:** www.linkedin.com/in/ndudi-okehi/813139370
