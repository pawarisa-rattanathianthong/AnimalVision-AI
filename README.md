
# AnimalVision AI

A deep learning-based animal image classification web application
using MobileNetV2, Transfer Learning, and Streamlit.

## Project Overview

AnimalVision AI is an interactive computer vision application
that classifies animal images into 90 categories.

The application uses a fine-tuned MobileNetV2 model and provides
prediction results, confidence scores, and the top five
predicted animal categories through a web-based dashboard.

## Live Demo

Try AnimalVision AI directly through the deployed Streamlit
web application.

[Launch AnimalVision AI](https://animalvision-ai-pawarisa.streamlit.app)

The currently deployed application uses the fine-tuned
MobileNetV2 model.

## Main Features

- Animal image classification across 90 categories
- JPG, JPEG, and PNG image upload
- Image preview
- Interactive Crop & Zoom
- Adjustable horizontal and vertical crop positions
- Animal classification results
- Prediction confidence scores
- Top 5 predictions
- Interactive Streamlit dashboard
- Custom CSS styling
- Cached model loading

## Technologies

### Artificial Intelligence and Deep Learning

- TensorFlow
- Keras
- MobileNetV2
- Convolutional Neural Networks (CNN)
- Transfer Learning
- Fine-tuning

### Image Processing and Data Handling

- NumPy
- Pillow
- JSON

### Application Development

- Python
- Streamlit
- HTML
- CSS
## Application Screenshots

### Home Page

![Home Page](screenshots/home.webp)

### Animal Classification and Top-5 Predictions

![Prediction Result](screenshots/prediction.webp)

### Interactive Crop & Zoom

![Crop and Zoom](screenshots/crop_zoom.webp)

## Dataset Information

The project uses the Animal Image Dataset
(90 Different Animals) available on Kaggle.

| Property | Value |
|---|---|
| Total Images | 5,400 |
| Animal Categories | 90 |
| Images per Category | 60 |
| Model Input Size | 224 × 224 × 3 |

**Dataset Source:**
[Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals)

The original dataset is not included in this repository.

## Model Architecture

| Component | Description |
|---|---|
| Base Model | MobileNetV2 |
| Input Shape | 224 × 224 × 3 |
| Data Augmentation | Integrated augmentation layers |
| Preprocessing | Integrated Rescaling layer |
| Pooling | Global Average Pooling 2D |
| Dropout | 0.3 |
| Output Layer | Dense, 90 units |
| Activation | Softmax |

## Supported Animal Categories

The model supports 90 animal categories, including:

- Cat
- Dog
- Elephant
- Lion
- Tiger
- Panda
- Koala
- Dolphin
- Penguin
- Zebra
- Butterfly
- And many more

[View all 90 animal categories](class_names.json)

## System Workflow

```mermaid
flowchart TD
    A[Upload Animal Image] --> B[Image Preview]
    B --> C{Crop and Zoom?}
    C -->|Yes| D[Adjust Image Region]
    C -->|No| E[Image Preprocessing]
    D --> E
    E --> F[Resize to 224 x 224]
    F --> G[MobileNetV2 Model]
    G --> H[Animal Classification]
    H --> I[Confidence Score]
    H --> J[Top 5 Predictions]
```

## Image Preprocessing

Before classification, the application performs:

1. Image orientation correction
2. RGB color conversion
3. Optional cropping and zooming
4. Aspect-ratio-preserving resizing to 224 × 224 pixels
5. Conversion to a float32 tensor
6. Batch dimension expansion

The trained model contains an integrated Rescaling layer.
Therefore, additional external normalization is not required.

## Project Structure

```text
AnimalVision-AI/
├── app.py
├── animalvision_mobilenetv2_finetuned_extra.keras
├── class_names.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation Guide

### 1. Clone the Repository

```bash
git clone https://github.com/pawarisa-rattanathianthong/AnimalVision-AI.git
cd AnimalVision-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Open the Application

```text
http://localhost:8501
```

## How to Use

1. Upload an animal image.
2. Preview the uploaded image.
3. Enable Crop & Zoom if necessary.
4. Adjust the zoom level and crop position.
5. View the predicted animal category.
6. Check the prediction confidence score.
7. Explore the top five predictions.

## Model and Application Files

- `app.py` — Streamlit application
- `animalvision_mobilenetv2_finetuned_extra.keras` — Fine-tuned classification model
- `class_names.json` — Mapping of 90 animal categories
- `requirements.txt` — Python dependencies
- `.gitignore` — Git exclusion rules

## Limitations

- The model is limited to its 90 trained animal categories.
- Prediction results may be affected by image quality,
  background complexity, lighting, and animal size.
- The model performs image classification rather than
  object detection.
- Prediction confidence does not guarantee correctness.
- Images containing animals outside the supported categories
  may produce incorrect predictions.

## Project Status

A functional deep learning-based animal image classification
prototype deployed as an interactive Streamlit web application
for learning and portfolio demonstration.

## Developer

**Pawarisa Rattanathianthong**

Computer Science, Faculty of Science

Silpakorn University, Thailand

[GitHub Profile](https://github.com/pawarisa-rattanathianthong)
