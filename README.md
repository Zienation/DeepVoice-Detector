
# VoiceGuard AI — End-to-End Audio Deepfake Detection Using Wav2Vec 2.0

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-8A2BE2)
![Audio Classification](https://img.shields.io/badge/Audio%20Classification-0078D4)
![Dataset](https://img.shields.io/badge/Dataset-10%2C000%20Samples-green)

## Project Overview

**VoiceGuard AI** is an end-to-end deep learning system designed to detect synthetic speech and audio deepfakes by distinguishing genuine human speech from AI-generated audio.

The project leverages Meta AI's pretrained **Wav2Vec 2.0** architecture and fine-tunes it using the **Fake-or-Real (FoR) Dataset** to perform binary audio classification.

With the rapid advancement of generative AI and voice cloning technologies, identifying synthetic audio has become increasingly important for cybersecurity, digital forensics, identity protection, and misinformation prevention.

This project demonstrates how pretrained audio representation models can be adapted to audio authenticity classification through transfer learning and supervised fine-tuning.

The entire machine learning pipeline is implemented in Google Colab, covering automated dataset acquisition, audio preprocessing, feature extraction, model training, validation, inference, and model export for future deployment.

---

## Project Objectives

- Develop a deep learning model capable of distinguishing genuine human speech from synthetic audio.
- Implement an end-to-end audio classification pipeline.
- Fine-tune a pretrained Wav2Vec 2.0 model for audio deepfake detection.
- Maintain a balanced dataset containing real and fake audio samples.
- Optimize resource consumption for cloud-based training environments.
- Target a validation accuracy above 85%.
- Perform inference on user-provided voice recordings.
- Export the trained model for future deployment and API integration.

---

## Key Features

### 1. Automated Dataset Acquisition

- Automatic dataset downloading through KaggleHub.
- Integration with the Fake-or-Real audio dataset.
- Selection of two-second audio recordings.
- Automated audio file scanning and organization.
- Resource-aware dataset sampling.

### 2. Balanced Dataset Preparation

- A total of 10,000 audio samples.
- Balanced distribution of real and fake audio.
- Separate training, validation, and testing datasets.
- Reproducible dataset shuffling using a fixed random seed.
- Integration with Hugging Face Datasets.

### 3. Audio Preprocessing

- Audio resampling to 16 kHz.
- Mono audio conversion during inference.
- Waveform amplitude normalization during training preprocessing.
- Audio padding and truncation.
- Raw waveform feature extraction.
- Standardized input preparation for Wav2Vec 2.0.

### 4. Transfer Learning and Fine-Tuning

- Pretrained Wav2Vec 2.0 base model.
- Custom binary audio classification head.
- Full model fine-tuning.
- GPU-accelerated training.
- Automatic validation after each epoch.
- Best model checkpoint selection based on validation accuracy.

### 5. Audio Deepfake Classification

The model classifies audio recordings into two categories:

- **Real:** Genuine human speech.
- **Fake:** Synthetic or AI-generated speech.

The inference pipeline uses Softmax to calculate model confidence scores for both classes.

### 6. Voice Note Inference

- Support for user-provided audio recordings.
- WAV and MP3 input support, depending on the installed audio backend.
- Automatic audio resampling.
- Real-time prediction within the notebook environment.
- Classification confidence visualization through textual output.

### 7. Model Export

- Export trained model weights.
- Save model configuration and label mappings.
- Save the Wav2Vec 2.0 feature extractor.
- Package model artifacts into a ZIP archive.
- Prepare model files for future cloud hosting and API integration.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Wav2Vec 2.0 | Pretrained audio representation model |
| Hugging Face Transformers | Model integration and fine-tuning |
| Hugging Face Datasets | Dataset management and preprocessing |
| Librosa | Audio loading and signal processing |
| SoundFile | Audio file processing |
| NumPy | Numerical computation |
| Pandas | Dataset organization |
| Scikit-learn | Supporting machine learning utilities |
| Accelerate | Training infrastructure |
| KaggleHub | Automated dataset acquisition |
| CUDA | GPU acceleration |
| Google Colab | Development and training environment |

---

## Dataset

This project uses the **Fake-or-Real (FoR) Dataset**, a dataset containing genuine and synthetically generated speech recordings.

Dataset source:

[The Fake-or-Real Dataset — Kaggle](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset)

The project selects audio samples from the `for-2sec` subset to reduce computational requirements and maintain consistent audio duration.

### Dataset Specifications

| Parameter | Description |
|---|---|
| Dataset | Fake-or-Real (FoR) |
| Selected subset | for-2sec |
| Total selected samples | 10,000 |
| Audio duration | 2 seconds |
| Sampling rate | 16,000 Hz |
| Audio channels | Mono |
| Number of classes | 2 |
| Classification type | Binary classification |
| Class distribution | Balanced |

### Dataset Distribution

| Dataset Split | Real | Fake | Total | Percentage |
|---|---:|---:|---:|---:|
| Training | 4,000 | 4,000 | 8,000 | 80% |
| Validation | 500 | 500 | 1,000 | 10% |
| Testing | 500 | 500 | 1,000 | 10% |
| **Total** | **5,000** | **5,000** | **10,000** | **100%** |

### Label Mapping

| Label ID | Class | Description |
|---|---|---|
| 0 | Real | Genuine human speech |
| 1 | Fake | Synthetic or AI-generated speech |

---

## Model Architecture

The project utilizes the pretrained Wav2Vec 2.0 base model developed by Meta AI.

**Model checkpoint:**

`facebook/wav2vec2-base`

Pretrained model:

[Wav2Vec 2.0 Base — Hugging Face](https://huggingface.co/facebook/wav2vec2-base)

Wav2Vec 2.0 learns meaningful speech representations directly from raw audio waveforms without requiring manually engineered acoustic features such as MFCCs or spectrograms.

The pretrained architecture is adapted to binary audio classification using `AutoModelForAudioClassification`.

### Architecture Overview

```mermaid
flowchart TD
    A[Raw Audio Input] --> B[Audio Resampling - 16 kHz]
    B --> C[Audio Preprocessing]
    C --> D[Wav2Vec 2.0 Feature Extractor]
    D --> E[Convolutional Feature Encoder]
    E --> F[Transformer Encoder]
    F --> G[Classification Head]
    G --> H[Softmax]
    H --> I[Real Human Speech]
    H --> J[AI-Generated Speech]
```

The convolutional feature encoder processes raw audio waveforms, while the Transformer encoder captures contextual speech representations.

The classification head produces logits for the two target classes, which are converted into confidence scores using Softmax during inference.

---

## Training Configuration

The model is fine-tuned using the Hugging Face Trainer API.

| Hyperparameter | Value |
|---|---|
| Base model | facebook/wav2vec2-base |
| Training epochs | 3 |
| Learning rate | 3e-5 |
| Training batch size | 8 |
| Evaluation batch size | 8 |
| Weight decay | 0.01 |
| Maximum training audio length | 32,000 samples |
| Sampling rate | 16,000 Hz |
| Evaluation strategy | Every epoch |
| Checkpoint strategy | Every epoch |
| Logging steps | 50 |
| Best model selection metric | Accuracy |
| Fine-tuning strategy | Full model fine-tuning |
| Target validation accuracy | Above 85% |

All model parameters are made trainable, allowing the pretrained audio representations to adapt to the audio deepfake classification task.

---

## End-to-End Machine Learning Pipeline

```mermaid
flowchart TD
    A[Kaggle FoR Dataset] --> B[Dataset Download]
    B --> C[Audio File Selection]
    C --> D[Balanced Dataset Preparation]
    D --> E[Train - Validation - Test]
    E --> F[Audio Preprocessing]
    F --> G[Feature Extraction]
    G --> H[Wav2Vec 2.0 Fine-Tuning]
    H --> I[Validation Accuracy]
    I --> J[Best Model Selection]
    J --> K[Sample Test Inference]
    K --> L[Voice Note Classification]
    J --> M[Model Export]
    M --> N[Deployment Preparation]
```

### Pipeline Stages

1. Install required dependencies.
2. Configure Kaggle authentication.
3. Download the Fake-or-Real dataset.
4. Select and organize 10,000 audio samples.
5. Prepare balanced dataset splits.
6. Resample and normalize audio waveforms.
7. Extract audio input features.
8. Initialize the pretrained Wav2Vec 2.0 model.
9. Fine-tune the model.
10. Monitor validation accuracy.
11. Select the best model checkpoint.
12. Perform sample test inference.
13. Export the trained model and feature extractor.

---

## Model Evaluation

The notebook monitors classification accuracy during training and validation.

Accuracy is calculated using the following formula:

```math
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
```

Where:

- TP: Fake audio correctly classified as fake.
- TN: Real audio correctly classified as real.
- FP: Real audio incorrectly classified as fake.
- FN: Fake audio incorrectly classified as real.

The best model checkpoint is selected automatically based on validation accuracy.

### Evaluation Status

| Evaluation Component | Status |
|---|---|
| Training accuracy monitoring | Supported through additional metric evaluation |
| Validation accuracy monitoring | Implemented |
| Best checkpoint selection | Implemented |
| Held-out test dataset preparation | Implemented |
| Individual test sample inference | Implemented |
| Full test dataset evaluation | Planned |
| Confusion matrix | Planned |
| Precision, recall, and F1-score | Planned |
| Equal Error Rate (EER) | Planned |
| ROC-AUC evaluation | Planned |

The project targets a validation accuracy above 85%. This target should not be interpreted as a verified final test accuracy.

---

## Sample Inference Result

The notebook includes an inference demonstration using an audio recording from the held-out test dataset.

The recorded output is:

```text
=============================================
VOICE NOTE ANALYSIS RESULT
=============================================

Prediction       : AI-GENERATED AUDIO (FAKE)

Real Confidence  : 0.03%
Fake Confidence  : 99.97%

=============================================
```

The selected audio sample belongs to the fake class and was correctly classified by the model.

This result represents the model's confidence for one individual audio sample, not its overall classification accuracy.

---

## Repository Structure

```text
voiceguard-ai-deepfake-detection/
│
├── Voice_Checker.ipynb
└── README.md
```

### Generated Model Artifacts

After successful training and model export, the notebook generates:

```text
model_deepfake_siap_hosting/
│
├── config.json
├── model.safetensors
└── preprocessor_config.json
```

The exported directory is compressed into:

```text
model_deepfake_audio.zip
```

The exact generated filenames may vary depending on the installed Transformers version.

The exported model artifacts are generated during notebook execution and are not necessarily included in this repository.

---

## Getting Started

### Prerequisites

- Python
- Google Colab or a compatible Jupyter environment
- Internet connection
- Kaggle account
- Kaggle API credentials
- CUDA-compatible GPU (recommended)
- Sufficient disk space for dataset downloading

Google Colab with GPU acceleration is recommended for training the model.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Zienation/voiceguard-ai-deepfake-detection.git

cd voiceguard-ai-deepfake-detection
```

### Step 2 — Install Dependencies

```bash
pip install transformers datasets librosa soundfile torch accelerate kaggle kagglehub scikit-learn numpy pandas
```

### Step 3 — Configure Kaggle Authentication

Configure your Kaggle credentials securely using environment variables or Google Colab Secrets.

Never hardcode API credentials directly into a public notebook.

For Google Colab, create the following secrets:

```text
KAGGLE_USERNAME
KAGGLE_KEY
```

Retrieve the credentials securely:

```python
import os
from google.colab import userdata

os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
```

Download the dataset:

```python
import kagglehub

downloaded_path = kagglehub.dataset_download(
    "mohammedabdeldayem/the-fake-or-real-dataset"
)
```

### Step 4 — Enable GPU Acceleration

In Google Colab, navigate to:

```text
Runtime > Change runtime type > GPU
```

Verify GPU availability:

```python
import torch

print(torch.cuda.is_available())
```

### Step 5 — Train the Model

Open:

```text
Voice_Checker.ipynb
```

Execute the notebook cells sequentially to perform dataset preparation, preprocessing, feature extraction, model fine-tuning, validation, and model export.

---

## Audio Inference

After training the model, upload an audio recording to the notebook environment.

Run the inference function:

```python
detect_voice_note("sample_voice.wav")
```

For an MP3 recording:

```python
detect_voice_note("sample_voice.mp3")
```

The function performs the following operations:

1. Loads the audio recording.
2. Converts the audio to mono.
3. Resamples the waveform to 16 kHz.
4. Extracts model input features.
5. Performs model inference without gradient computation.
6. Applies Softmax to the output logits.
7. Displays the predicted class and confidence scores.

---

## Loading the Exported Model

The exported model can be loaded independently without repeating the training process.

```python
import torch
import librosa

from transformers import (
    AutoModelForAudioClassification,
    Wav2Vec2FeatureExtractor
)

model_path = "./model_deepfake_siap_hosting"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

feature_extractor = (
    Wav2Vec2FeatureExtractor.from_pretrained(model_path)
)

model = (
    AutoModelForAudioClassification
    .from_pretrained(model_path)
    .to(device)
)

model.eval()
```

### Example Prediction

```python
audio_path = "sample_voice.wav"

speech, sr = librosa.load(
    audio_path,
    sr=16000,
    mono=True
)

inputs = feature_extractor(
    speech,
    sampling_rate=16000,
    return_tensors="pt",
    padding=True
)

input_values = inputs.input_values.to(device)

with torch.no_grad():
    logits = model(input_values).logits

probabilities = torch.softmax(logits, dim=-1)[0]

predicted_class = probabilities.argmax().item()

print("Prediction:", model.config.id2label[predicted_class])
print(f"Real Confidence: {probabilities[0].item():.2%}")
print(f"Fake Confidence: {probabilities[1].item():.2%}")
```

This example demonstrates how the exported model can be integrated into an independent Python application.

---

## Deployment Preparation

The trained model is exported using Hugging Face's `save_pretrained()` method.

```python
model.save_pretrained(
    "./model_deepfake_siap_hosting"
)

feature_extractor.save_pretrained(
    "./model_deepfake_siap_hosting"
)
```

The exported model can serve as the foundation for future deployment using:

- Hugging Face Hub
- Hugging Face Spaces
- Hugging Face Inference Endpoints
- FastAPI
- Flask
- Streamlit
- Docker
- Cloud-based GPU inference services

These deployment options represent potential integrations. The current notebook focuses on training, inference, and model export rather than implementing a complete production API.

---

## Potential Applications

VoiceGuard AI explores audio deepfake detection techniques that may contribute to:

### Cybersecurity

- Synthetic voice detection.
- Voice phishing risk assessment.
- Audio-based fraud prevention.

### Digital Forensics

- Suspicious audio recording analysis.
- Audio authenticity assessment.
- Synthetic speech identification.

### Social Media and Content Moderation

- AI-generated audio screening.
- Synthetic media identification.
- Misinformation detection support.

### Research and Development

- Audio representation learning.
- Speech classification research.
- Deepfake detection experimentation.
- Transfer learning for audio applications.

The model should be used as a supporting detection tool rather than the sole basis for determining audio authenticity.

---

## Learning Outcomes

The development of this project demonstrates practical experience in:

- End-to-end machine learning pipeline development.
- Audio signal processing.
- Audio waveform preprocessing.
- Deep learning for speech classification.
- Transfer learning and model fine-tuning.
- Transformer-based audio architectures.
- Hugging Face Transformers.
- Hugging Face Datasets.
- GPU-accelerated model training.
- Binary classification.
- Model validation and checkpoint management.
- Audio inference.
- Model serialization and export.
- Deployment-oriented AI development.

---

## Limitations

- The training dataset is limited to 10,000 selected audio samples.
- Training primarily uses two-second audio recordings.
- Performance on longer recordings has not been comprehensively evaluated.
- Generalization to unseen voice cloning technologies is not established.
- Background noise, audio compression, and recording quality may affect predictions.
- The training and inference preprocessing pipelines are not fully identical.
- Softmax confidence scores are not necessarily calibrated probabilities.
- Full held-out test dataset evaluation is not yet implemented.
- Model performance on different languages, accents, and recording environments requires further evaluation.
- The current implementation does not provide a production-ready API.
- The model should not be treated as definitive proof of audio authenticity.

---

## Future Improvements

- [ ] Implement full held-out test dataset evaluation.
- [ ] Add precision, recall, and F1-score metrics.
- [ ] Generate confusion matrix visualizations.
- [ ] Implement ROC-AUC and Equal Error Rate evaluation.
- [ ] Evaluate model performance on unseen deepfake datasets.
- [ ] Integrate the ASVspoof dataset.
- [ ] Expand training data diversity.
- [ ] Implement audio data augmentation.
- [ ] Improve robustness against background noise.
- [ ] Improve robustness against audio compression.
- [ ] Standardize training and inference preprocessing.
- [ ] Implement chunk-based inference for longer recordings.
- [ ] Explore alternative pretrained audio architectures.
- [ ] Implement model confidence calibration.
- [ ] Develop a REST API using FastAPI.
- [ ] Develop an interactive Streamlit dashboard.
- [ ] Deploy the trained model to Hugging Face.
- [ ] Implement Docker-based deployment.
- [ ] Optimize model inference latency.

---

## Responsible AI Usage

This project is intended for educational, research, and portfolio purposes.

Audio deepfake detection is a challenging and evolving research area. A high model confidence score does not guarantee that an audio recording is genuine or synthetic.

Predictions should be interpreted alongside additional evidence, human judgment, and appropriate verification methods.

The system should not be used as the sole decision-making mechanism in legal, financial, employment, or other high-stakes situations.

Users should also obtain appropriate consent before processing personal voice recordings.

---

## Acknowledgments

This project was developed using publicly available datasets, pretrained models, and open-source machine learning frameworks.

Special thanks to:

- [Meta AI — Wav2Vec 2.0](https://huggingface.co/facebook/wav2vec2-base)
- [The Fake-or-Real Dataset](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face Datasets](https://github.com/huggingface/datasets)
- [PyTorch](https://pytorch.org/)
- [Librosa](https://librosa.org/)
- [Kaggle](https://www.kaggle.com/)
- [Google Colab](https://colab.research.google.com/)

### Research Reference

Baevski, A., Zhou, H., Mohamed, A., & Auli, M. (2020).

**wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.**

[Research Paper — arXiv](https://arxiv.org/abs/2006.11477)

---

## License and Usage

This project is intended for educational, research, and portfolio purposes.

Third-party datasets, pretrained models, and software libraries remain subject to their respective licenses and usage policies.

---

## Author

**Kenzie Rofif Dhaniswara**

Informatics Student | AI Engineer | Machine Learning & Deep Learning Enthusiast

- GitHub: [Zienation](https://github.com/Zienation)

---

<p align="center">
  <b>VoiceGuard AI</b>
  <br>
  Exploring trustworthy audio through artificial intelligence.
</p>

<p align="center">
  Developed by Kenzie Rofif Dhaniswara
</p>

<p align="center">
  If you find this project useful, consider giving this repository a star!
</p>
