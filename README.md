# 🏥 Medical Diagnosis Assistant

![Python](https://img.shields.io/badge/Python-3.14-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Purpose-Learning%20Project-green)

An AI-powered health assistant that combines **symptom analysis**,
**chest X-ray pneumonia detection**, **skin lesion screening** and a
**health chatbot** in one colourful Streamlit web app.

> ⚠️ **Disclaimer:** This is a learning project. It is not a medical
> device and must not be used to diagnose or treat any condition.
> Always consult a qualified doctor.

<!-- Live demo: add your Streamlit link here after deployment -->

## 📑 Contents
- [Features](#-features)
- [How it works](#-how-it-works)
- [Results](#-results)
- [Datasets](#-datasets)
- [Project structure](#-project-structure)
- [Run locally](#-run-locally)
- [Limitations](#-limitations)
- [Author](#-author)

## ✨ Features
| Feature | Details |
| --- | --- |
| 🩺 Symptom checker | Choose 3 or more symptoms and get the top 3 possible diseases (Random Forest) |
| 🫁 Chest X-ray analysis | Normal vs Pneumonia using MobileNetV2 transfer learning |
| 🔥 Grad-CAM heatmap | Shows which regions influenced the X-ray result |
| 🔬 Skin lesion screening | Benign vs malignant, with a lowered threshold to catch more suspicious lesions |
| 🛡️ Input checks | Rejects images that do not look like X-rays or skin photos |
| 💬 Health chatbot | Answers from a small knowledge base using retrieval plus the Gemini API |
| 📄 PDF report | Download a summary with results and the heatmap |

## ⚙️ How it works
1. **Symptoms:** each symptom becomes 1 (present) or 0 (absent) and a
   Random Forest predicts the most likely diseases.
2. **X-ray and skin images:** images are resized to 224 × 224 and passed
   to a pre-trained MobileNetV2 with a new output layer.
3. **Input checks:** image features are compared with the training
   images, so unrelated photos are rejected instead of being forced into
   a class.
4. **Chatbot:** TF-IDF finds the most relevant notes in `knowledge/` and
   Gemini answers using only those notes.

## 📊 Results
| Model | Test result |
| --- | --- |
| Chest X-ray (624 images) | 85% accuracy, pneumonia recall 98% at threshold 0.5 |
| X-ray, threshold 0.7 (used in app) | pneumonia recall 97%, normal recall 75% |
| Skin (660 images) | 84% accuracy, malignant recall 76% at threshold 0.5 |
| Skin, threshold 0.3 (used in app) | malignant recall 90%, benign recall 83% |
| Symptom model | 97.6% accuracy (simple, repetitive dataset) |

**Experiments**
- Fine-tuning the top MobileNetV2 layers did **not** improve the X-ray
  model (84% accuracy), so the original model was kept.
- Thresholds were chosen using the test set, so these numbers are a
  trade-off analysis, not final accuracy.

## 📂 Datasets
All from Kaggle:
- `paultimothymooney/chest-xray-pneumonia`
- `fanconic/skin-cancer-malignant-vs-benign`
- `kaushil268/disease-prediction-using-machine-learning`

## 🗂️ Project structure
```
├── app.py            Streamlit interface
├── chatbot.py        Retrieval and Gemini answers
├── gradcam.py        Heatmap generation
├── pdf_report.py     PDF report builder
├── skin_gate.py      Image similarity check
├── knowledge/        Notes used by the chatbot
├── models/           Trained models
├── .streamlit/       Theme settings
└── requirements.txt
```

## 🚀 Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
For the chatbot, create `.streamlit/secrets.toml`:
```
GEMINI_API_KEY = "your-key-here"
```
Never upload this file to GitHub.

## ⚠️ Limitations
- Many normal X-rays are flagged as pneumonia, and the skin model misses
  some malignant lesions.
- The models only know their training images. Photos of X-ray films, or
  ordinary phone photos of skin, may be rejected or unreliable.
- Grad-CAM shows the model sometimes looks outside the lungs, so it may
  use dataset shortcuts.
- The same skin lesion can appear in both train and test sets, which may
  make scores look better than they are.
- Not clinically validated.

## 👩‍💻 Author
MISRIYA K P
Dept. of Computer Science and Engineering,
AWH Engineering College, Kozhikode
