# Medical Diagnosis Assistant
Predicts possible diseases from symptoms and detects
pneumonia from chest X-rays. Learning project only.

## Methods
- X-ray: MobileNetV2 transfer learning
- Symptoms: Random Forest
- Interface: Streamlit

## Results
- X-ray accuracy: 85% (624 test images)
- Pneumonia recall: 98%, precision: 82%
- Symptom accuracy: 97.6% (simple public dataset)

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- 86 of 234 normal X-rays were flagged as pneumonia
- Not validated for clinical use