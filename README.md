# CyberShield — Network Threat Detection (CNN)

A cybersecurity deep learning web application built with **Python, Flask, and TensorFlow/Keras CNN** that analyzes network flow features to classify potential threats with confidence scores and generate automated PDF reports.

## ✨ Key Features
- **17 Network Flow Features Analyzed:** Destination Port, Flow Duration, Forward/Backward Packet counts & lengths, Flow Bytes/s, Flow Packets/s, Flow/Fwd/Bwd IAT stats, Packet Length Mean/Std, and SYN Flag Count.
- **Deep Learning Pipeline:** Preprocessed with `scaler.save`, classified via trained `model/cnn_model.h5`, decoded with `label_encoder.save`.
- **Authenticated Prediction UI:** Login-protected Flask web interface with instant confidence percentage output.
- **Automated PDF Reports:** Sample generated reports stored under `network-threat-cnn/reports/`.

## 🛠️ Tech Stack
- Python · Flask · TensorFlow / Keras · scikit-learn · joblib · NumPy

## 🚀 Running Locally
```bash
cd network-threat-cnn
pip install flask numpy joblib tensorflow scikit-learn
python app.py
```

> **Security Note:** Before deploying publicly, replace the demo `app.secret_key` and hardcoded login credentials in `app.py` with environment variables.

## 👤 Author
**Ranjith Kumar R** — Software Developer (2 Years Experience) · [LinkedIn](https://www.linkedin.com/in/ranjith1011kumar/) · [Portfolio](https://devranjith.netlify.app)
