import numpy as np
import joblib
from tensorflow.keras.models import load_model

model = load_model("model/cnn_model.h5")
scaler = joblib.load("model/scaler.save")
le = joblib.load("model/label_encoder.save")

features = [
    "Destination Port","Flow Duration","Total Fwd Packets",
    "Total Backward Packets","Total Length of Fwd Packets",
    "Total Length of Bwd Packets","Fwd Packet Length Max",
    "Bwd Packet Length Max","Flow Bytes/s","Flow Packets/s",
    "Flow IAT Mean","Flow IAT Std","Fwd IAT Total",
    "Bwd IAT Total","Packet Length Mean",
    "Packet Length Std","SYN Flag Count"
]

vals = []
print("\nEnter values:")

for i,f in enumerate(features,1):
    vals.append(float(input(f"{i}. {f}: ")))

X = np.array(vals).reshape(1,-1)
X = scaler.transform(X)
X = X.reshape(1, X.shape[1], 1)

probs = model.predict(X)[0]
pred_class = np.argmax(probs)

attack_name = le.inverse_transform([pred_class])[0]

print("\nPredicted class:", attack_name)
print("Confidence:", round(probs[pred_class]*100,2), "%")


