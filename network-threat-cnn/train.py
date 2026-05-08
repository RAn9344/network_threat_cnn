import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
import joblib
import os
from sklearn.utils.class_weight import compute_class_weight


os.makedirs("model", exist_ok=True)

df = pd.read_csv("data/combine.csv")
df.columns = df.columns.str.strip()

cols = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Length of Fwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd Header Length",
    "Bwd Header Length",
    "Attack Type"
]

for c in cols:
    if c not in df.columns:
        print("❌ Missing column:", c)
        exit()

data = df[cols].copy()

X = data.drop("Attack Type", axis=1).values
y_text = data["Attack Type"].astype(str).values

X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

le = LabelEncoder()
y = le.fit_transform(y_text)
joblib.dump(le, "model/label_encoder.save")

scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "model/scaler.save")

X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

num_classes = len(np.unique(y))

model = Sequential()
model.add(Conv1D(64, 3, activation="relu", input_shape=(X_train.shape[1], 1)))
model.add(MaxPooling1D(2))
model.add(Dropout(0.2))

model.add(Conv1D(32, 3, activation="relu"))
model.add(MaxPooling1D(2))
model.add(Dropout(0.2))

model.add(Flatten())
model.add(Dense(128, activation="relu"))
model.add(Dense(num_classes, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=128,
    validation_data=(X_test, y_test)
)

model.save("model/cnn_model.h5")

print("✅ Training Completed Successfully!")
print("Total Input Features:", X.shape[1])
print("Classes:", le.classes_)
