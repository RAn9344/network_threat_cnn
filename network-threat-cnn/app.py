from flask import Flask, render_template, request, redirect, url_for, session
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = "secret123"

# ML models load pandrom
try:
    model = load_model("model/cnn_model.h5")
    scaler = joblib.load("model/scaler.save")
    le = joblib.load("model/label_encoder.save")
except Exception as e:
    print(f"Error loading models: {e}")

FEATURES = [
    "Destination Port","Flow Duration","Total Fwd Packets",
    "Total Backward Packets","Total Length of Fwd Packets",
    "Total Length of Bwd Packets","Fwd Packet Length Max",
    "Bwd Packet Length Max","Flow Bytes/s","Flow Packets/s",
    "Flow IAT Mean","Flow IAT Std","Fwd IAT Total",
    "Bwd IAT Total","Packet Length Mean",
    "Packet Length Std","SYN Flag Count"
]

USERNAME = "admin"
PASSWORD = "1234"

@app.route("/", methods=["GET","POST"])
def login():
    error = None # Start with None instead of empty string
    if request.method == "POST":
        if request.form["username"] == USERNAME and request.form["password"] == PASSWORD:
            session["user"] = USERNAME
            return redirect(url_for("predict"))
        else:
            error = "Invalid credentials. Please try again."
    return render_template("login.html", error=error)

@app.route("/predict", methods=["GET","POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    confidence = None
    error = None

    if request.method == "POST":
        try:
            values = []
            for f in FEATURES:
                v = request.form.get(f)
                if not v: # Field empty-ah iruntha error kaatum
                    error = "All network parameters are required!"
                    return render_template("predict.html", features=FEATURES, error=error)
                values.append(float(v))

            # ML Prediction Logic
            X = np.array(values).reshape(1,-1)
            X = scaler.transform(X)
            X = X.reshape(1, X.shape[1], 1)

            probs = model.predict(X)[0]
            idx = np.argmax(probs)

            result = le.inverse_transform([idx])[0]
            confidence = round(float(probs[idx])*100, 2)
            
        except Exception as e:
            error = f"Computation Error: {str(e)}"

    return render_template("predict.html",
                           features=FEATURES,
                           result=result,
                           confidence=confidence,
                           error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True)