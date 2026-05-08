from flask import Flask, render_template, request, redirect, url_for, session, send_file
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import os
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from datetime import datetime

app = Flask(__name__)
app.secret_key = "secret123"

# ------------------ Load Model Files ------------------
model = load_model("model/cnn_model.h5")
scaler = joblib.load("model/scaler.save")
le = joblib.load("model/label_encoder.save")

# ------------------ 15 Input Features ------------------
FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Length of Fwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean"
]

# ------------------ Login Credentials ------------------
USERNAME = "admin"
PASSWORD = "1234"


# ------------------ Login Page ------------------
@app.route("/", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == USERNAME and password == PASSWORD:
            session["user"] = username
            return redirect(url_for("predict_page"))
        else:
            error = "Invalid Username or Password!"

    return render_template("login.html", error=error)


# ------------------ Predict Page ------------------
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if "user" not in session:
        return redirect(url_for("login"))

    result = None
    confidence = None
    error = None

    if request.method == "POST":
        try:
            values = []

            # Collect input values
            for f in FEATURES:
                v = request.form.get(f)

                if v is None or v.strip() == "":
                    error = "All fields are required!"
                    return render_template("predict.html", features=FEATURES, error=error)

                values.append(float(v))

            # Convert to numpy array
            X = np.array(values).reshape(1, -1)

            # Scale input
            X = scaler.transform(X)

            # Reshape for CNN
            X = X.reshape(1, X.shape[1], 1)

            # Predict probabilities
            probs = model.predict(X, verbose=0)[0]
            idx = np.argmax(probs)

            # Output label
            result = le.inverse_transform([idx])[0]

            # Confidence score
            confidence = round(float(probs[idx]) * 100, 2)

            # Store values for report
            session["last_result"] = result
            session["last_confidence"] = confidence
            session["last_inputs"] = values
            session["last_probs"] = probs.tolist()
            session["last_classes"] = le.classes_.tolist()

        except Exception as e:
            error = "Invalid input values! Please enter numeric values only."

    return render_template(
        "predict.html",
        features=FEATURES,
        result=result,
        confidence=confidence,
        error=error
    )


# ------------------ Download PDF Report ------------------
@app.route("/download_report")
def download_report():
    if "user" not in session:
        return redirect(url_for("login"))

    if "last_result" not in session:
        return redirect(url_for("predict_page"))

    os.makedirs("reports", exist_ok=True)

    result = session["last_result"]
    confidence = session["last_confidence"]
    inputs = session.get("last_inputs", [])

    classes = session.get("last_classes", [])
    probs = session.get("last_probs", [])

    # ----------------- Create Matplotlib Graph -----------------
    prob_percent = [round(p * 100, 2) for p in probs]

    sorted_data = sorted(zip(prob_percent, classes), reverse=True)

    top_probs = [x[0] for x in sorted_data[:6]]
    top_classes = [x[1] for x in sorted_data[:6]]

    plt.figure(figsize=(6, 4), dpi=150)
    plt.barh(top_classes, top_probs)
    plt.xlabel("Probability (%)")
    plt.title("Top Attack Prediction Probabilities")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", linestyle="--", alpha=0.6)
    plt.tight_layout()

    chart_path = "reports/attack_probability_chart.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close()

    # ----------------- Create PDF Report -----------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = f"reports/CyberShield_Report_{timestamp}.pdf"

    c = canvas.Canvas(pdf_path)

    # Title
    c.setFont("Helvetica-Bold", 20)
    c.drawString(170, 800, "CyberShield Report")

    # Time
    c.setFont("Helvetica", 12)
    c.drawString(50, 770, f"Generated Time: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")

    # Prediction Output
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 735, "Prediction Output:")

    c.setFont("Helvetica", 13)
    c.drawString(50, 710, f"Attack Type: {result}")
    c.drawString(50, 690, f"Confidence Score: {confidence}%")

    # Input Parameters
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 655, "Input Parameters:")

    c.setFont("Helvetica", 10)

    y_pos = 635
    for i in range(len(FEATURES)):
        if i < len(inputs):
            c.drawString(60, y_pos, f"{FEATURES[i]} : {inputs[i]}")
            y_pos -= 15

    # ----------------- Graph Placement FIXED -----------------
    c.drawImage(chart_path, 90, 180, width=430, height=260)

    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, 160, "Graph shows top 6 attack probabilities predicted by CNN model.")
    c.drawString(50, 145, "This report is generated using CNN-based Network Threat Detection System.")

    c.save()

    return send_file(pdf_path, as_attachment=True)


# ------------------ Logout ------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ------------------ Run App ------------------
if __name__ == "__main__":
    app.run(debug=True)
