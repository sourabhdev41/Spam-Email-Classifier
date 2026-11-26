from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "spam_model.pkl")
model = None

def load_model():
    """Load the trained model from the model folder."""
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

load_model()

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    email_text = ""
    error = None

    if request.method == "POST":
        email_text = request.form.get("email_text", "").strip()

        if not email_text:
            error = "Please enter an email message."
        elif model is None:
            error = "The model is missing. Please run train_model.py first."
        else:
            prediction = model.predict([email_text])[0]
            probabilities = model.predict_proba([email_text])[0]
            confidence = round(max(probabilities) * 100, 2)

            result = {
                "label": "Spam" if prediction == 1 else "Genuine",
                "confidence": confidence,
                "is_spam": bool(prediction == 1)
            }

    return render_template(
        "index.html",
        result=result,
        email_text=email_text,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)
