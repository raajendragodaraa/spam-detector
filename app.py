from flask import Flask, request, render_template
import pickle
import os

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = pickle.load(open(MODEL_PATH, "rb"))
    vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))
else:
    model = None
    vectorizer = None
    print("Warning: Model or Vectorizer not found. Please run train.py first.")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        msg = request.form.get("message", "")
        if msg.strip() and model and vectorizer:
            data = vectorizer.transform([msg])
            pred = model.predict(data)[0]
            prediction = "Spam" if pred == 1 else "Not Spam"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
