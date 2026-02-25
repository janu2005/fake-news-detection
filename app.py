from flask import Flask, render_template, request
import pickle

# Create Flask app
app = Flask(__name__)

# Load trained ML model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    news_text = request.form["news"]

    # Convert text to vector
    data = vectorizer.transform([news_text])

    # Prediction
    prediction = model.predict(data)[0]

    # Confidence score
    confidence = model.predict_proba(data).max() * 100
    confidence = round(confidence, 2)

    return render_template(
        "index.html",
        result=prediction,
        confidence=confidence
    )

# Run app
if __name__ == "__main__":
    app.run(debug=True)