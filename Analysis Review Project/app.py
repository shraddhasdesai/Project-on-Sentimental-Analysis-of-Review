from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None

    if request.method == "POST":
        review = request.form["review"]
        review_vec = vectorizer.transform([review])

        result = model.predict(review_vec)[0]
        prob = model.predict_proba(review_vec).max() * 100

        if result == "Negative":
            prediction = "Negative 😞"
        elif result == "Neutral":
            prediction = "Neutral 😐"
        else:
            prediction = "Positive 😊"

        confidence = f"{prob:.2f}%"

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)