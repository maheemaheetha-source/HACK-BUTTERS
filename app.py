from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    transformed_news = vectorizer.transform([news])
    prediction = model.predict(transformed_news)

    if prediction[0] == "FAKE":
        result = "❌ This News is FAKE"
    else:
        result = "✅ This News is REAL"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)