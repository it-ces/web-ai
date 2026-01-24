# main app

from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Cargar modelo ya entrenado
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    pred = None
    
    if request.method == "POST":
        tamano = float(request.form["tamano"])
        X_new = np.array([[tamano]])
        pred = model.predict(X_new)[0]
    
    return render_template("index.html", pred=pred)

if __name__ == "__main__":
    app.run(debug=True)
