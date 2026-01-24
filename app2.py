from flask import Flask, request, render_template
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)
model = joblib.load("model2.pkl")

@app.route("/", methods=["GET", "POST"])
def index2():
    pred = None
    img = None

    if request.method == "POST":
        tamano = float(request.form["tamano"])
        habitaciones = int(request.form["habitaciones"])
        ciudad = request.form["ciudad"]
        tipo = request.form["tipo"]

        X_new = pd.DataFrame([{
            "tamano": tamano,
            "habitaciones": habitaciones,
            "ciudad": ciudad,
            "tipo": tipo
        }])

        pred = model.predict(X_new)[0]

        # Gráfico simple: precio vs tamaño
        sizes = [40, 60, 80, 100, 120]
        prices = [model.predict(pd.DataFrame([{
            "tamano": s,
            "habitaciones": habitaciones,
            "ciudad": ciudad,
            "tipo": tipo
        }]))[0] for s in sizes]

        plt.figure()
        plt.plot(sizes, prices)
        plt.xlabel("Tamaño")
        plt.ylabel("Precio")
        plt.title("Precio vs Tamaño")

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        plt.close()
        buf.seek(0)
        img = base64.b64encode(buf.getvalue()).decode()

    return render_template("index2.html", pred=pred, img=img)

if __name__ == "__main__":
    app.run(debug=True)
