import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Datos fake
data = pd.DataFrame({
    "tamano": [50, 60, 70, 80, 90, 100],
    "habitaciones": [1, 2, 2, 3, 3, 4],
    "ciudad": ["A", "A", "B", "B", "A", "B"],
    "tipo": ["casa", "apto", "casa", "apto", "apto", "casa"],
    "precio": [100, 130, 150, 180, 200, 230]
})

X = data.drop("precio", axis=1)
y = data["precio"]

# Preprocesamiento
cat_features = ["ciudad", "tipo"]
num_features = ["tamano", "habitaciones"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(), cat_features),
    ("num", "passthrough", num_features)
])

model = Pipeline([
    ("prep", preprocessor),
    ("reg", LinearRegression())
])

model.fit(X, y)

joblib.dump(model, "model2.pkl")
print("Modelo 2 guardado")


