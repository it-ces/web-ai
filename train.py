#trainning

import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

# Datos fake: y = 2x + 5
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([7, 9, 11, 13, 15])

model = LinearRegression()
model.fit(X, y)

# Guardar modelo
joblib.dump(model, "model.pkl")
print("Modelo guardado como model.pkl")
