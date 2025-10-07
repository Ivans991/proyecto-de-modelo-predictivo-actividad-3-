# src/evaluate_model.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1️⃣ Cargar los resultados de predicción
results_path = '../outputs/predictions_test.csv'
df = pd.read_csv(results_path)

print("✅ Archivo cargado correctamente desde:", results_path)
print(df.head())

# 2️⃣ Calcular métricas de evaluación
mae = mean_absolute_error(df['travel_time'], df['predicted_travel_time'])
mse = mean_squared_error(df['travel_time'], df['predicted_travel_time'])
r2 = r2_score(df['travel_time'], df['predicted_travel_time'])

print("\n📊 MÉTRICAS DE EVALUACIÓN:")
print(f"MAE (Error absoluto medio): {mae:.3f}")
print(f"MSE (Error cuadrático medio): {mse:.3f}")
print(f"R² (Coeficiente de determinación): {r2:.3f}")

# 3️⃣ Graficar valores reales vs predichos
plt.figure(figsize=(8,6))
plt.scatter(df['travel_time'], df['predicted_travel_time'], color='blue', alpha=0.7)
plt.plot([df['travel_time'].min(), df['travel_time'].max()],
         [df['travel_time'].min(), df['travel_time'].max()],
         color='red', linestyle='--', label='Ideal (y=x)')

plt.xlabel('Tiempo real de viaje')
plt.ylabel('Tiempo predicho')
plt.title('Comparación: Valores reales vs Predichos')
plt.legend()
plt.grid(True)
plt.show()
