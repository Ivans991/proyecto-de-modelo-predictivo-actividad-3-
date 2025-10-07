import pandas as pd
import joblib

# 1️⃣ Cargar el modelo entrenado
model_path = '../outputs/transit_model.pkl'
model = joblib.load(model_path)
print("✅ Modelo cargado correctamente desde:", model_path)

# 2️⃣ Cargar el dataset de prueba
data_path = '../data/synthetic_transit_dataset.csv'
df = pd.read_csv(data_path)

# Tomamos una pequeña muestra de 10 registros para predecir
test_data = df.sample(10, random_state=42)

# 3️⃣ Separar variables predictoras (X)
X_test = test_data[['origin', 'dest', 'distance_km', 'hour', 'day_of_week', 'is_weekend',
                    'line_changes', 'passenger_load', 'traffic_index', 'weather']]

# 4️⃣ Realizar predicciones
predictions = model.predict(X_test)

# 5️⃣ Guardar resultados en CSV
results = test_data.copy()
results['predicted_travel_time'] = predictions

output_path = '../outputs/predictions_test.csv'
results.to_csv(output_path, index=False)
new_data = pd.read_csv("../data/new_data.csv")


print("\n📊 Predicciones generadas correctamente:")
print(results[['origin', 'dest', 'travel_time', 'predicted_travel_time']])

print(f"\n💾 Archivo guardado en: {output_path}")

# ===========================
# 🔮 PREDICCIÓN CON NUEVOS DATOS
# ===========================

import pandas as pd
import joblib

# Ruta del modelo entrenado
model_path = "../outputs/transit_model.pkl"

# Cargar el modelo
model = joblib.load(model_path)
print(f"✅ Modelo cargado correctamente desde: {model_path}")

# Cargar los nuevos datos
new_data = pd.read_csv("../data/new_data.csv")
print(f"✅ Nuevos datos cargados desde: ../data/new_data.csv")

# Generar predicciones
predictions = model.predict(new_data)
new_data["predicted_travel_time"] = predictions

# Mostrar los primeros resultados
print("\n📊 Predicciones sobre nuevos datos:")
print(new_data[["origin", "dest", "predicted_travel_time"]].head())

# Guardar resultados
output_path = "../outputs/new_predictions.csv"
new_data.to_csv(output_path, index=False)
print(f"\n💾 Predicciones guardadas en: {output_path}")

# --- NUEVA SECCIÓN: PREDICCIÓN CON NUEVOS DATOS ---
print("\n🔮 Cargando nuevos datos desde ../data/new_data.csv...")
new_data = pd.read_csv("../data/new_data.csv")

# Realizamos predicciones sobre los nuevos datos
new_predictions = model.predict(new_data)

# Guardamos los resultados
new_data["predicted_travel_time"] = new_predictions
new_data.to_csv("../outputs/new_predictions.csv", index=False)

print("✅ Predicciones para nuevos datos generadas correctamente y guardadas en ../outputs/new_predictions.csv")
print(new_data.head())
