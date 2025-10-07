
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1️⃣ Cargar el dataset
df = pd.read_csv('./data/synthetic_transit_dataset.csv')

print("✅ Dataset cargado correctamente")
print(df.head())

# 2️⃣ Separar variables predictoras (X) y variable objetivo (y)
X = df[['origin', 'dest', 'distance_km', 'hour', 'day_of_week', 'is_weekend',
        'line_changes', 'passenger_load', 'traffic_index', 'weather']]
y = df['travel_time']

# 3️⃣ Dividir el dataset en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4️⃣ Preprocesamiento de datos
cat_cols = ['origin', 'dest', 'weather', 'day_of_week']
num_cols = ['distance_km', 'hour', 'is_weekend', 'line_changes', 'passenger_load', 'traffic_index']


preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

# 5️⃣ Crear y entrenar el modelo
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

print("\n🚀 Entrenando el modelo...")
model.fit(X_train, y_train)

# 6️⃣ Evaluar el modelo
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Resultados del modelo:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.2f}")

# 7️⃣ Guardar el modelo entrenado
joblib.dump(model, './outputs/transit_model.pkl')
print("\n✅ Modelo guardado correctamente en './outputs/transit_model.pkl'")

# 8️⃣ Evaluar el modelo
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 RESULTADOS DEL MODELO:")
print(f"MAE (Error absoluto medio): {mae:.2f}")
print(f"MSE (Error cuadrático medio): {mse:.2f}")
print(f"R² (Coeficiente de determinación): {r2:.2f}")

# 9️⃣ Guardar el modelo entrenado
joblib.dump(model, './outputs/transit_model.pkl')
print("\n💾 Modelo guardado en ./outputs/transit_model.pkl")

