import pandas as pd
import numpy as np

# Generador de dataset sintético
np.random.seed(42)

n_samples = 1000
data = {
    'origin': np.random.choice(['A', 'B', 'C', 'D'], size=n_samples),
    'dest': np.random.choice(['E', 'F', 'G', 'H'], size=n_samples),
    'distance_km': np.random.uniform(1, 50, size=n_samples),
    'hour': np.random.randint(0, 24, size=n_samples),
    'day_of_week': np.random.choice(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], size=n_samples),
    'is_weekend': np.random.choice([0, 1], size=n_samples),
    'line_changes': np.random.randint(0, 3, size=n_samples),
    'passenger_load': np.random.uniform(0.5, 1.5, size=n_samples),
    'traffic_index': np.random.uniform(0, 1, size=n_samples),
    'weather': np.random.choice(['sunny', 'rainy', 'cloudy'], size=n_samples),
}

df = pd.DataFrame(data)

# Variable objetivo (tiempo de viaje)
df['travel_time'] = (
    df['distance_km'] / (30 - df['traffic_index'] * 10)
) * (1 + 0.2 * df['line_changes'] + 0.1 * df['is_weekend'])

# Guardar CSV
output_path = "./data/synthetic_transit_dataset.csv"
df.to_csv(output_path, index=False)
print(f"✅ Dataset generado correctamente en {output_path}")
