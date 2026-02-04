import numpy as np

# Define all vectors (34 groups of 4-dimensional meteorological data: Temperature, Humidity, Pressure, Wind Speed)
vectors = [
    [8.73, 31.88, 836.67, 4.41],  # M1
    [10.64, 31.59, 863.28, 4.15],  # M2
    [3.87, 83.44, 688.44, 1.15],  # M3
    [14.06, 82.82, 871.28, 1.19],  # M4
    [4.1, 39.77, 848.32, 4.03],  # M5
    [6.04, 33.96, 844.33, 4.82],  # M6
    [10.18, 28.94, 893.46, 4.87],  # M7
    [9.4, 30.35, 861.02, 4.6],  # M8
    [10.25, 34.49, 842.49, 3.89],  # M9
    [8.27, 48.07, 896.23, 2.74],  # M10
    [9.7, 44.6, 804.88, 1.89],  # M11
    [5.02, 47.45, 723.75, 1.81],  # M12
    [3.5, 59.16, 679.19, 1.96],  # M13
    [10.84, 32.53, 861.19, 3.99],  # M14
    [3.6, 59.11, 696.37, 2.32],  # M15
    [8.24, 42.37, 794.34, 2.27],  # M16
    [9.45, 36.02, 826.22, 3.45],  # M17
    [3.95, 74.32, 681.12, 1.22],  # M18
    [14.14, 81.16, 878.62, 1.17],  # M19
    [3.89, 73.31, 683.3, 1.28],  # M20
    [14.14, 81.16, 878.62, 1.17],  # M21
    [14.66, 60.87, 769.03, 1.89],  # M22
    [16.67, 64.99, 792.74, 3.15],  # M23
    [16.97, 74.64, 927.35, 1.23],  # M24
    [10.53, 82.02, 778.78, 1.24],  # M25
    [9.52, 85.86, 773.9, 1.24],  # M26
    [19.51, 76.96, 867.99, 1.34],  # M27
    [15.73, 60.19, 778.26, 1.9],  # M28
    [17.83, 61.02, 813.32, 2.96],  # M29
    [21.57, 78.18, 895.78, 1.59],  # M30
    [20.03, 78.76, 879.49, 1.23],  # M31
    [4.49, 48.82, 610.06, 1.5],  # M32
    [21.84, 77.48, 907.85, 1.03],  # M33
    [21.84, 77.48, 907.85, 1.03]  # M34
]

# Convert list to NumPy array
data = np.array(vectors)

# Perform Z-score standardization for each column (mean=0, std=1)
standardized_data = np.zeros_like(data, dtype=float)

for col in range(data.shape[1]):
    column = data[:, col]
    mean = np.mean(column)
    std = np.std(column)

    # Avoid division by zero if standard deviation is 0
    if std == 0:
        standardized_data[:, col] = 0.0
    else:
        standardized_data[:, col] = (column - mean) / std

# Print standardized results (4 decimal places)
print("Standardized Vectors:")
for i, vector in enumerate(standardized_data):
    print(f"M{i + 1} = [{', '.join([f'{val:.4f}' for val in vector])}]")

# Print statistical information of original data for each column
print("\nStatistical Information of Original Data:")
# Column names for 4-dimensional meteorological data
columns = ["Temperature (°C)", "Humidity (%)", "Pressure (hPa)", "Wind Speed (m/s)"]

for i, col_name in enumerate(columns):
    col_data = data[:, i]
    print(f"{col_name}:")
    print(f"  Minimum: {np.min(col_data):.2f}, Maximum: {np.max(col_data):.2f}")
    print(f"  Mean: {np.mean(col_data):.2f}, Standard Deviation: {np.std(col_data):.2f}")