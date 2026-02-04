import numpy as np
import xarray as xr
import pandas as pd
from typing import Dict, List
import warnings
import os

warnings.filterwarnings('ignore')  # Ignore irrelevant warnings

# ===================== 1. Configuration Parameters =====================
# Tomar file jodi onno folder-e thake, path change koro.
# Ami relative path diyechi jate script je folder-e ache, sekhane .nc file thakle kaj kore.
NC_FILE_PATH = "2023.nc"
OUTPUT_TABLE_PATH = "2023_city_meteorology_stats.csv"

# Jodi absolute path use korte chao, nicher line-gulo uncomment koro:
# NC_FILE_PATH = r"C:\Xia\Train\2023.nc"
# OUTPUT_TABLE_PATH = r"C:\Xia\Train\2023_city_meteorology_stats.csv"

# Latitude and longitude of 34 provincial capitals in China (English names)
CITY_COORDS = {
    "Beijing": (39.9, 116.4),
    "Tianjin": (39.1, 117.2),
    "Shanghai": (31.2, 121.4),
    "Chongqing": (29.5, 106.5),
    "Harbin": (45.8, 126.6),
    "Changchun": (43.9, 125.3),
    "Shenyang": (41.8, 123.4),
    "Hohhot": (40.8, 111.7),
    "Shijiazhuang": (38.0, 114.5),
    "Urumqi": (43.8, 87.6),
    "Lanzhou": (36.1, 103.8),
    "Xining": (36.6, 101.8),
    "Xi'an": (34.3, 108.9),
    "Yinchuan": (38.4, 106.2),
    "Zhengzhou": (34.7, 113.6),
    "Jinan": (36.6, 117.0),
    "Taiyuan": (37.8, 112.5),
    "Hefei": (31.8, 117.2),
    "Wuhan": (30.5, 114.3),
    "Nanjing": (32.0, 118.7),
    "Chengdu": (30.6, 104.0),
    "Guiyang": (26.6, 106.6),
    "Kunming": (25.0, 102.7),
    "Hangzhou": (30.2, 120.1),
    "Changsha": (28.2, 112.9),
    "Nanchang": (28.6, 115.8),
    "Guangzhou": (23.1, 113.2),
    "Fuzhou": (26.1, 119.3),
    "Taipei": (25.0, 121.5),
    "Haikou": (20.0, 110.2),
    "Nanning": (22.8, 108.3),
    "Lhasa": (29.6, 91.1),
    "Hong Kong": (22.3, 114.1),
    "Macao": (22.2, 113.5)
}


# ===================== 2. Core Calculation Functions =====================
def calculate_relative_humidity(temp_c, dewpoint_c):
    """
    Calculate Relative Humidity (RH) using Magnus-Tetens formula
    """
    a = 17.625  # Magnus formula constant
    b = 243.04  # Magnus formula constant (°C)

    # Handle missing/abnormal values
    temp_c = np.where(np.isnan(temp_c), np.nan, temp_c)
    dewpoint_c = np.where(np.isnan(dewpoint_c), np.nan, dewpoint_c)

    # Calculate actual vapor pressure and saturation vapor pressure
    e = np.exp((a * dewpoint_c) / (b + dewpoint_c))
    es = np.exp((a * temp_c) / (b + temp_c))

    # Calculate RH and limit range
    with np.errstate(divide='ignore', invalid='ignore'):
        rh = 100 * (e / es)

    rh = np.clip(rh, 0, 100)
    rh = np.where(np.isnan(rh), 0, rh)  # Fill NaN with 0
    return rh


# ===================== 3. Main Data Processing Function =====================
def process_city_meteorology_data(nc_file: str, city_coords: Dict[str, tuple]) -> pd.DataFrame:
    """
    Main processing function to read NC data and extract city stats.
    """
    # Check if file exists
    if not os.path.exists(nc_file):
        raise FileNotFoundError(f"File not found: {nc_file}. Please check the path.")

    # 1. Read NetCDF data
    print(f"Reading NC file: {nc_file}...")
    ds = xr.open_dataset(nc_file)

    # Check required variables
    required_vars = ["t2m", "d2m", "sp", "si10"]
    missing_vars = [v for v in required_vars if v not in ds.variables]
    if missing_vars:
        raise ValueError(f"NC file missing required variables: {missing_vars}")

    stats_list = []

    # 3. Iterate through each city
    print("Processing city data...")
    for city_name, (lat, lon) in city_coords.items():
        try:
            # 3.1 Match nearest grid point
            city_ds = ds.sel(latitude=lat, longitude=lon, method="nearest")

            # Get actual coordinates
            actual_lat = float(city_ds.latitude.values)
            actual_lon = float(city_ds.longitude.values)

            # 3.2 Unit conversion
            temp_c = city_ds["t2m"] - 273.15  # Kelvin to Celsius
            dewpoint_c = city_ds["d2m"] - 273.15  # Kelvin to Celsius
            pressure_hpa = city_ds["sp"] / 100  # Pa to hPa
            wind_speed = city_ds["si10"]  # m/s

            # 3.3 Calculate relative humidity
            rh = calculate_relative_humidity(temp_c.values, dewpoint_c.values)

            # Note: We take the mean of the calculated RH series, not RH of the mean temp
            rh_mean = np.mean(rh)

            # 3.4 Time-series statistics (mean)
            stats = {
                "City_Name": city_name,
                "Target_Latitude_(°N)": lat,
                "Target_Longitude_(°E)": lon,
                "Matched_Latitude_(°N)": round(actual_lat, 2),
                "Matched_Longitude_(°E)": round(actual_lon, 2),
                "Temperature_(°C)": round(float(temp_c.mean().values), 2),
                "Relative_Humidity_(%)": round(float(rh_mean), 2),
                "Surface_Pressure_(hPa)": round(float(pressure_hpa.mean().values), 2),
                "Wind_Speed_(m/s)": round(float(wind_speed.mean().values), 2),
            }

            stats_list.append(stats)
            print(f"Processed: {city_name}")

        except Exception as e:
            print(f"⚠️ Error processing {city_name}: {str(e)}")
            stats_list.append({
                "City_Name": city_name,
                "Target_Latitude_(°N)": lat,
                "Target_Longitude_(°E)": lon,
                "Temperature_(°C)": np.nan
            })

    # 4. Convert to DataFrame and return
    stats_df = pd.DataFrame(stats_list)
    ds.close()
    return stats_df


# ===================== 4. Execute Main Process =====================
if __name__ == "__main__":
    try:
        # Process data
        meteorology_stats = process_city_meteorology_data(NC_FILE_PATH, CITY_COORDS)

        # Save statistics to CSV
        meteorology_stats.to_csv(OUTPUT_TABLE_PATH, index=False, encoding="utf-8-sig")
        print(f"\n✅ Statistics saved to: {OUTPUT_TABLE_PATH}")

        # Preview results
        print("\n📊 Statistics Preview (First 5 Rows):")
        print(meteorology_stats.head())

        # National Summary
        print("\n📈 National Meteorological Summary (2023):")
        valid_cities = meteorology_stats.dropna(subset=['Temperature_(°C)'])
        print(f"Valid processed cities: {len(valid_cities)} / {len(CITY_COORDS)}")

        if not valid_cities.empty:
            print(f"Avg Temperature: {valid_cities['Temperature_(°C)'].mean():.2f} °C")
            print(f"Avg Humidity: {valid_cities['Relative_Humidity_(%)'].mean():.2f} %")
            print(f"Avg Pressure: {valid_cities['Surface_Pressure_(hPa)'].mean():.2f} hPa")
            print(f"Avg Wind Speed: {valid_cities['Wind_Speed_(m/s)'].mean():.2f} m/s")

    except Exception as e:
        print(f"\n❌ Program execution error: {str(e)}")