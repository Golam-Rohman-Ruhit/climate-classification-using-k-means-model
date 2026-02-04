import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# -------------------------- 1. Core Configuration: Cluster-Province-Color Mapping --------------------------
# Cluster grouping (City -> Province -> Cluster)
# Note: Province names use Chinese to match GeoJSON data from Aliyun
cluster_provinces = {
    'Cluster 1': ['Shanghai Municipality', 'Qinghai Province', 'Shaanxi Province', 'Henan Province',
                  'Anhui Province', 'Jiangsu Province', 'Tibet Autonomous Region'],
    'Cluster 2': ['Chongqing Municipality', 'Hubei Province', 'Sichuan Province',
                  'Hunan Province', 'Jiangxi Province'],
    'Cluster 3': ['Beijing Municipality', 'Tianjin Municipality', 'Heilongjiang Province',
                  'Jilin Province', 'Liaoning Province', 'Inner Mongolia Autonomous Region',
                  'Hebei Province', 'Xinjiang Uygur Autonomous Region', 'Ningxia Hui Autonomous Region',
                  'Shanxi Province'],
    'Cluster 4': ['Gansu Province', 'Shandong Province', 'Guizhou Province', 'Yunnan Province',
                  'Fujian Province', 'Taiwan Province'],
    'Cluster 5': ['Zhejiang Province', 'Guangdong Province', 'Hainan Province',
                  'Guangxi Zhuang Autonomous Region', 'Hong Kong Special Administrative Region',
                  'Macao Special Administrative Region']
}

# Chinese province names (for matching GeoJSON data)
# Mapping: English province name -> Chinese province name
eng_to_chn_province = {
    'Shanghai Municipality': '上海市',
    'Qinghai Province': '青海省',
    'Shaanxi Province': '陕西省',
    'Henan Province': '河南省',
    'Anhui Province': '安徽省',
    'Jiangsu Province': '江苏省',
    'Tibet Autonomous Region': '西藏自治区',
    'Chongqing Municipality': '重庆市',
    'Hubei Province': '湖北省',
    'Sichuan Province': '四川省',
    'Hunan Province': '湖南省',
    'Jiangxi Province': '江西省',
    'Beijing Municipality': '北京市',
    'Tianjin Municipality': '天津市',
    'Heilongjiang Province': '黑龙江省',
    'Jilin Province': '吉林省',
    'Liaoning Province': '辽宁省',
    'Inner Mongolia Autonomous Region': '内蒙古自治区',
    'Hebei Province': '河北省',
    'Xinjiang Uygur Autonomous Region': '新疆维吾尔自治区',
    'Ningxia Hui Autonomous Region': '宁夏回族自治区',
    'Shanxi Province': '山西省',
    'Gansu Province': '甘肃省',
    'Shandong Province': '山东省',
    'Guizhou Province': '贵州省',
    'Yunnan Province': '云南省',
    'Fujian Province': '福建省',
    'Taiwan Province': '台湾省',
    'Zhejiang Province': '浙江省',
    'Guangdong Province': '广东省',
    'Hainan Province': '海南省',
    'Guangxi Zhuang Autonomous Region': '广西壮族自治区',
    'Hong Kong Special Administrative Region': '香港特别行政区',
    'Macao Special Administrative Region': '澳门特别行政区'
}

# Soft color palette for clusters
color_codes = {
    'Cluster 1': '#FF7F50',  # Coral
    'Cluster 2': '#87CEFA',  # Light Sky Blue
    'Cluster 3': '#FFFACD',  # Lemon Chiffon
    'Cluster 4': '#98FB98',  # Pale Green
    'Cluster 5': '#DDA0DD'   # Plum
}

# -------------------------- 2. Read and Preprocess Map Data --------------------------
print("Loading China Map Data...")
# Read China provincial boundary data (Aliyun open source)
url = 'https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json'

try:
    china = gpd.read_file(url, encoding='utf-8')
except Exception as e:
    print(f"Error loading map data: {e}")
    print("Please check your internet connection.")
    exit()

# Filter valid geometric data + reset index (resolve coordinate anomalies)
china = china[china.geometry.notna()].reset_index(drop=True)

# Manually set map bounds (fix China region, avoid aspect ratio errors)
china_total_bounds = china.total_bounds  # [minx, miny, maxx, maxy]
x_min, y_min, x_max, y_max = china_total_bounds

# -------------------------- 3. Plot Clustered Map --------------------------
print("Generating Visualization...")
# Create canvas with fixed size
fig, ax = plt.subplots(figsize=(18, 14))

# Plot provinces by cluster (skip empty groups)
for cluster, eng_provinces in cluster_provinces.items():
    # Convert English province names to Chinese (match GeoJSON)
    chn_provinces = [eng_to_chn_province[eng] for eng in eng_provinces if eng in eng_to_chn_province]

    # Filter valid provinces (avoid empty GeoDataFrame)
    valid_provinces = [p for p in chn_provinces if p in china['name'].values]
    if not valid_provinces:
        print(f"Warning: No valid provinces found for {cluster}")
        continue

    # Plot provinces with error handling
    try:
        china[china['name'].isin(valid_provinces)].plot(
            ax=ax,
            color=color_codes[cluster],
            edgecolor='#333333',  # Dark gray border
            linewidth=0.8,
            label=cluster
        )
    except Exception as e:
        print(f"Error plotting {cluster}: {str(e)}")
        continue

# -------------------------- 4. Force Set Map Parameters (Core Fix) --------------------------
# Fix aspect ratio error by manual setting
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect('equal', adjustable='box')  # Replace dynamic aspect with fixed equal ratio

# -------------------------- 5. Styling and Output --------------------------
# Style settings
ax.axis('off')  # Hide coordinate axes
plt.tight_layout()

# Save high-resolution image
output_file = 'china_cluster_map.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Map saved successfully as '{output_file}'")

# Show map
plt.show()