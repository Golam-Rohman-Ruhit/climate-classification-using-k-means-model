import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
import warnings

# Warning ignore kora (clean output er jonno)
warnings.filterwarnings('ignore')

# ---------------- 1. Data Setup ----------------
# Standardized data (4 dimensions: Temperature, Humidity, Pressure, Wind Speed)
standardized_data = np.array([
    [-0.4425, -1.3960, 0.2901, 1.6226],  # M1
    [-0.1098, -1.4110, 0.6218, 1.4183],  # M2
    [-1.2891, 1.2645, -1.5576, -0.9382],  # M3
    [0.4859, 1.2325, 0.7215, -0.9068],  # M4
    [-1.2490, -0.9889, 0.4353, 1.3241],  # M5
    [-0.9111, -1.2887, 0.3856, 1.9446],  # M6
    [-0.1900, -1.5478, 0.9980, 1.9839],  # M7
    [-0.3258, -1.4750, 0.5936, 1.7718],  # M8
    [-0.1778, -1.2614, 0.3626, 1.2141],  # M9
    [-0.5227, -0.5606, 1.0325, 0.3107],  # M10
    [-0.2736, -0.7397, -0.1062, -0.3570],  # M11
    [-1.0888, -0.5926, -1.1175, -0.4198],  # M12
    [-1.3535, 0.0116, -1.6729, -0.3020],  # M13
    [-0.0750, -1.3625, 0.5957, 1.2926],  # M14
    [-1.3361, 0.0091, -1.4588, -0.0192],  # M15
    [-0.5279, -0.8547, -0.2376, -0.0585],  # M16
    [-0.3171, -1.1824, 0.1598, 0.8685],  # M17
    [-1.2751, 0.7939, -1.6489, -0.8833],  # M18
    [0.4998, 1.1469, 0.8130, -0.9225],  # M19
    [-1.2856, 0.7418, -1.6217, -0.8361],  # M20
    [0.4998, 1.1469, 0.8130, -0.9225],  # M21
    [0.5904, 0.0999, -0.5531, -0.3570],  # M22
    [0.9405, 0.3125, -0.2575, 0.6328],  # M23
    [0.9927, 0.8104, 1.4205, -0.8754],  # M24
    [-0.1290, 1.1913, -0.4315, -0.8675],  # M25
    [-0.3049, 1.3894, -0.4924, -0.8675],  # M26
    [1.4352, 0.9301, 0.6805, -0.7890],  # M27
    [0.7768, 0.0648, -0.4380, -0.3491],  # M28
    [1.1425, 0.1076, -0.0010, 0.4836],  # M29
    [1.7940, 0.9931, 1.0269, -0.5926],  # M30
    [1.5258, 1.0230, 0.8239, -0.8754],  # M31
    [-1.1811, -0.5219, -2.5347, -0.6633],  # M32
    [1.8410, 0.9570, 1.1774, -1.0325],  # M33
    [1.8410, 0.9570, 1.1774, -1.0325]   # M34
])

# ---------------- 2. K-Means Clustering ----------------
print("Running K-Means Clustering...")
# Create K-Means model with 5 clusters
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(standardized_data)

# Get cluster labels
labels = kmeans.labels_

# Print clustering results for each vector
print("\nVector Clustering Results:")
for i, label in enumerate(labels):
    print(f"M{i + 1} -> Cluster {label + 1}")

# Count the number of vectors in each cluster
print("\nNumber of Vectors in Each Cluster:")
unique, counts = np.unique(labels, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"Cluster {cls + 1}: {count} vectors")

# ---------------- 3. Visualization (PCA) ----------------
print("\nGenerating PCA Plot...")
# Dimensionality reduction with PCA (4D -> 2D)
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(standardized_data)

# Visualize clustering results
plt.figure(figsize=(10, 8))
sns.scatterplot(x=reduced_data[:, 0], y=reduced_data[:, 1],
                hue=labels, palette="viridis", s=100,
                style=labels, markers=['o', 's', '^', 'D', 'P'])

# Add vector labels (M1-M34)
for i, (x, y) in enumerate(reduced_data):
    plt.text(x, y, f"M{i + 1}", fontsize=9, ha='right', va='bottom')

plt.title("K-Means Clustering Results (5 Clusters)", fontsize=14)
plt.xlabel("Principal Component 1", fontsize=12)
plt.ylabel("Principal Component 2", fontsize=12)
plt.legend(title='Cluster', loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("kmeans_clustering.png", dpi=300)
print("Plot saved as 'kmeans_clustering.png'")
plt.show()

# ---------------- 4. Analysis ----------------
# Analyze cluster center features (standardized values)
print("\nCluster Center Features (Standardized):")
centers = kmeans.cluster_centers_
feature_names = ["Temperature", "Humidity", "Pressure", "Wind Speed"]

for i, center in enumerate(centers):
    print(f"\nCluster {i + 1} Center:")
    print(", ".join([f"{feature_names[j]}: {center[j]:.4f}" for j in range(len(feature_names))]))

# Analyze statistical features of each cluster
print("\nCluster Feature Analysis:")
for i in range(5):
    cluster_indices = np.where(labels == i)[0]
    cluster_data = standardized_data[cluster_indices]
    print(f"\nCluster {i + 1} (contains {len(cluster_indices)} vectors):")
    for j, feature in enumerate(feature_names):
        mean_val = np.mean(cluster_data[:, j])
        std_val = np.std(cluster_data[:, j])
        print(f"  {feature}: Mean {mean_val:.2f} ± {std_val:.2f} (Std)")