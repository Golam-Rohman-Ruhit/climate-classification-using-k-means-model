import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings

# Clean output settings
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")

# ================= 1. Data Loading & Preparation =================
print("--- [Step 1] Loading Data... ---")
file_path = "2023_city_meteorology_stats.csv"  # Ensure this file is in the same folder
df = pd.read_csv(file_path)

# Select features for clustering
features = ['Temperature_(°C)', 'Relative_Humidity_(%)', 'Surface_Pressure_(hPa)', 'Wind_Speed_(m/s)']
X = df[features]

# Standardize the data (Vital for clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Data Loaded: {df.shape[0]} cities, {len(features)} features.")

# ================= 2. Innovation: Finding Optimal Clusters =================
# We use Elbow Method and Silhouette Analysis to justify the number of clusters scientifically
print("\n--- [Step 2] Innovation: Finding Optimal 'K' (Elbow & Silhouette) ---")

wcss = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Plotting the Innovation Graph 1: Elbow and Silhouette
fig, ax1 = plt.subplots(figsize=(12, 6))

# Subplot 1: Elbow Method
ax1.plot(K_range, wcss, 'bo-', markerfacecolor='red', markersize=8, linewidth=2)
ax1.set_xlabel('Number of Clusters (k)', fontsize=12)
ax1.set_ylabel('WCSS (Inertia)', color='blue', fontsize=12)
ax1.tick_params(axis='y', labelcolor='blue')
ax1.set_title('Innovation: Optimal K Analysis (Elbow Method vs Silhouette Score)', fontsize=14)

# Subplot 2: Silhouette Score (Dual Axis)
ax2 = ax1.twinx()
ax2.plot(K_range, silhouette_scores, 'go--', markerfacecolor='orange', markersize=8, linewidth=2)
ax2.set_ylabel('Silhouette Score', color='green', fontsize=12)
ax2.tick_params(axis='y', labelcolor='green')

# Draw a vertical line at k=5 (Your chosen cluster size)
plt.axvline(x=5, color='gray', linestyle=':', label='Selected k=5')
fig.tight_layout()
plt.savefig("Innovation_1_Optimal_K_Analysis.png", dpi=300)
print("✅ Saved: Innovation_1_Optimal_K_Analysis.png")
# plt.show() # Uncomment to view interactively

# ================= 3. Innovation: Feature Correlation Heatmap =================
# This explains relationships (e.g., Does high temperature mean low pressure?)
print("\n--- [Step 3] Innovation: Feature Correlation Heatmap ---")

plt.figure(figsize=(8, 6))
corr_matrix = pd.DataFrame(X_scaled, columns=['Temp', 'Humidity', 'Pressure', 'Wind']).corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Feature Correlation Matrix (Climate Factors)', fontsize=14)
plt.tight_layout()
plt.savefig("Innovation_2_Feature_Correlation.png", dpi=300)
print("✅ Saved: Innovation_2_Feature_Correlation.png")


# ================= 4. Innovation: Advanced Soft Clustering (GMM) =================
# Unlike K-Means (Hard Clustering), GMM gives probabilities (Soft Clustering)
print("\n--- [Step 4] Innovation: Gaussian Mixture Model (GMM) ---")

# Apply GMM
gmm = GaussianMixture(n_components=5, random_state=42)
gmm_labels = gmm.fit_predict(X_scaled)
probabilities = gmm.predict_proba(X_scaled)

# Add results to dataframe
df['GMM_Cluster'] = gmm_labels
df['Max_Probability'] = probabilities.max(axis=1)  # Confidence of the model

# --- Visualization of GMM using PCA ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=gmm_labels, cmap='viridis', s=100, alpha=0.8, edgecolors='k')
plt.title('GMM Soft Clustering Results (PCA Projection)', fontsize=14)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster ID')

# Annotate city names
for i, txt in enumerate(df['City_Name']):
    plt.annotate(txt, (X_pca[i, 0], X_pca[i, 1]), fontsize=8, alpha=0.7)

plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig("Innovation_3_GMM_Clustering.png", dpi=300)
print("✅ Saved: Innovation_3_GMM_Clustering.png")

# ================= 5. Statistical Summary for Report =================
print("\n" + "="*40)
print("   INNOVATION ANALYSIS REPORT SUMMARY   ")
print("="*40)

# Optimal K Insight
best_k_silhouette = K_range[np.argmax(silhouette_scores)]
print(f"1. Optimal K Suggestion: The Silhouette Score peaks at k={best_k_silhouette}.")
print(f"   (You used k=5, which has a score of {silhouette_scores[3]:.3f}. This is acceptable for regional division.)")

# GMM Insight
print("\n2. GMM vs K-Means:")
print("   GMM allows 'soft clustering'. Some cities might be borderline.")
print("   Cities with low classification confidence (Probability < 0.70):")
uncertain_cities = df[df['Max_Probability'] < 0.70][['City_Name', 'GMM_Cluster', 'Max_Probability']]
if not uncertain_cities.empty:
    print(uncertain_cities)
else:
    print("   All cities were classified with high confidence.")

# Correlation Insight
high_corr = corr_matrix.unstack().sort_values(ascending=False)
print("\n3. Key Correlations:")
print("   Check the heatmap. Usually, Temperature and Pressure have a strong negative correlation.")

print("\n" + "="*40)
print("Execution Complete. Innovation files ready for report.")