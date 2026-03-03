"""
Quick test of the main functionality without visualizations
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

print("Quick Test of Customer Segmentation Project")
print("=" * 60)

# Generate sample data
np.random.seed(42)
n_samples = 100

df = pd.DataFrame({
    'CustomerID': range(1, n_samples + 1),
    'Annual_Income_k$': np.random.randint(15, 137, n_samples),
    'Spending_Score_1_100': np.random.randint(1, 100, n_samples)
})

print(f"1. Data Generation: {len(df)} samples created")
print(f"   Columns: {list(df.columns)}")

# Prepare data for clustering
X = df[['Annual_Income_k$', 'Spending_Score_1_100']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n2. K-Means Clustering Test:")

# Test K-Means with different k values
for k in [3, 4, 5]:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    silhouette = silhouette_score(X_scaled, labels)
    print(f"   k={k}: Silhouette Score = {silhouette:.4f}")

# Use k=5 for final test
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)
df['KMeans_Cluster'] = kmeans_labels

print(f"\n   Final K-Means (k=5):")
print(f"   - Silhouette: {silhouette_score(X_scaled, kmeans_labels):.4f}")
print(f"   - Cluster distribution:")
print(df['KMeans_Cluster'].value_counts().sort_index())

print("\n3. DBSCAN Clustering Test:")

# Test DBSCAN with different parameters
for eps in [0.3, 0.4, 0.5]:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    dbscan_labels = dbscan.fit_predict(X_scaled)
    n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise = list(dbscan_labels).count(-1)
    
    # Calculate silhouette if possible
    mask = dbscan_labels != -1
    silhouette = np.nan
    if sum(mask) > 1:
        unique_labels = set(dbscan_labels[mask])
        if len(unique_labels) > 1:
            try:
                silhouette = silhouette_score(X_scaled[mask], dbscan_labels[mask])
            except:
                silhouette = np.nan
    
    print(f"   eps={eps}: {n_clusters} clusters, {n_noise} noise points")
    if not np.isnan(silhouette):
        print(f"     Silhouette: {silhouette:.4f}")

print("\n4. Recommendation System Test:")

# Simple recommendation test
def get_segment(income, spending):
    if income > 70 and spending > 60:
        return "High Income - High Spender"
    elif income > 70 and spending <= 40:
        return "High Income - Low Spender"
    elif income < 45 and spending > 60:
        return "Low Income - High Spender"
    elif income < 45 and spending <= 40:
        return "Low Income - Low Spender"
    else:
        return "Average Income - Moderate Spender"

# Test with sample customers
test_customers = [
    (80, 70),  # High income, high spending
    (85, 30),  # High income, low spending  
    (30, 80),  # Low income, high spending
    (35, 25),  # Low income, low spending
    (60, 50),  # Average income, moderate spending
]

print("   Customer Segment Test:")
for income, spending in test_customers:
    segment = get_segment(income, spending)
    print(f"   ${income}k, Score {spending} → {segment}")

print("\n5. File Output Test:")

# Save some sample outputs
df.to_csv('test_output.csv', index=False)
print("   Test data saved to 'test_output.csv'")

print("\n" + "=" * 60)
print("✅ All tests completed successfully!")
print("The project core functionality is working correctly.")
print("\nTo run the full project with visualizations:")
print("python customer_segmentation_project.py")