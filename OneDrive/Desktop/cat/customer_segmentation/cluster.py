import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from dataset import get_mall_customers
import os

def load_data():
    filepath = 'data/Mall_Customers.csv'
    if not os.path.exists(filepath):
        print("Dataset not found, generating...")
        return get_mall_customers()
    return pd.read_csv(filepath)

def perform_kmeans(data_scaled, features, n_clusters=5):
    print(f"Performing K-Means with {n_clusters} clusters...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(data_scaled)
    return clusters, kmeans

def perform_dbscan(data_scaled):
    print("Performing DBSCAN...")
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    clusters = dbscan.fit_predict(data_scaled)
    return clusters, dbscan

def visualize_clusters_2d(df, x_col, y_col, cluster_col, title):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x=x_col, y=y_col, hue=cluster_col, palette='viridis', s=100)
    plt.title(title)
    plt.show()

def main():
    df = load_data()
    
    # We use Annual Income and Spending Score for 2D clustering visualization
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    
    # Standardize the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means
    kmeans_clusters, kmeans_model = perform_kmeans(X_scaled, X, n_clusters=5)
    df['KMeans_Cluster'] = kmeans_clusters
    print("\nK-Means Cluster Counts:")
    print(df['KMeans_Cluster'].value_counts())
    
    visualize_clusters_2d(df, 'Annual Income (k$)', 'Spending Score (1-100)', 'KMeans_Cluster', 'K-Means Clustering of Mall Customers')
    
    # DBSCAN
    dbscan_clusters, dbscan_model = perform_dbscan(X_scaled)
    df['DBSCAN_Cluster'] = dbscan_clusters
    print("\nDBSCAN Cluster Counts (-1 is noise):")
    print(df['DBSCAN_Cluster'].value_counts())
    
    visualize_clusters_2d(df, 'Annual Income (k$)', 'Spending Score (1-100)', 'DBSCAN_Cluster', 'DBSCAN Clustering of Mall Customers')
    
    # Save the clustered data
    df.to_csv('data/Mall_Customers_Clustered.csv', index=False)
    print("Clustered data saved to data/Mall_Customers_Clustered.csv")

if __name__ == "__main__":
    main()
