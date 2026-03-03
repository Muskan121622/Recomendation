import pandas as pd
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity

def load_clustered_data():
    filepath = 'data/Mall_Customers_Clustered.csv'
    if not os.path.exists(filepath):
        print(f"File not found at {filepath}. Please run cluster.py first.")
        return None
    return pd.read_csv(filepath)

def generate_mock_products():
    """Generates mock products tailored to different customer segments."""
    products = [
        {'id': 101, 'name': 'Luxury Watch', 'target_segment': 'High Income_High Spend'},
        {'id': 102, 'name': 'Premium Handbag', 'target_segment': 'High Income_High Spend'},
        {'id': 103, 'name': 'Budget Sneakers', 'target_segment': 'Low Income_High Spend'},
        {'id': 104, 'name': 'Fast Fashion T-Shirt', 'target_segment': 'Low Income_High Spend'},
        {'id': 105, 'name': 'Investment Guide Book', 'target_segment': 'High Income_Low Spend'},
        {'id': 106, 'name': 'Home Office Desk', 'target_segment': 'High Income_Low Spend'},
        {'id': 107, 'name': 'Discount Groceries Coupon', 'target_segment': 'Low Income_Low Spend'},
        {'id': 108, 'name': 'Basic Essential Pack', 'target_segment': 'Low Income_Low Spend'},
        {'id': 109, 'name': 'Mid-range Smartphone', 'target_segment': 'Average'},
        {'id': 110, 'name': 'Streaming Subscription', 'target_segment': 'Average'},
    ]
    return pd.DataFrame(products)

def get_segment_name(row):
    """Maps income and spending to a descriptive segment name (simplified logic)."""
    income = row['Annual Income (k$)']
    spend = row['Spending Score (1-100)']
    
    if income > 70 and spend > 60:
        return 'High Income_High Spend'
    elif income > 70 and spend <= 40:
        return 'High Income_Low Spend'
    elif income < 45 and spend > 60:
        return 'Low Income_High Spend'
    elif income < 45 and spend <= 40:
        return 'Low Income_Low Spend'
    else:
        return 'Average'

def recommend_products(customer_id, df_customers, df_products):
    """Recommends products based on the customer's derived segment."""
    customer = df_customers[df_customers['CustomerID'] == customer_id]
    
    if customer.empty:
        print(f"Customer {customer_id} not found.")
        return []
    
    segment_name = get_segment_name(customer.iloc[0])
    
    print(f"Customer {customer_id} belongs to logical segment: {segment_name}")
    print(f"Cluster IDs: KMeans={customer.iloc[0]['KMeans_Cluster']} DBSCAN={customer.iloc[0]['DBSCAN_Cluster']}")
    
    recommendations = df_products[df_products['target_segment'] == segment_name]
    
    print("\nRecommended Products:")
    for _, prod in recommendations.iterrows():
        print(f"- {prod['name']} (ID: {prod['id']})")
    
    return recommendations

def main():
    df_customers = load_clustered_data()
    if df_customers is None:
        return
        
    df_products = generate_mock_products()
    
    # Test recommendations for a few randomly selected customers
    sample_customers = df_customers.sample(n=3, random_state=42)['CustomerID'].tolist()
    
    for cid in sample_customers:
        print("-" * 40)
        recommend_products(cid, df_customers, df_products)

if __name__ == "__main__":
    main()
