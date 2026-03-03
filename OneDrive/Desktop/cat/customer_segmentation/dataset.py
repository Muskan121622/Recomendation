import pandas as pd
import numpy as np
import os

def get_mall_customers():
    """Generates a synthetic dataset similar to the Mall Customers dataset."""
    np.random.seed(42)
    
    n_samples = 200
    
    # CustomerID
    customer_id = range(1, n_samples + 1)
    
    # Gender
    gender = np.random.choice(['Male', 'Female'], n_samples)
    
    # Age (18 to 70)
    age = np.random.randint(18, 70, n_samples)
    
    # Annual Income (in k$) (15 to 137)
    annual_income = np.random.randint(15, 137, n_samples)
    
    # Spending Score (1-100)
    # We create some correlation to make clusters more obvious for demonstration
    # Group 1: Low Income, Low Spending (approx 20% of data)
    # Group 2: Low Income, High Spending (approx 20% of data)
    # Group 3: High Income, Low Spending (approx 20% of data)
    # Group 4: High Income, High Spending (approx 20% of data)
    # Group 5: Average Income, Average Spending (approx 20% of data)
    
    spending_score = np.zeros(n_samples)
    for i in range(n_samples):
        if annual_income[i] < 45: # Low income
            if np.random.rand() > 0.5:
                spending_score[i] = np.random.randint(1, 40) # Low spending
            else:
                spending_score[i] = np.random.randint(60, 100) # High spending
        elif annual_income[i] > 70: # High income
            if np.random.rand() > 0.5:
                spending_score[i] = np.random.randint(1, 40) # Low spending
            else:
                spending_score[i] = np.random.randint(60, 100) # High spending
        else: # Average income
            spending_score[i] = np.random.randint(40, 60) # Average spending
            
    df = pd.DataFrame({
        'CustomerID': customer_id,
        'Gender': gender,
        'Age': age,
        'Annual Income (k$)': annual_income,
        'Spending Score (1-100)': spending_score
    })
    
    os.makedirs('data', exist_ok=True)
    filepath = 'data/Mall_Customers.csv'
    df.to_csv(filepath, index=False)
    print(f"Generated dataset at {filepath}")
    return df

if __name__ == "__main__":
    get_mall_customers()
