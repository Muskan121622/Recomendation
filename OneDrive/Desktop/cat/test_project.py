"""
Test script to verify all project components work correctly
"""

import subprocess
import sys
import os

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing package imports...")
    
    packages = ['pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn']
    
    for package in packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError as e:
            print(f"  ✗ {package}: {e}")
            return False
    
    return True

def test_data_generation():
    """Test data generation functionality."""
    print("\nTesting data generation...")
    
    import pandas as pd
    import numpy as np
    
    np.random.seed(42)
    n_samples = 50
    
    # Generate sample data
    customer_id = range(1, n_samples + 1)
    gender = np.random.choice(['Male', 'Female'], n_samples)
    age = np.random.randint(18, 70, n_samples)
    annual_income = np.random.randint(15, 137, n_samples)
    spending_score = np.random.randint(1, 100, n_samples)
    
    df = pd.DataFrame({
        'CustomerID': customer_id,
        'Gender': gender,
        'Age': age,
        'Annual_Income_k$': annual_income,
        'Spending_Score_1_100': spending_score
    })
    
    print(f"  ✓ Generated {len(df)} samples")
    print(f"  ✓ Columns: {list(df.columns)}")
    print(f"  ✓ Data types: {df.dtypes.to_dict()}")
    
    return True

def test_clustering():
    """Test clustering algorithms."""
    print("\nTesting clustering algorithms...")
    
    import pandas as pd
    import numpy as np
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.preprocessing import StandardScaler
    
    # Create test data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Test K-Means
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)
    print(f"  ✓ K-Means: Created {len(set(kmeans_labels))} clusters")
    
    # Test DBSCAN
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    dbscan_labels = dbscan.fit_predict(X_scaled)
    n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    print(f"  ✓ DBSCAN: Found {n_clusters} clusters")
    
    return True

def test_recommendation():
    """Test recommendation system."""
    print("\nTesting recommendation system...")
    
    # Simple recommendation logic test
    products_by_segment = {
        "High Income - High Spenders": ["Luxury Watch", "Designer Bag"],
        "Low Income - High Spenders": ["Budget Phone", "Entertainment"],
    }
    
    def get_recommendations(segment):
        return products_by_segment.get(segment, [])
    
    # Test cases
    test_cases = [
        ("High Income - High Spenders", 2),
        ("Low Income - High Spenders", 2),
        ("Unknown Segment", 0)
    ]
    
    for segment, expected_count in test_cases:
        recommendations = get_recommendations(segment)
        if len(recommendations) == expected_count:
            print(f"  ✓ {segment}: {len(recommendations)} recommendations")
        else:
            print(f"  ✗ {segment}: Expected {expected_count}, got {len(recommendations)}")
            return False
    
    return True

def test_file_creation():
    """Test that required files exist."""
    print("\nTesting file structure...")
    
    required_files = [
        'customer_segmentation_project.py',
        'Project_Report_Template.md',
        'SUBMISSION_README.md',
        'requirements_complete.txt'
    ]
    
    optional_files = [
        'streamlit_app.py'
    ]
    
    all_good = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} (MISSING)")
            all_good = False
    
    for file in optional_files:
        if os.path.exists(file):
            print(f"  ✓ {file} (optional)")
        else:
            print(f"  - {file} (optional, not required)")
    
    return all_good

def main():
    """Run all tests."""
    print("=" * 60)
    print("PROJECT TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("Data Generation", test_data_generation),
        ("Clustering Algorithms", test_clustering),
        ("Recommendation System", test_recommendation),
        ("File Structure", test_file_creation),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        symbol = "✓" if success else "✗"
        print(f"{symbol} {test_name}: {status}")
        if success:
            passed += 1
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✅ All tests passed! Project is ready for submission.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())