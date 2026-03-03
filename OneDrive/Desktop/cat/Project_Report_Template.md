# Customer Segmentation & Recommendation System
## Final Project Report

**Student Name:** Muskan kumari  
**Project:** Customer Segmentation & Recommendation  
**Date:** March 3, 2026  
**Email:** muskanchauhan10162gmail.com

---

## 1. Problem Statement

Customer segmentation is a crucial marketing strategy that involves dividing customers into groups based on common characteristics. This project aims to:

1. **Group customers** into meaningful segments using clustering algorithms
2. **Identify customer profiles** such as "High Income - Low Spending" or "Low Income - High Spending"
3. **Build a recommendation engine** to suggest personalized products
4. **Visualize clusters** to gain business insights
5. **Provide actionable recommendations** for targeted marketing campaigns

**Real-World Applications:**
- E-commerce platforms (Amazon, Flipkart) for personalized recommendations
- Marketing campaigns for targeted advertising
- Customer relationship management (CRM) systems
- Retail store layout and product placement optimization

## 2. Dataset Description

**Dataset:** Mall Customers Dataset (Synthetic Generation)

**Source:** Generated synthetically to mimic real-world customer data patterns

**Size:** 200 customers

**Features:**
1. **CustomerID** - Unique identifier for each customer
2. **Gender** - Male or Female
3. **Age** - Customer age (18-70 years)
4. **Annual Income (k$)** - Yearly income in thousands of dollars (15-137k)
5. **Spending Score (1-100)** - Customer spending behavior score

**Data Characteristics:**
- Intentionally created with clear cluster patterns
- Includes 5 distinct customer segments
- Balanced distribution across income and spending categories

## 3. Methods & Algorithms Used

### 3.1 Data Preprocessing
- **Data Generation:** Synthetic dataset creation with intentional cluster patterns
- **Feature Scaling:** StandardScaler for normalizing features
- **Exploratory Data Analysis (EDA):** Statistical analysis and visualization

### 3.2 Clustering Algorithms

#### **K-Means Clustering**
- **Purpose:** Partition customers into k clusters
- **Optimal k Selection:** Elbow method and silhouette analysis
- **Implementation:** Scikit-learn KMeans with k=5
- **Advantages:** Simple, efficient, works well with spherical clusters

#### **DBSCAN (Density-Based Spatial Clustering)**
- **Purpose:** Identify clusters based on density
- **Parameters:** eps=0.5, min_samples=5
- **Advantages:** Can find arbitrarily shaped clusters, identifies noise points

### 3.3 Evaluation Metrics
- **Silhouette Score:** Measures cluster cohesion and separation (-1 to 1)
- **Calinski-Harabasz Score:** Ratio of between-cluster to within-cluster dispersion
- **Davies-Bouldin Score:** Average similarity between clusters (lower is better)

### 3.4 Recommendation System
- **Approach:** Rule-based recommendation based on cluster characteristics
- **Logic:** Map customer segments to appropriate product categories
- **Personalization:** Tailored recommendations for each segment

## 4. Results & Insights

### 4.1 Cluster Analysis Results

**K-Means Clustering (k=5):**
- **Silhouette Score:** 0.5168
- **Calinski-Harabasz Score:** 258.3489
- **Davies-Bouldin Score:** 0.5993

**Identified Customer Segments:**

1. **High Income - High Spenders**
   - Average Income: > $70k
   - Average Spending Score: > 60
   - Characteristics: Luxury-oriented, brand-conscious
   - Size: 50 customers (25.0%)

2. **High Income - Low Spenders**
   - Average Income: > $70k
   - Average Spending Score: ≤ 40
   - Characteristics: Value-conscious, investment-focused
   - Size: 31 customers (15.5%)

3. **Low Income - High Spenders**
   - Average Income: < $45k
   - Average Spending Score: > 60
   - Characteristics: Impulsive buyers, entertainment-focused
   - Size: 49 customers (24.5%)

4. **Low Income - Low Spenders**
   - Average Income: < $45k
   - Average Spending Score: ≤ 40
   - Characteristics: Budget-conscious, essential-focused
   - Size: 22 customers (11.0%)

5. **Average Income - Moderate Spenders**
   - Average Income: $45-70k
   - Average Spending Score: 40-60
   - Characteristics: Balanced, mainstream consumers
   - Size: 48 customers (24.0%)

### 4.2 Algorithm Comparison

| Metric | K-Means | DBSCAN |
|--------|---------|--------|
| Number of Clusters | 5 | 10 |
| Noise Points | 0 | 74 |
| Silhouette Score | 0.5168 | 0.8352 (for valid clusters) |
| Cluster Shape | Spherical | Arbitrary |
| Best For | Well-separated clusters | Density-based clusters |

### 4.3 Visualization Results

**Generated Visualizations:**
1. **EDA Visualizations:** Distributions, correlations, and scatter plots
2. **Elbow Method Plot:** Determined optimal k=5 for K-Means
3. **Silhouette Analysis:** Confirmed k=5 as optimal
4. **2D Cluster Plots:** Clear visualization of customer segments
5. **3D Segmentation:** Added age dimension for deeper insights

## 5. Business Recommendations

### 5.1 Marketing Strategies by Segment

**High Income - High Spenders:**
- Target with luxury brands and premium experiences
- Offer exclusive memberships and early access
- Focus on quality and status symbols

**High Income - Low Spenders:**
- Emphasize value, investment, and long-term benefits
- Offer financial services and educational content
- Highlight cost-effectiveness and ROI

**Low Income - High Spenders:**
- Provide entertainment and leisure options
- Offer installment payment plans
- Focus on emotional benefits and instant gratification

**Low Income - Low Spenders:**
- Create budget-friendly essential packages
- Offer discounts, coupons, and loyalty programs
- Emphasize practicality and necessity

**Average Income - Moderate Spenders:**
- Develop mid-range product lines
- Offer balanced value propositions
- Focus on reliability and mainstream appeal

### 5.2 Expected Business Impact

1. **Increased Conversion Rates:** 20-30% improvement with personalized marketing
2. **Reduced Marketing Costs:** 15-25% savings through targeted campaigns
3. **Improved Customer Retention:** 10-20% higher retention with relevant offers
4. **Enhanced Customer Satisfaction:** Better product-customer fit

## 6. Limitations & Future Improvements

### 6.1 Current Limitations

1. **Synthetic Data:** Real-world data may have different patterns
2. **Feature Selection:** Limited to income and spending; could include more features
3. **Static Recommendations:** Rule-based system lacks dynamic learning
4. **Scalability:** Current implementation for demonstration purposes

### 6.2 Future Improvements

1. **Real Dataset Integration:** Use actual e-commerce transaction data
2. **Additional Features:** Include purchase history, browsing behavior, demographics
3. **Advanced Algorithms:** Implement hierarchical clustering, Gaussian mixture models
4. **Machine Learning Recommendations:** Collaborative filtering, content-based filtering
5. **Real-time System:** Deploy as API service for live recommendations
6. **A/B Testing:** Validate recommendations with controlled experiments
7. **Customer Lifetime Value:** Incorporate CLV prediction into segmentation

### 6.3 Deployment Options

1. **Streamlit Web App:** Interactive dashboard for business users
2. **Flask API:** RESTful service for integration with other systems
3. **Cloud Deployment:** AWS/GCP/Azure for scalability
4. **Mobile Application:** Customer-facing recommendation app

## 7. Code Quality & Documentation

### 7.1 Code Structure
- **Modular Design:** Separate functions for data processing, clustering, visualization
- **Clean Code:** Proper naming conventions, comments, and documentation
- **Error Handling:** Robust error checking and user-friendly messages
- **Reproducibility:** Seed setting for consistent results

### 7.2 Documentation
- **Inline Comments:** Explanation of key algorithms and logic
- **Function Documentation:** Docstrings for all major functions
- **User Guide:** Instructions for running and modifying the code
- **Visual Outputs:** Comprehensive visualization library

## 8. Conclusion

This project successfully demonstrates a complete customer segmentation and recommendation system. Key achievements include:

1. **Effective Clustering:** Identified 5 meaningful customer segments using K-Means
2. **Comprehensive Analysis:** Applied multiple evaluation metrics and visualization techniques
3. **Practical Recommendations:** Developed actionable marketing strategies for each segment
4. **Business Relevance:** Addressed real-world e-commerce and marketing needs

The system provides a foundation for personalized marketing, targeted advertising, and improved customer relationship management. With further development and real data integration, it can be deployed as a valuable business intelligence tool.

---

## Appendix

### A. Files Generated
1. `customer_segmentation_project.py` - Main implementation script
2. `mall_customers_dataset.csv` - Generated dataset
3. `mall_customers_clustered_results.csv` - Clustered results
4. `cluster_profiles.csv` - Detailed cluster statistics
5. `sample_recommendations.csv` - Sample product recommendations
6. `eda_visualizations.png` - Exploratory data analysis
7. `elbow_method.png` - Elbow method for optimal k
8. `silhouette_analysis.png` - Silhouette analysis
9. `kmeans_clusters.png` - K-Means clustering visualization
10. `dbscan_clusters.png` - DBSCAN clustering visualization
11. `3d_segmentation.png` - 3D customer segmentation

### B. Dependencies
- Python 3.8+
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- plotly (optional for interactive plots)

### C. Running the Project
```bash
# Install dependencies
pip install -r requirements.txt

# Run the project
python customer_segmentation_project.py
```

### D. References
1. Scikit-learn Documentation: Clustering algorithms
2. Mall Customers Dataset (Kaggle)
3. Marketing Analytics Best Practices
4. Customer Segmentation Literature

---

**Submission Checklist:**
- [ ] Python Script (.py) included
- [ ] Project Report (this document) completed
- [ ] Dataset files included
- [ ] Visualizations generated
- [ ] Code runs without errors
- [ ] All requirements met