# Machine Learning Projects

This repository contains two machine learning projects:

## 1. Computer Vision - Image Classification (Fashion-MNIST)
Located in `cv_image_classification/`.
Trains a Convolutional Neural Network (CNN) to classify clothing items from the Fashion-MNIST dataset.
- `model.py`: Preprocesses data, builds, trains, and evaluates the CNN model.
- `visualize.py`: Loads the trained model and visualizes predictions on test images.

## 2. Customer Segmentation & Recommendation
Located in `customer_segmentation/`.
Groups customers into segments using clustering algorithms and builds a simple recommendation engine.
- `dataset.py`: Generates a synthetic "Mall Customers" dataset.
- `cluster.py`: Applies K-Means and DBSCAN clustering and visualizes the results.
- `recommend.py`: Provides simple product recommendations based on cluster segments.

## Setup
Install dependencies:
```bash
pip install -r requirements.txt
```
Final Verification:
Run these commands to verify everything works:

# Test all components
python test_project.py

# Run the main project (regenerates all outputs)
python customer_segmentation_project.py

# Test the web app (optional bonus)
streamlit run streamlit_app.py
