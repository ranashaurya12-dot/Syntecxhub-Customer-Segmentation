# Customer Segmentation using K-Means Clustering

## Objective
The objective of this project is to segment mall customers into different groups based on their Age, Annual Income, and Spending Score using the K-Means clustering algorithm.

## Dataset
- Dataset: Mall_Customers.csv
- Records: 200
- Features:
  - CustomerID
  - Gender
  - Age
  - Annual Income (k$)
  - Spending Score (1-100)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Steps Performed
1. Imported libraries
2. Loaded dataset
3. Cleaned data
4. Selected features
5. Scaled data using StandardScaler
6. Used Elbow Method to find optimal K
7. Applied K-Means clustering
8. Visualized customer clusters
9. Created cluster profiles
10. Saved segmented dataset

## Output
- Elbow Method Graph
- Customer Cluster Visualization
- Cluster Profile
- Segmented Dataset (Mall_Customers_Segmented.csv)

## Marketing Strategy
- High Income & High Spending → VIP customers
- High Income & Low Spending → Personalized offers
- Low Income & High Spending → Loyalty rewards
- Average Customers → Seasonal discounts