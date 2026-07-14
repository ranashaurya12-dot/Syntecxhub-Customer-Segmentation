import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("Mall_Customers.csv")
print("First 5 Rows:")
print(df.head())

# Data Cleaning
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove CustomerID column
df = df.drop("CustomerID", axis = 1)

#Convert Gender into numeric values
df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})
print("\nCleaned Dataset:")
print(df.head())

# Feature Selection
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# Feature Scaling
scalar = StandardScaler()
X_scaled = scalar.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters = i,
        random_state = 42,
        n_init = 10
    )

    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize = (8, 5))
plt.plot(range(1, 11), wcss, marker = "o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# Apply K-Means
kmeans = KMeans(
    n_clusters = 5,
    random_state = 42,
    n_init = 10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

# Visualize Clusters
plt.figure(figsize = (8, 6))

sns.scatterplot(
    data = df,
    x = "Annual Income (k$)",
    y = "Spending Score (1-100)",
    hue = "Cluster",
    palette = "Set1",
    s = 100
)
plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend(title = "Cluster")
plt.show()

# Cluster Profile
cluster_profile = df.groupby("Cluster")[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].mean().round(2)

print("\nCluster Profile:")
print(cluster_profile)

# Save Output
df.to_csv("Mall_Customers_Segmented.csv", index = False)
print("\nSegmented dataset saved as 'Mall_Customers_Segmented.csv'.")

# Marketing Report
print("\n========== Marketing Report ==========")

for cluster in sorted(df["Cluster"].unique()):
    avg_age = df[df["Cluster"] == cluster]["Age"].mean()
    avg_income = df[df["Cluster"] == cluster]["Annual Income (k$)"].mean()
    avg_spending = df[df["Cluster"] == cluster]["Spending Score (1-100)"].mean()
print(f"\nCluster {cluster}")
print(f"Average Age : {avg_age:.1f}")
print(f"Average Income : {avg_income:.1f}")
print(f"Average Spending Score : {avg_spending:.1f}")

if avg_income > 70 and avg_spending > 70:
    print("Marketing Action: VIP membership, premium products, exclusive offers.")

elif avg_income > 70 and avg_spending < 40:
    print("Marketing Action: Personalized discounts and re-engagement campaigns.")

elif avg_income < 40 and avg_spending > 60:
    print("Marketing Action: Loyalty rewards and trendy product promotions.")

else:
    print("Marketing Action: Seasonal discounts, combo offers and regular promotions.")

print("\nProjecT Completed Successfully.")