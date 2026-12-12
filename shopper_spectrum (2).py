import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

print("==========================================================")
print("SHOPPER SPECTRUM: CUSTOMER SEGMENTATION & RECOMMENDATIONS")
print("==========================================================")

# STEP 1 & 2: LOAD & PREPROCESS DATASET (online_retail.csv)
df = pd.read_csv('online_retail.csv', encoding='ISO-8859-1')
print(f"Initial Dataset Shape: {df.shape}")

# Remove missing CustomerID and Description
df.dropna(subset=['CustomerID', 'Description'], inplace=True)

# Exclude cancelled invoices starting with 'C'
df['InvoiceNo'] = df['InvoiceNo'].astype(str)
df = df[~df['InvoiceNo'].str.startswith('C')]

# Remove negative or zero quantities and prices
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# Clean types and whitespace
df['CustomerID'] = df['CustomerID'].astype(int)
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['Description'] = df['Description'].str.strip()
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
df.drop_duplicates(inplace=True)
print(f"Cleaned Dataset Shape: {df.shape}")

# STEP 3: EXPLORATORY DATA ANALYSIS (EDA CHARTS)
sns.set_style('whitegrid')

# 1. Top 10 Countries by Transaction Volume
plt.figure(figsize=(10, 5))
top_countries = df['Country'].value_counts().head(10)
sns.barplot(x=top_countries.values, y=top_countries.index, hue=top_countries.index, palette='viridis', legend=False)
plt.title('Top 10 Countries by Transaction Volume')
plt.xlabel('Number of Transactions')
plt.tight_layout()
plt.savefig('1_top_countries.png')
plt.close()

# 2. Top 10 Selling Products
plt.figure(figsize=(10, 5))
top_products = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
sns.barplot(x=top_products.values, y=top_products.index, hue=top_products.index, palette='magma', legend=False)
plt.title('Top 10 Best-Selling Products')
plt.xlabel('Total Quantity Sold')
plt.tight_layout()
plt.savefig('2_top_products.png')
plt.close()

# 3. Monthly Revenue Trend
df['YearMonth'] = df['InvoiceDate'].dt.to_period('M')
monthly_sales = df.groupby('YearMonth')['TotalPrice'].sum()
plt.figure(figsize=(12, 5))
monthly_sales.plot(kind='line', marker='o', color='teal')
plt.title('Monthly Revenue Trend')
plt.ylabel('Total Revenue')
plt.xlabel('Month')
plt.tight_layout()
plt.savefig('3_monthly_revenue.png')
plt.close()

# STEP 4: RFM FEATURE ENGINEERING & CLUSTERING
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
}).reset_index()
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

rfm_log = np.log1p(rfm[['Recency', 'Frequency', 'Monetary']])
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# Elbow Curve & Silhouette Score
inertia = []
sil_scores = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(rfm_scaled)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(rfm_scaled, labels))

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(K_range, inertia, marker='o')
ax[0].set_title('Elbow Method (Inertia)')
ax[0].set_xlabel('Number of Clusters (k)')
ax[0].set_ylabel('Inertia')

ax[1].plot(K_range, sil_scores, marker='s', color='orange')
ax[1].set_title('Silhouette Score vs k')
ax[1].set_xlabel('Number of Clusters (k)')
ax[1].set_ylabel('Silhouette Score')
plt.tight_layout()
plt.savefig('4_elbow_silhouette.png')
plt.close()

# Final K-Means Clustering (k=4)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

cluster_summary = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
cluster_summary['Score'] = (
    cluster_summary['Monetary'].rank(ascending=True) +
    cluster_summary['Frequency'].rank(ascending=True) +
    cluster_summary['Recency'].rank(ascending=False)
)
sorted_clusters = cluster_summary.sort_values('Score', ascending=False).index.tolist()

segment_labels = {
    sorted_clusters[0]: 'High-Value',
    sorted_clusters[1]: 'Regular',
    sorted_clusters[2]: 'Occasional',
    sorted_clusters[3]: 'At-Risk'
}
rfm['Segment'] = rfm['Cluster'].map(segment_labels)

print("\nCluster Averages:")
print(cluster_summary[['Recency', 'Frequency', 'Monetary']])
print("\nCustomer Segment Counts:")
print(rfm['Segment'].value_counts())

# 3D Scatter Plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
colors = {'High-Value': 'green', 'Regular': 'blue', 'Occasional': 'orange', 'At-Risk': 'red'}
for segment, color in colors.items():
    subset = rfm[rfm['Segment'] == segment]
    ax.scatter(subset['Recency'], subset['Frequency'], subset['Monetary'],
               c=color, label=segment, alpha=0.6, s=30)
ax.set_xlabel('Recency (Days)')
ax.set_ylabel('Frequency')
ax.set_zlabel('Monetary')
ax.set_title('3D RFM Customer Segmentation')
ax.legend()
plt.savefig('5_rfm_3d_clusters.png')
plt.close()

# STEP 5: ITEM-BASED COLLABORATIVE FILTERING
user_item_matrix = df.pivot_table(
    index='CustomerID',
    columns='Description',
    values='Quantity',
    aggfunc='sum'
).fillna(0)

user_item_binary = (user_item_matrix > 0).astype(int)
item_similarity = cosine_similarity(user_item_binary.T)
item_similarity_df = pd.DataFrame(
    item_similarity,
    index=user_item_binary.columns,
    columns=user_item_binary.columns
)

# Similarity Heatmap for Top 12 Products
top_12_items = top_products.head(12).index
plt.figure(figsize=(10, 8))
sns.heatmap(item_similarity_df.loc[top_12_items, top_12_items], annot=True, fmt='.2f', cmap='YlGnBu')
plt.title('Cosine Similarity Matrix (Top 12 Products)')
plt.tight_layout()
plt.savefig('6_product_similarity_heatmap.png')
plt.close()

# Save Model Artifacts for Streamlit
artifacts = {
    'scaler': scaler,
    'kmeans': kmeans,
    'segment_labels': segment_labels,
    'item_similarity_df': item_similarity_df,
    'product_list': list(item_similarity_df.columns)
}

with open('shopper_spectrum_models.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

print("\n✅ Done! Saved 6 EDA/Cluster PNG images and 'shopper_spectrum_models.pkl'.")
