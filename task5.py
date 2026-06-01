import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# Load Dataset
# -----------------------------------

df = pd.read_csv("train.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

# -----------------------------------
# Data Preparation
# -----------------------------------

# Convert Order Date to datetime
df['Order Date'] = pd.to_datetime(
    df['Order Date'],
    format='%d/%m/%Y'
)

# Create Month-Year column
df['Month'] = df['Order Date'].dt.to_period('M')

# -----------------------------------
# Summary Statistics
# -----------------------------------

print("\nSales Statistics:")
print(df['Sales'].describe())

# -----------------------------------
# 1. Monthly Revenue Trends
# -----------------------------------

monthly_sales = df.groupby('Month')['Sales'].sum()

plt.figure(figsize=(12, 6))
monthly_sales.plot(marker='o')
plt.title("Monthly Revenue Trends")
plt.xlabel("Month")
plt.ylabel("Revenue (Sales)")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------------
# 2. Top Selling Products
# -----------------------------------

top_products = (
    df.groupby('Product Name')['Sales']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Selling Products:")
print(top_products)

plt.figure(figsize=(12, 6))
top_products.plot(kind='bar')
plt.title("Top 10 Selling Products")
plt.xlabel("Product Name")
plt.ylabel("Total Sales")
plt.xticks(rotation=75)
plt.tight_layout()
plt.show()

# -----------------------------------
# 3. Category-wise Sales Analysis
# -----------------------------------

category_sales = (
    df.groupby('Category')['Sales']
    .sum()
    .sort_values(ascending=False)
)

print("\nCategory-wise Sales:")
print(category_sales)

plt.figure(figsize=(8, 5))
category_sales.plot(kind='bar')
plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.show()

# -----------------------------------
# 4. Regional Sales Analysis
# -----------------------------------

region_sales = (
    df.groupby('Region')['Sales']
    .sum()
    .sort_values(ascending=False)
)

print("\nRegion-wise Sales:")
print(region_sales)

plt.figure(figsize=(8, 5))
region_sales.plot(kind='bar')
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.show()

# -----------------------------------
# 5. Sales Distribution
# -----------------------------------

plt.figure(figsize=(10, 6))
sns.histplot(df['Sales'], bins=30, kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# -----------------------------------
# Business Insights Report
# -----------------------------------

print("\n" + "=" * 50)
print("BUSINESS INSIGHTS REPORT")
print("=" * 50)

highest_month = monthly_sales.idxmax()
highest_sales = monthly_sales.max()

best_product = top_products.index[0]
best_product_sales = top_products.iloc[0]

best_category = category_sales.index[0]
best_region = region_sales.index[0]

print(f"\n1. Highest revenue month: {highest_month}")
print(f"   Revenue: {highest_sales:.2f}")

print(f"\n2. Top-selling product:")
print(f"   {best_product}")
print(f"   Sales: {best_product_sales:.2f}")

print(f"\n3. Best-performing category:")
print(f"   {best_category}")

print(f"\n4. Best-performing region:")
print(f"   {best_region}")

print("\n5. Sales distribution indicates how transactions are spread across the dataset.")

print("\nNOTE:")
print("The provided dataset does not contain a 'Profit' column.")
print("Therefore, profit analysis could not be performed.")
print("Sales-based business performance analysis was completed instead.")