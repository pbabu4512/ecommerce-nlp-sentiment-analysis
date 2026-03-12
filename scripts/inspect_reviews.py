import pandas as pd

# Load the reviews file
reviews = pd.read_csv("data/raw/olist_order_reviews_dataset.csv")

# Show first 5 rows
print("First 5 rows:")
print(reviews.head())

# Show column names
print("\nColumns:")
print(reviews.columns.tolist())

# Show missing values
print("\nMissing values:")
print(reviews.isnull().sum())

# Show dataset shape
print("\nShape:")
print(reviews.shape)