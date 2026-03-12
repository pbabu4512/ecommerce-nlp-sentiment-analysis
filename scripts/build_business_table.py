import pandas as pd

# Load processed NLP output
reviews_nlp = pd.read_csv("data/processed/reviews_with_predicted_sentiment.csv")

# Load raw business tables
orders = pd.read_csv("data/raw/olist_orders_dataset.csv")
order_items = pd.read_csv("data/raw/olist_order_items_dataset.csv")
products = pd.read_csv("data/raw/olist_products_dataset.csv")
customers = pd.read_csv("data/raw/olist_customers_dataset.csv")
sellers = pd.read_csv("data/raw/olist_sellers_dataset.csv")
category_translation = pd.read_csv("data/raw/product_category_name_translation.csv")

# Convert date columns in orders table
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in date_columns:
    orders[col] = pd.to_datetime(orders[col], errors="coerce")

# Create delivery delay column
orders["delivery_delay_days"] = (
    orders["order_delivered_customer_date"] - orders["order_estimated_delivery_date"]
).dt.days

# Join reviews with orders
df = reviews_nlp.merge(
    orders,
    on="order_id",
    how="left"
)

# Join with order items
df = df.merge(
    order_items,
    on="order_id",
    how="left"
)

# Join with products
df = df.merge(
    products,
    on="product_id",
    how="left"
)

# Join with customers
df = df.merge(
    customers,
    on="customer_id",
    how="left"
)

# Join with sellers
df = df.merge(
    sellers,
    on="seller_id",
    how="left",
    suffixes=("_customer", "_seller")
)

# Join category translation
df = df.merge(
    category_translation,
    on="product_category_name",
    how="left"
)

# Rename translated category column
df = df.rename(columns={
    "product_category_name_english": "product_category_english"
})

# Save final business ready table
df.to_csv("data/processed/business_ready_reviews.csv", index=False)

print("Saved file to data/processed/business_ready_reviews.csv")
print("\nShape of final joined table:")
print(df.shape)

print("\nColumns in final table:")
print(df.columns.tolist())