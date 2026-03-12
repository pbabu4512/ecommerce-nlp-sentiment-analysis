import pandas as pd
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("outputs/negative_reviews_by_category.csv")

# Take top 10 categories
top10 = df.head(10)

plt.figure(figsize=(10,6))
plt.barh(top10["product_category_english"], top10["negative_review_count"])
plt.xlabel("Negative Review Count")
plt.ylabel("Product Category")
plt.title("Top Product Categories with Negative Reviews")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("outputs/negative_reviews_chart.png")

plt.show()