import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/delivery_delay_by_sentiment.csv")

plt.figure(figsize=(6,5))
plt.bar(df["predicted_sentiment"], df["delivery_delay_days"])
plt.xlabel("Sentiment")
plt.ylabel("Average Delivery Delay (Days)")
plt.title("Delivery Delay vs Review Sentiment")

plt.tight_layout()
plt.savefig("outputs/delivery_sentiment_chart.png")

plt.show()