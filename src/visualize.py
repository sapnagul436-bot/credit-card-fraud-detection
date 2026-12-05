import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/raw/creditcard.csv")

sns.set_theme(style="whitegrid")

# 1. Class distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Class")
plt.title("Credit Card Transaction Class Distribution")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("reports/class_distribution.png", dpi=300)
plt.close()

# 2. Transaction amount distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["Amount"], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/amount_distribution.png", dpi=300)
plt.close()

# 3. Fraud versus legitimate amounts
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Class", y="Amount")
plt.yscale("log")
plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Amount (log scale)")
plt.tight_layout()
plt.savefig("reports/fraud_vs_legitimate.png", dpi=300)
plt.close()

print("EDA visualizations saved successfully:")
print("reports/class_distribution.png")
print("reports/amount_distribution.png")
print("reports/fraud_vs_legitimate.png")
