import pandas as pd

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

fraud_indices = y_test[y_test == 1].sample(
    n=3, random_state=42
).index

normal_indices = y_test[y_test == 0].sample(
    n=3, random_state=42
).index

demo_indices = list(fraud_indices) + list(normal_indices)

demo = X_test.loc[demo_indices].reset_index(drop=True)
demo.to_csv("app/demo_transactions.csv", index=False)

print("Demo dataset created:", demo.shape)
print("Fraud examples:", len(fraud_indices))
print("Legitimate examples:", len(normal_indices))
