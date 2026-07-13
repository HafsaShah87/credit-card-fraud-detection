import pandas as pd

# Load the original dataset
df = pd.read_csv("creditcard.csv")

# Separate fraud and normal transactions
fraud = df[df["Class"] == 1]
normal = df[df["Class"] == 0].sample(n=450, random_state=42)

# Combine and shuffle
small_df = pd.concat([normal, fraud]).sample(frac=1, random_state=42)

# Save the new dataset
small_df.to_csv("creditcard_small.csv", index=False)

print("Small dataset created successfully!")
print(small_df["Class"].value_counts())