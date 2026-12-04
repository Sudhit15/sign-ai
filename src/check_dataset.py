import pandas as pd
import os

CSV_PATH = os.path.join("dataset", "landmarks.csv")

if not os.path.exists(CSV_PATH):
    print(f"No dataset found yet at {CSV_PATH}. Run collect_landmarks.py first.")
    exit()

df = pd.read_csv(CSV_PATH)

counts = df["label"].value_counts().sort_index()

print("Samples collected per letter:")
print(counts)
print(f"\nTotal samples so far: {len(df)}")