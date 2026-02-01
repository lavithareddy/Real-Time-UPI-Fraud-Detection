import pandas as pd

df = pd.read_csv("creditcard.csv")
print("Dataset shape:", df.shape)
print("Columns:", df.columns)
print(df.head())
