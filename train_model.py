
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("money_therapist_dataset_upgraded.csv")

df_encoded = df.copy()
for col in df_encoded.columns:
    if df_encoded[col].dtype == 'object':
        df_encoded[col] = df_encoded[col].astype('category').cat.codes

X = df_encoded.drop(columns=["Interested"])
y = df_encoded["Interested"]

model = RandomForestClassifier()
model.fit(X,y)

pickle.dump(model, open("model.pkl","wb"))
