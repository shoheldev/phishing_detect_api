import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1️⃣ Load Dataset
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset (1).csv")

# 2️⃣ Define Target Column
TARGET_COLUMN = "label"   # change if needed

# X = df.drop(columns=[TARGET_COLUMN])
X = df.drop(columns=[TARGET_COLUMN, 'URL', 'Domain', 'TLD', 'Title'])
y = df[TARGET_COLUMN]

# 3️⃣ Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4️⃣ Create Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),   # safe even if tree model
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

# 5️⃣ Train
pipeline.fit(X_train, y_train)

# 6️⃣ Evaluate
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# 7️⃣ Save Full Pipeline
with open("phishing_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model saved as phishing_pipeline.pkl")