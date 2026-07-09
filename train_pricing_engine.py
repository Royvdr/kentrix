import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load your market data
df = pd.read_csv("rdw_market_data.csv")

# 2. Clean and Feature Engineer
df['datum_eerste_toelating'] = df['datum_eerste_toelating'].astype(str)
df['year'] = pd.to_datetime(df['datum_eerste_toelating'], format='%Y%m%d', errors='coerce').dt.year
df['age'] = 2026 - df['year']
df['merk_clean'] = df['merk'].str.strip().str.upper()

# Drop rows where we don't have a catalog price or age
df = df.dropna(subset=['catalogusprijs', 'age', 'merk_clean'])

# 3. Encoding Brands (XGBoost needs numbers, not text)
label_encoder = LabelEncoder()
df['merk_encoded'] = label_encoder.fit_transform(df['merk_clean'])

# 4. Define Features (X) and Target (y)
df['target_price'] = df['catalogusprijs'] * (0.90 ** df['age']) 

X = df[['merk_encoded', 'age', 'catalogusprijs']]
y = df['target_price'] 

# 5. Train the Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training XGBoost Pricing Engine with Monotonic Constraints...")

# --- THE TEACHER'S UPGRADE ---
# We force the model to obey strict depreciation logic
xgb_model = xgb.XGBRegressor(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5, 
    random_state=42,
    monotone_constraints={'age': -1, 'catalogusprijs': 1}
)

xgb_model.fit(X_train, y_train)

# --- EXTRACTING FEATURE IMPORTANCE ---
print("\n📊 Feature Importance Breakdown (What the AI cares about):")
importances = xgb_model.feature_importances_
for col, imp in zip(X.columns, importances):
    print(f"- {col}: {imp * 100:.2f}%")

# 6. Save the Model and the Encoder
joblib.dump(xgb_model, 'xgboost_pricing_model.pkl')
joblib.dump(label_encoder, 'brand_encoder.pkl')

print("\n✅ Masterclass Engine Saved! Accuracy Score:", xgb_model.score(X_test, y_test))