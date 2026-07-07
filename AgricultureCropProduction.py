import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv('/home/ubuntu/upload/datafile(1).csv')

# Data Cleaning
# Remove any leading/trailing whitespaces in column names
df.columns = df.columns.str.strip()

# Exploratory Data Analysis (EDA)
# 1. Yield by Crop
plt.figure(figsize=(12, 6))
sns.barplot(data=df, x='Crop', y='Yield (Quintal/ Hectare)')
plt.title('Average Yield by Crop')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('/home/ubuntu/yield_by_crop.png')

# 2. Cost of Cultivation vs Yield
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Cost of Cultivation (`/Hectare) C2', y='Yield (Quintal/ Hectare)', hue='Crop')
plt.title('Cost of Cultivation (C2) vs Yield')
plt.tight_layout()
plt.savefig('/home/ubuntu/cost_vs_yield.png')

# Machine Learning Model
# We will predict 'Yield (Quintal/ Hectare)' using other features

# Encoding categorical variables
le_crop = LabelEncoder()
le_state = LabelEncoder()
df['Crop_Encoded'] = le_crop.fit_transform(df['Crop'])
df['State_Encoded'] = le_state.fit_transform(df['State'])

# Features and Target
X = df[['Crop_Encoded', 'State_Encoded', 'Cost of Cultivation (`/Hectare) A2+FL', 'Cost of Cultivation (`/Hectare) C2', 'Cost of Production (`/Quintal) C2']]
y = df['Yield (Quintal/ Hectare)']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Building (Random Forest Regressor)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R2 Score: {r2}")

# Feature Importance
importances = model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
print("\nFeature Importances:")
print(feature_importance_df)
