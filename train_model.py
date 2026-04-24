import yfinance as yf
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

warnings.filterwarnings('ignore')

print("Downloading data...")
ticker = 'AAPL'
stock_data = yf.download(ticker, start='2015-01-01', end='2024-01-01', progress=False)

if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)

# Feature Engineering
stock_data['MA_10'] = stock_data['Close'].rolling(window=10).mean()
stock_data['MA_50'] = stock_data['Close'].rolling(window=50).mean()
stock_data['Daily_Return'] = stock_data['Close'].pct_change()
stock_data['Volatility'] = stock_data['Daily_Return'].rolling(window=10).std()
stock_data['Target'] = (stock_data['Close'].shift(-1) > stock_data['Close']).astype(int)

stock_data = stock_data.dropna()

features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_10', 'MA_50', 'Daily_Return', 'Volatility']
X = stock_data[features]
y = stock_data['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")

rf_model = models['Random Forest']
joblib.dump(rf_model, 'random_forest_stock_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Models saved successfully!")
