import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

# Create a new notebook
nb = new_notebook()

# Define the cells
cells = [
    new_markdown_cell("# Task: Ensemble Learning Techniques\n\n## 1. Introduction to Ensemble Learning\nEnsemble learning is a machine learning paradigm where multiple models (often called \"weak learners\" or \"base models\") are trained to solve the same problem and combined to get better results. The main hypothesis is that when weak models are correctly combined we can obtain more accurate and/or robust models.\n\n### Types of Ensemble Techniques\n- **Bagging (Bootstrap Aggregating):** Involves training multiple base models on different subsets of the training data (created using replacement) and then aggregating their predictions (e.g., voting for classification or averaging for regression). *Example: Random Forest.*\n- **Boosting:** An iterative technique which adjusts the weight of an observation based on the last classification. If an observation was classified incorrectly, it tries to increase the weight of this observation. *Example: AdaBoost, Gradient Boosting.*\n- **Stacking:** Involves training a new model to combine the predictions of several base models. The base models are trained based on a complete training set, then the meta-model is trained on the outputs of the base models as features."),
    
    new_markdown_cell("## 2. Stock Prediction | Competition Data\nWe will use `yfinance` to fetch historical data for Apple Inc. (AAPL) to predict whether the stock price will close higher or lower on the following day."),
    
    new_code_cell("""import yfinance as yf
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Download historical data for AAPL
ticker = 'AAPL'
stock_data = yf.download(ticker, start='2015-01-01', end='2024-01-01')

# Ensure we have a flat MultiIndex if needed
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)

print(stock_data.head())"""),

    new_markdown_cell("## 3. Data Preprocessing & Feature Engineering"),
    
    new_code_cell("""# Feature Engineering
# Calculate moving averages
stock_data['MA_10'] = stock_data['Close'].rolling(window=10).mean()
stock_data['MA_50'] = stock_data['Close'].rolling(window=50).mean()

# Calculate daily return
stock_data['Daily_Return'] = stock_data['Close'].pct_change()

# Calculate volatility (rolling standard deviation)
stock_data['Volatility'] = stock_data['Daily_Return'].rolling(window=10).std()

# Define Target: 1 if next day's close > today's close, else 0
stock_data['Target'] = (stock_data['Close'].shift(-1) > stock_data['Close']).astype(int)

# Drop missing values caused by rolling windows and shifting
stock_data = stock_data.dropna()

# Features and target
features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_10', 'MA_50', 'Daily_Return', 'Volatility']
X = stock_data[features]
y = stock_data['Target']

print("Features Shape:", X.shape)
print("Target Distribution:\\n", y.value_counts())"""),

    new_markdown_cell("## 4. Train/Test Split & Scaling"),
    
    new_code_cell("""from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Split the data (80% train, 20% test) - using time series split approach (no shuffle)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)"""),

    new_markdown_cell("## 5. Model Implementation & Evaluation"),
    
    new_code_cell("""from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(confusion_matrix(y_test, y_pred))
    print("\\n")

# Model Comparison
results_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy']).sort_values(by='Accuracy', ascending=False)
print("Model Comparison:\\n", results_df)

# Save the best model (Random Forest) and the scaler
rf_model = models['Random Forest']
joblib.dump(rf_model, 'random_forest_stock_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved successfully!")""")
]

nb.cells.extend(cells)

# Write notebook to file
with open('Ensemble_Learning_Techniques.ipynb', 'w') as f:
    nbformat.write(nb, f)

print("Notebook 'Ensemble_Learning_Techniques.ipynb' created successfully!")
