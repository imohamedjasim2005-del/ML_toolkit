import numpy as np
from models.linear_regression import LinearRegression
from models.logistic_regression import LogisticRegression
from utils.metrics import mean_squared_error, accuracy
from utils.data_split import train_test_split

# ---- Sample Dataset ----
# Linear Regression Data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

X_train, X_test, y_train, y_test = train_test_split(X, y)

# ---- Linear Regression ----
print("=== Linear Regression ===")
model = LinearRegression(lr=0.01, epochs=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Predictions:", predictions)
print("MSE:", mean_squared_error(y_test, predictions))


# ---- Logistic Regression Data ----
X2 = np.array([[1], [2], [3], [4], [5]])
y2 = np.array([0, 0, 0, 1, 1])

X_train, X_test, y_train, y_test = train_test_split(X2, y2)

# ---- Logistic Regression ----
print("\n=== Logistic Regression ===")
model = LogisticRegression(lr=0.1, epochs=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Predictions:", predictions)
print("Accuracy:", accuracy(y_test, predictions))
