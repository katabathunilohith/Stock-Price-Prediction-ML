import yfinance as yf
import pandas as pd

stock = yf.download("AAPL", start="2014-09-29", end="2018-03-29")

stock.to_csv("stock_data.csv")

print(stock.head())
import pandas as pd

data = pd.read_csv("stock_data.csv")

print(data.head())
print(data.info())


import matplotlib.pyplot as plt
import pandas as pd



data.columns = data.columns.str.strip()

# Convert all numeric columns properly
cols = ['Open','High','Low','Close','Volume']
data[cols] = data[cols].apply(pd.to_numeric, errors='coerce')

# Remove bad rows
data = data.dropna()

plt.figure(figsize=(10,5))
plt.plot(data["Close"])
plt.title("Stock Closing Price")
plt.xlabel("Days")
plt.ylabel("Price")
plt.show()

X = data[['Open','High','Low','Volume']]
y = data['Close']
print(data.dtypes)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, shuffle=False
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)

plt.figure(figsize=(10,5))

plt.plot(y_test.values)
plt.plot(predictions)

plt.legend(["Actual Price","Predicted Price"])

plt.title("Actual vs Predicted Stock Prices")

plt.show()
plt.figure(figsize=(10,5))

plt.plot(y_test.values)
plt.plot(predictions)

plt.legend(["Actual Price","Predicted Price"])

plt.title("Actual vs Predicted Stock Prices")

plt.show()

