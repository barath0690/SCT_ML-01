
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

data = pd.read_csv("train.csv")

features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
target = "SalePrice"

data = data[features + [target]].dropna()

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully")
print("R2 Score:", r2_score(y_test, y_pred))
import numpy as np
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)


sqft = float(input("Enter square footage: "))
bed = int(input("Enter number of bedrooms: "))
bath = int(input("Enter number of bathrooms: "))

price = model.predict([[sqft, bed, bath]])
print(f"Predicted House Price: {price[0]:.2f}")
