import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("D:/dataset/PYTHON PROJECT dataset.csv")
print(df.info())
print(df.isnull().sum())
print(df.describe())
df = df.rename(columns={
    'Min_x0020_Price': 'Min_Price',
    'Max_x0020_Price': 'Max_Price',
    'Modal_x0020_Price': 'Modal_Price'
})

numeric_cols = ['Min_Price', 'Max_Price', 'Modal_Price']

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("After outlier removal:", df.shape)

sns.histplot(df['Modal_Price'], kde=True)
plt.title("Modal Price Distribution After Outlier Removal")
plt.show()

sns.scatterplot(x=df['Min_Price'], y=df['Modal_Price'])
plt.title("Min Price vs Modal Price")
plt.show()

sns.scatterplot(x=df['Max_Price'], y=df['Modal_Price'])
plt.title("Max Price vs Modal Price")
plt.show()

X = df[['Min_Price', 'Max_Price']]
y = df['Modal_Price']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

# Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_scaled)

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

pr = LinearRegression()
pr.fit(Xp_train, yp_train)
pred_pr = pr.predict(Xp_test)

# Decision Tree
dt = DecisionTreeRegressor()
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

# KNN
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
pred_knn = knn.predict(X_test)

# SVR
svr = SVR()
svr.fit(X_train, y_train)
pred_svr = svr.predict(X_test)

def evaluate(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = (mean_squared_error(y_true, y_pred)) ** 0.5  
    r2 = r2_score(y_true, y_pred)

    print(f"\n---- {model_name} ----")
    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R²  :", round(r2, 4))

evaluate("Linear Regression", y_test, pred_lr)
evaluate("Polynomial Regression", yp_test, pred_pr)
evaluate("Decision Tree Regression", y_test, pred_dt)
evaluate("KNN Regression", y_test, pred_knn)
evaluate("SVR Regression", y_test, pred_svr)

model_names = ["Linear", "Polynomial", "Decision Tree", "KNN", "SVR"]
model_r2_scores = [
    r2_score(y_test, pred_lr),
    r2_score(yp_test, pred_pr),
    r2_score(y_test, pred_dt),
    r2_score(y_test, pred_knn),
    r2_score(y_test, pred_svr)
]

comparison_df = pd.DataFrame({
    "Model": model_names,
    "R2 Score": model_r2_scores
})

print("\n REGRESSION MODEL COMPARISON:")
print(comparison_df.sort_values(by="R2 Score", ascending=False))

best_index = np.argmax(model_r2_scores)
best_model_name = model_names[best_index]

print("\nBEST MODEL (Regression):", best_model_name)

