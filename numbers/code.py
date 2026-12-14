#_________________{1. Import libs}___________________
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.base import clone
import joblib
#_________________{2. Load the data}___________________
Load_data = pd.read_csv(Path(__file__).parent / 'data' / 'train.csv')

print("Head of the data:\n", Load_data.head(10))
print("Columns of the data:\n", Load_data.columns)
print("Information of the data:\n")
Load_data.info()
print("Description of the data:\n",Load_data.describe())# 

#_________________{3. feature engineer}___________________
Load_data.drop(columns="ID", inplace=True)
Load_data.drop_duplicates(inplace=True)

Load_data["Levy"] = pd.to_numeric(Load_data["Levy"].replace("-", np.nan),errors="coerce")
Load_data["Levy_missing"] = Load_data["Levy"].isna().astype(int)

Load_data["Mileage"] = (Load_data["Mileage"].astype(str).str.replace(" km", "", regex=False))
Load_data["Mileage"] = pd.to_numeric(Load_data["Mileage"], errors="coerce")

Load_data["Doors"] = Load_data["Doors"].replace(
    {
    "02-Mar": 2,
    "04-May": 4,
    ">5": 5
    })
Load_data["Doors"] = pd.to_numeric(Load_data["Doors"], errors="coerce")

Load_data["Turbo"] = (
    Load_data["Engine volume"].astype(str)
    .str.contains("Turbo", case=False, na=False).astype(int))

Load_data["Engine volume"] = (
    Load_data["Engine volume"].astype(str)
    .str.replace("Turbo", "", case=False, regex=False).str.strip()
)
Load_data["Engine volume"] = pd.to_numeric(Load_data["Engine volume"], errors="coerce")

Load_data["Car_age"] = Load_data["Prod. year"].max() - Load_data["Prod. year"]
Load_data.drop(columns="Prod. year", inplace=True)

#_________________{3.5 Outliers}___________________
old_len = len(Load_data)
Load_data = Load_data[Load_data["Price"] >= 500] 
for col in ["Price", "Mileage", "Engine volume"]:
    Q1 = Load_data[col].quantile(0.25)
    Q3 = Load_data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    Load_data = Load_data[(Load_data[col] >= lower) & (Load_data[col] <= upper)]
print("Outliers removed:", old_len - len(Load_data))

#_________________{4. Missing report}___________________
missing = Load_data.isnull().sum()
print("Missing of the data:\n", missing)
missing = missing[missing > 0]
print("Missing of the data (actually):\n", missing)

#_________________{5. Correlation the data}___________________

corr_matrix = (
    Load_data.corr(numeric_only=True)["Price"].sort_values(ascending=False)
)
print("Correlation with Price:\n", corr_matrix)

sns.heatmap(
    Load_data.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)
plt.title("Correlation with Price")
plt.tight_layout()
plt.show()

#_________________{6. Split data to X and target}___________________
y = Load_data["Price"]
x = Load_data.drop(columns="Price")

#_________________{7. Split data to 2 kinds (cat/reg)}___________________
num_ft = x.select_dtypes(
    include=["int64", "float64"]
).columns

cat_ft = x.select_dtypes(
    include=["object", "category"]
).columns

print("Len_num_F:")
print(len(num_ft))

print("Len_cat_F:")
print(len(cat_ft))

print("Numerical features:\n", list(num_ft))
print("Categorical features:\n", list(cat_ft))

#_________________{8. Split data to train, validation and test}___________________

x_train, x_temp, y_train, y_temp = train_test_split(x, y, train_size=0.70,random_state=42)

x_valid, x_test, y_valid, y_test = train_test_split( x_temp, y_temp, train_size=0.50, random_state=42)

print("x_train:", x_train.shape)
print("x_valid:", x_valid.shape)
print("x_test:", x_test.shape)

print("y_train:", y_train.shape)
print("y_valid:", y_valid.shape)
print("y_test:", y_test.shape)

#_________________{10. Preprocessing (scale & impute)}___________________
num_tr = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaling", StandardScaler())
])

cat_tr = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoding", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ))
])

Preprocessing = ColumnTransformer([
    ("num", num_tr, num_ft),
    ("cat", cat_tr, cat_ft)
])
#_________________{11. Models (Ridge, KNN)}___________________
models = {
    "Ridge": Pipeline([
        ("preprocessing", clone(Preprocessing)),
        ("model", Ridge())
    ]),
    "KNN": Pipeline([
        ("preprocessing", clone(Preprocessing)),
        ("model", KNeighborsRegressor())
    ])
}

#_________________{12. Experiments on Alpha and K values}___________________

alpha_values = [0.01, 0.1, 1, 10]
k_values = [1, 3, 5, 7, 9, 11, 15, 21, 31]
results = {}
trained_models = {}

for alpha in alpha_values:
    cur_model = clone(models["Ridge"])
    cur_model.set_params(model__alpha=alpha)

    cur_model.fit(x_train, y_train)

    y_train_pred = cur_model.predict(x_train)
    y_valid_pred = cur_model.predict(x_valid)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, y_train_pred)
    )
    valid_rmse = np.sqrt(
        mean_squared_error(y_valid, y_valid_pred)
    )
    results[("Ridge", alpha)] = {
        "Train RMSE": train_rmse,
        "Validation RMSE": valid_rmse,
        "Validation MAE": mean_absolute_error(y_valid, y_valid_pred),
        "Validation R2": r2_score(y_valid, y_valid_pred),
        "Gap": valid_rmse - train_rmse
    }
    trained_models[("Ridge", alpha)] = cur_model

for k in k_values:
    cur_model = clone(models["KNN"])
    cur_model.set_params(model__n_neighbors=k)

    cur_model.fit(x_train, y_train)

    y_train_pred = cur_model.predict(x_train)
    y_valid_pred = cur_model.predict(x_valid)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, y_train_pred)
    )

    valid_rmse = np.sqrt(
        mean_squared_error(y_valid, y_valid_pred)
    )

    results[("KNN", k)] = {
        "Train RMSE": train_rmse,
        "Validation RMSE": valid_rmse,
        "Validation MAE": mean_absolute_error(y_valid, y_valid_pred),
        "Validation R2": r2_score(y_valid, y_valid_pred),
        "Gap": valid_rmse - train_rmse
    }
    trained_models[("KNN", k)] = cur_model


#_________________{13. Print results with ascending sort}___________________

results_df = pd.DataFrame(results).T
results_df.index.names = ["Model", "Parameter"]
results_df = results_df.sort_values( by="Validation RMSE", ascending=True)

print("\nAll Experiments Results:\n")
print(results_df)


#_________________{14. Best Model Selection}___________________
best_result = results_df.iloc[0]
best_model_name, best_parameter = results_df.index[0]
best_model = trained_models[(best_model_name, best_parameter)]

print("\nBest Model:", best_model_name)
print("Best Parameter:", best_parameter)

#_________________{15. Final Evaluation on Test Set}___________________

best_test_pred = best_model.predict(x_test)
test_mae = mean_absolute_error(y_test, best_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, best_test_pred))
test_r2 = r2_score(y_test, best_test_pred)
print("\nFinal Test Evaluation")
print("Test MAE:", test_mae)
print("Test RMSE:", test_rmse)
print("Test R2:", test_r2)


#_________________{16. Plot Actual vs Predicted}___________________

plt.figure(figsize=(7, 5))
plt.scatter(y_test,best_test_pred,alpha=0.5)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted - {best_model_name}")
plt.tight_layout()
plt.show()

#_________________{17. Save the model}___________________

model_path = Path(__file__).parent / "models"
model_path.mkdir(exist_ok=True)
joblib.dump(
    {
        "model": best_model,
        "model_name": best_model_name,
        "best_parameter": best_parameter
    },
    model_path / "car_price_model.joblib"
)

print("\nModel saved successfully!")
