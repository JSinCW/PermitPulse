import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


file_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"

columns = [
    "Permit Type",
    "permit_category",
    "Estimated Cost",
    "Existing Units",
    "Proposed Units",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Plansets",
    "ADU",
    "Supervisor District",
    "Neighborhoods - Analysis Boundaries",
    "Zipcode",
    "Permit Creation Date",
    "days_to_issue"
]

df = pd.read_csv(
    file_path,
    usecols=columns,
    low_memory=False
)

numeric_columns = [
    "Estimated Cost",
    "Existing Units",
    "Proposed Units",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Plansets"
]

for column in numeric_columns:
    cleaned_values = (
        df[column]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
    )

    df[column] = pd.to_numeric(
        cleaned_values,
        errors="coerce"
    )

creation_date = pd.to_datetime(
    df["Permit Creation Date"],
    format="mixed",
    errors="coerce"
)

df["creation_date_parsed"] = creation_date
df["creation_year"] = creation_date.dt.year
df["creation_month"] = creation_date.dt.month

df = df.dropna(
    subset=[
        "days_to_issue",
        "creation_date_parsed"
    ]
)

df = df.sort_values("creation_date_parsed")

df = df.sort_values("Permit Creation Date")

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

feature_columns = [
    "Permit Type",
    "permit_category",
    "Estimated Cost",
    "Existing Units",
    "Proposed Units",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Plansets",
    "ADU",
    "Supervisor District",
    "Neighborhoods - Analysis Boundaries",
    "Zipcode",
    "creation_year",
    "creation_month"
]

categorical_features = [
    "Permit Type",
    "permit_category",
    "ADU",
    "Supervisor District",
    "Neighborhoods - Analysis Boundaries",
    "Zipcode"
]

numeric_features = [
    "Estimated Cost",
    "Existing Units",
    "Proposed Units",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Plansets",
    "creation_year",
    "creation_month"
]

X_train = train_df[feature_columns]
y_train = train_df["days_to_issue"]

X_test = test_df[feature_columns]
y_test = test_df["days_to_issue"]

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

model = RandomForestRegressor(
    n_estimators=50,
    max_depth=20,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training model...")

model_pipeline.fit(X_train, y_train)

predictions = model_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nRandom Forest results:")
print(f"Mean Absolute Error: {mae:.2f} days")
print(f"R-squared: {r2:.3f}")

baseline = DummyRegressor(strategy="median")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)
baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\nBaseline results:")
print(f"Baseline MAE: {baseline_mae:.2f} days")