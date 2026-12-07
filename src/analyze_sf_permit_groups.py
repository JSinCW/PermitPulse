import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"

df = pd.read_csv(
    file_path,
    usecols=[
        "permit_category",
        "days_to_issue"
    ],
    low_memory=False
)

summary = (
    df.groupby("permit_category")["days_to_issue"]
      .agg(
          permits="count",
          average_days="mean",
          median_days="median",
          day_90=lambda x: x.quantile(0.90),
          day_95=lambda x: x.quantile(0.95)
      )
      .round(2)
      .sort_values("permits", ascending=False)
)

print(summary)