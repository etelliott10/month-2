import pandas as pd

path = "data/zillow_utah_home_values.csv"
wide = pd.read_csv(path)

id_columns = [
    "RegionID", "SizeRank", "RegionName", "RegionType",
    "StateName", "State", "Metro", "CountyName",
]

housing = wide.melt(
    id_vars=id_columns,
    var_name="date",
    value_name="home_value",
)

housing["date"] = pd.to_datetime(housing["date"])
housing = housing.dropna(subset=["home_value"]).sort_values(
    ["RegionName", "date"]
)

housing.to_csv("data/utah_home_values_long.csv", index=False)

salt_lake = housing[housing["RegionName"] == "Salt Lake City"].copy()
salt_lake["previous_month_value"] = salt_lake["home_value"].shift(1)
# salt_lake["next_month_value"] = salt_lake["home_value"].shift(-1)
salt_lake["target_home_value"] = salt_lake["home_value"]
salt_lake["two_months_ago_value"] = salt_lake["home_value"].shift(2)
salt_lake["three_months_ago_value"] = salt_lake["home_value"].shift(3)
salt_lake["month"] = salt_lake["date"].dt.month


salt_lake = salt_lake.dropna()
salt_lake.to_csv("data/salt_lake_model_data.csv", index=False)
# print(salt_lake[["date", "previous_month_value", "next_month_value"]].tail())
print(salt_lake[["date", "previous_month_value", "target_home_value"]].tail())