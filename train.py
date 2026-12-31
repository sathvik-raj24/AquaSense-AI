
from src.model import load_data, train_models

train_df, test_df = load_data()

print("TRAINING DATA:", train_df.shape)
print("TESTING DATA:", test_df.shape)

print("\nTRAINING MISSING VALUES:")
print(train_df.isnull().sum())

print("\nTRAINING MODELS...\n")

results = train_models(
    train_df,
    test_df
)

print("\nMODEL COMPARISON\n")

for name, result in sorted(
    results.items(),
    key=lambda item: item[1]["validation_mae"]
):

    print(name)

    print(
        "Validation MAE:",
        round(result["validation_mae"], 5)
    )

    print(
        "Final Test MAE:",
        round(result["mae"], 5)
    )

    print(
        "Final Test RMSE:",
        round(result["rmse"], 5)
    )

    print(
        "Final Test R2:",
        round(result["r2"], 5)
    )

    print("-" * 45)


best_model = min(
    results,
    key=lambda name: results[name]["validation_mae"]
)

print("\nSELECTED MODEL:", best_model)
