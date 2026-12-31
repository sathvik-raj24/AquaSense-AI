
from scipy.io import loadmat
import numpy as np

data = loadmat(
    "data/raw/water_dataset.mat",
    simplify_cells=True
)

for name in ["X_tr", "X_te", "Y_tr", "Y_te"]:
    value = data[name]

    print("\n", name)
    print("Overall shape:", np.shape(value))

    if name.startswith("X"):
        print("First time-step shape:", np.shape(value[0]))
        print("First observation:", value[0][0])
    else:
        print("Minimum:", np.min(value))
        print("Maximum:", np.max(value))

print("\nNumber of features:", len(data["features"]))
print("Number of locations:", len(data["location_ids"]))
