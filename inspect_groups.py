
from scipy.io import loadmat
import numpy as np

data = loadmat(
    "data/raw/water_dataset.mat",
    simplify_cells=True
)

groups = data["location_group"]

print("LOCATION GROUP INFORMATION")
print("Overall type:", type(groups))
print("Overall shape:", np.shape(groups))
print("Complete contents:\n", groups)

print("\nINDIVIDUAL ELEMENTS")

for i, group in enumerate(groups):
    print(f"\nElement {i + 1}")
    print("Value:", group)
    print("Type:", type(group))
    print("Shape:", np.shape(group))
