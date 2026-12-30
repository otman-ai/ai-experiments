import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

import modal
import json
from pathlib import Path


DIR = Path(__file__).parent
print(DIR)

volume = modal.Volume.from_name("model-weights")

experiments = ["1x64x2", "2x128x4", "4x256x6", "6x384x6", "8x512x8"]


for exp in experiments:
    path = f"{exp}/metrics.csv"

    with open(DIR / f"{exp}.csv", "wb") as f:
        for chunk in volume.read_file(path):
            f.write(chunk)

avg_loss_aggr = {"train":[], "valid":[], "exp":[]}
for exp in experiments:
    df = pd.read_csv(DIR / f"{exp}.csv")
    avg_loss_aggr["train"].append(df["train"].mean())
    avg_loss_aggr["valid"].append(df["valid"].mean())
    avg_loss_aggr["exp"].append(exp)


df = pd.DataFrame(avg_loss_aggr)


# Extract data
exp = df["exp"].to_numpy()
train = df["train"].to_numpy()
valid = df["valid"].to_numpy()

# Automatically match the number of experiments
x = np.arange(len(df))
width = 0.36

fig, ax = plt.subplots(figsize=(10, 5))

bars1 = ax.bar(x - width/2, train, width,
               label="Training", color="#3066BE")

bars2 = ax.bar(x + width/2, valid, width,
               label="Validation", color="#D66129")

# Display values
ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

# Customize
ax.set_xlabel("Model configuration (n_head n_embed n_layer)")
ax.set_ylabel("Loss")
ax.set_title("Training vs Validation Loss(Lower better) (1M Tokens)")
ax.set_xticks(x)
ax.set_xticklabels(exp)
ax.set_ylim(0, max(train.max(), valid.max()) * 1.15)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(DIR / "results.png", dpi=300)
plt.show()