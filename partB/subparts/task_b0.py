import os
import sys
import numpy as np
import pandas as pd

seed = 867
np.random.seed(seed)

dataPath = "data/variant_3/batters.csv"
rawBattersDf = pd.read_csv(dataPath)

battersDf = rawBattersDf.sample(n=140, random_state=seed).reset_index(drop=True)

featureCols = [
    "strike_rate", "average", "balls_per_inns", "boundary_pct",
    "dot_pct", "singles_pct", "six_share", "boundary_run_pct",
    "powerplay_ball_pct", "death_ball_pct", "not_out_pct", "thirty_plus_pct"
]

playerNames = battersDf["player"].values
inningsCounts = battersDf["innings"].values
roles = battersDf["role"].values

X = battersDf[featureCols].values
mu = np.mean(X, axis=0)
sigma = np.std(X, axis=0, ddof=1)
Z = (X - mu) / sigma

numSamples = len(Z)
C = (1.0 / (numSamples - 1)) * (Z.T @ Z)

print("Task B.0 Batter Sampling and Standardization")
print(f"  B.0.1 Raw Batters Loaded: {len(rawBattersDf)} batters (faced >= 120 balls)")
print(f"  B.0.2 Sampled Batters: {len(battersDf)} (Sampled with Seed: {seed})")
print(f"  B.0.3 Standardized Feature Matrix Shape: {Z.shape}")
print(f"  B.0.4 Covariance Matrix C Shape: {C.shape}")

print("\n  B.0.5 Role Distribution in Sampled 140 Batters:")
roleCounts = battersDf["role"].value_counts()
for rName, rCnt in roleCounts.items():
    print(f"        {rName:10s} : {rCnt}")

print("\n  B.0.6 Summary Statistics of Continuous Features (First 4 Features):")
statsSlice = battersDf[featureCols[:4]].describe().T[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]
print(statsSlice.to_string())
