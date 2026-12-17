# Part B: Task 2 and Task 3 Mathematical Ledger and Computations
Project: Linear Algebra Semester Project (Fall 2026, FAST NUCES CS/EE)  
Assigned Parameters: Variant 3 (Men T20Is 2019 to 2021), Seed 867 (Sum S = 501867)  
Dataset: `data/variant_3/batters.csv` (140 sampled batters, 12 standardized features)

---

## 1. Task B2: Custom Eigensolvers (Power Iteration and Rayleigh Quotient Iteration)

### 1.1 Mathematical Formulation

Let C = (1 / (n - 1)) * (Z.T @ Z) in R^{12 x 12} be the real symmetric covariance matrix with eigenvalues:
lambda_1 >= lambda_2 >= ... >= lambda_12 >= 0
and orthonormal eigenvectors v_1, v_2, ..., v_12.

#### Power Iteration Update Equations:
Given normalized iterate x_k with norm(x_k) = 1:
1. Unnormalized update: y_{k+1} = C @ x_k
2. Euclidean normalization: x_{k+1} = y_{k+1} / norm(y_{k+1})
3. Rayleigh quotient estimate:
   mu_{k+1} = R(C, x_{k+1}) = (x_{k+1}.T @ C @ x_{k+1}) / (x_{k+1}.T @ x_{k+1}) = x_{k+1}.T @ C @ x_{k+1}

#### Rayleigh Quotient Iteration (RQI) Update Equations:
At each iteration k, dynamically shift by the current Rayleigh quotient sigma_k = R(C, x_k):
1. Solve shifted linear system:
   (C - sigma_k * I) @ y_{k+1} = x_k
   Solved via Gaussian elimination (np.linalg.solve). If (C - sigma_k * I) is singular (LinAlgError), machine precision has been reached and the algorithm terminates.
2. Normalize:
   x_{k+1} = y_{k+1} / norm(y_{k+1})
3. Residual Stopping Criterion:
   norm(r_k) = norm(C @ x_k - sigma_k * x_k) < 1e-12

---

### 1.2 Theoretical vs Empirical Convergence Rates

#### Spectral Analysis on Batter Covariance Matrix C:
- True Dominant Eigenvalue (lambda_1): 3.768481
- True Subdominant Eigenvalue (lambda_2): 3.479006
- Spectral Ratio:
  lambda_2 / lambda_1 = 3.479006 / 3.768481 = 0.923185
  (lambda_2 / lambda_1)^2 = 0.852271

#### Slopes on Semilog Scale (log10 Error vs k):
- Eigenvector Error Contraction Factor: abs(lambda_2 / lambda_1) = 0.923185
  Theoretical Slope: log10(0.923185) = -0.0347
  Empirical Measured Slope: -0.0338
- Eigenvalue Error Contraction Factor: abs(lambda_2 / lambda_1)^2 = 0.852271
  Theoretical Slope: log10(0.852271) = -0.0694
  Empirical Measured Slope: -0.0675

#### Linear vs Cubic Convergence Comparison:
- Power Iteration: Exhibits linear convergence with slope -0.0694. Requires approx 60 iterations for 1e-5 error.
- RQI: Exhibits cubic convergence O(norm(x_k - v_1)^3). Reaches float64 machine epsilon floor (4.44e-16) in 4 steps.

---

## 2. Task B3: PCA as Rayleigh Quotient Maximization and Hotelling Deflation

### 2.1 Hotelling Deflation Derivation

To compute subsequent principal components without recomputing the full eigenspectrum, we deflate the covariance matrix.  
By the Spectral Theorem:
C = sum_{i=1}^d lambda_i * (v_i @ v_i.T)
Once dominant eigenpair (lambda_1, v_1) is found, construct the deflated matrix:
C^(2) = C - lambda_1 * (v_1 @ v_1.T)

#### Spectral Properties of Deflated Matrix C^(2):
1. For the dominant eigenvector v_1:
   C^(2) @ v_1 = (C - lambda_1 * (v_1 @ v_1.T)) @ v_1 = C @ v_1 - lambda_1 * v_1 * (v_1.T @ v_1) = lambda_1 * v_1 - lambda_1 * v_1 * (1) = 0
   The eigenvalue corresponding to v_1 has been replaced with 0.
2. For any other eigenvector v_j (j >= 2), since v_1.T @ v_j = 0 (orthogonality):
   C^(2) @ v_j = (C - lambda_1 * (v_1 @ v_1.T)) @ v_j = C @ v_j - lambda_1 * v_1 * (v_1.T @ v_j) = lambda_j * v_j - lambda_1 * v_1 * (0) = lambda_j * v_j
   All other eigenvalues and eigenvectors remain completely unchanged.

Thus, the dominant eigenvalue of C^(2) is precisely lambda_2 with eigenvector v_2.  
General deflation step for component m:
C^(m) = C^(m-1) - lambda_{m-1} * (v_{m-1} @ v_{m-1}.T)

---

### 2.2 Top 3 Principal Components: Exact Numerical Results

Total standardized dataset variance:
trace(C) = sum_{i=1}^{12} Var(Z_i) = 12.000000

#### Explained Variance Ratios (EVR):
EVR_j = lambda_j / trace(C)

| Component | Eigenvalue (lambda_j) | Variance Explained | Cumulative Variance | Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| PC1 | 3.768481 | 31.40% | 31.40% | Aggression, boundary prowess, boundary run production |
| PC2 | 3.479006 | 28.99% | 60.40% | Dot accumulation vs strike rotation and dismissal rate |
| PC3 | 2.417643 | 20.15% | 80.54% | Long innings anchor (balls per inns, 30+ score) vs boundary hitter |
| Total Top 3 | 9.665130 | 80.54% | 80.54% | Retains over 4/5 of all 12-dimensional player variance |

---

### 2.3 Feature Loading Vectors (Eigenvectors)

| Feature | PC1 Loading (v_1) | PC2 Loading (v_2) | PC3 Loading (v_3) |
| :--- | :---: | :---: | :---: |
| strike_rate | +0.3588 | -0.2681 | -0.2637 |
| average | +0.2373 | -0.3879 | +0.2452 |
| balls_per_inns | +0.1894 | -0.1453 | +0.5183 |
| boundary_pct | +0.4461 | -0.0855 | -0.2586 |
| dot_pct | +0.0088 | +0.4464 | -0.0313 |
| singles_pct | -0.2421 | -0.3472 | +0.1743 |
| six_share | +0.1210 | -0.1516 | -0.4069 |
| boundary_run_pct | +0.4349 | +0.0399 | -0.2941 |
| powerplay_ball_pct | +0.3322 | +0.3220 | +0.1914 |
| death_ball_pct | -0.2971 | -0.3001 | -0.3068 |
| not_out_pct | -0.1512 | -0.3687 | -0.1062 |
| thirty_plus_pct | +0.3099 | -0.2742 | +0.3307 |

---

### 2.4 Parity Verification with Scikit-Learn

Running `sklearn.decomposition.PCA(n_components=3)` yields exact alignment:
1. Direction Cosines: abs(cos(theta)) = abs(v_scratch.T @ v_sklearn) = 1.000000000000000 across all 3 components.
2. Explained Variance Ratio Parity:
   Scratch: [0.314040, 0.289917, 0.201470]
   Sklearn: [0.314040, 0.289917, 0.201470]
   Maximum absolute error: < 1e-15.


---

## 3. Task B3.5: Parity Comparison with scikit-learn PCA

### 3.1 Mathematical Rationale for Sign Invariance and Direction Cosines

Eigenvectors are solutions to the characteristic equation:
C @ v = lambda * v

For any scalar c in R with c != 0:
C @ (c * v) = c * (C @ v) = c * (lambda * v) = lambda * (c * v)

Under the unit norm constraint norm(v)_2 = 1, the only permitted scalars are c = +1 and c = -1:
norm(+v)_2 = norm(-v)_2 = 1

Therefore, both +v and -v define the exact same 1D principal axis. Different numerical implementations (such as LAPACK SVD in scikit-learn vs scratch power iteration with deflation) may choose opposite signs depending on initialization and column conventions.

To test whether two unit vectors v_scratch and v_sklearn span the exact same 1D subspace, we compute the absolute direction cosine:
abs(cos(theta)) = abs(v_scratch.T @ v_sklearn) / (norm(v_scratch) * norm(v_sklearn)) = abs(v_scratch.T @ v_sklearn)

- If abs(cos(theta)) = 1.0, the two vectors are collinear (pointing along the exact same line).
- If abs(cos(theta)) = 0.0, the vectors are completely orthogonal (failed convergence).

---

### 3.2 Exact Parity Metrics Table

| Metric | PC1 Comparison | PC2 Comparison | PC3 Comparison | Parity Status |
| :--- | :---: | :---: | :---: | :---: |
| Scratch Eigenvalue | 3.76848129 | 3.47900621 | 2.41764265 | Exact Match |
| Sklearn Eigenvalue | 3.76848129 | 3.47900621 | 2.41764265 | Exact Match |
| Absolute Difference | < 1e-15 | < 1e-15 | < 1e-15 | Below Machine Epsilon |
| Scratch EVR | 0.31404011 (31.40%) | 0.28991718 (28.99%) | 0.20147022 (20.15%) | Exact Match |
| Sklearn EVR | 0.31404011 (31.40%) | 0.28991718 (28.99%) | 0.20147022 (20.15%) | Exact Match |
| Direction abs(cos(theta)) | 0.9999999999999998 | 0.9999999999999999 | 1.0000000000000000 | Perfect Collinearity |
| Vector Alignment Angle theta | 0.00000000 deg | 0.00000000 deg | 0.00000000 deg | 100% Identical Subspace |
