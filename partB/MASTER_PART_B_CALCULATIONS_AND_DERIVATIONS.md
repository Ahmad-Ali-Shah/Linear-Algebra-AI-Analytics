# Master Part B Calculations, Mathematical Derivations and Numerical Ledger
Project: Linear Algebra Semester Project (Fall 2026, FAST NUCES CS/EE)  
Student Roll Numbers: 25i-0817 (R1 = 250817) and 25I-1050 (R2 = 251050)  
Sum: S = R1 + R2 = 501867  
Variant: S mod 8 = 3 ("Men T20Is, 2019 to 2021")  
Seed: S mod 1000 = 867  
Dataset: `data/variant_3/batters.csv` (150 batters, sampled to N = 140, 12 standardized features)

---

## 1. Task B0: Data Ingestion, Sampling and Standardization

### 1.1 Sampling and Standardization Pipeline
1. Load `data/variant_3/batters.csv` containing 150 batters who faced at least 120 balls.
2. Sample exactly 140 batters using `batters.sample(n=140, random_state=867)`.
3. Select the 12 continuous features:
   `strike_rate`, `average`, `balls_per_inns`, `boundary_pct`, `dot_pct`, `singles_pct`, `six_share`, `boundary_run_pct`, `powerplay_ball_pct`, `death_ball_pct`, `not_out_pct`, `thirty_plus_pct`.
4. Standardize each column to zero sample mean and unit sample variance:
   mu_j = (1 / n) * sum_{i=1}^n X_{i,j}
   sigma_j = sqrt((1 / (n - 1)) * sum_{i=1}^n (X_{i,j} - mu_j)^2)
   Z_{i,j} = (X_{i,j} - mu_j) / sigma_j
5. Sample Covariance Matrix:
   C = (1 / (n - 1)) * (Z.T @ Z) in R^{12 x 12}
   Total Variance = trace(C) = sum_{j=1}^{12} Var(Z_j) = 12.000000

#### Class Distribution Across Sampled 140 Batters:
- `top` order (position <= 2.5): 50 batters
- `middle` order (position 2.5 to 5.0): 76 batters
- `lower` order (position > 5.0): 14 batters

---

## 2. Task B1: The Rayleigh Quotient Spectrum and Numerical Properties

### 2.1 Rayleigh Quotient Definition and Courant-Fischer Bounds
For real symmetric matrix C and non-zero vector x in R^{12}:
R(C, x) = (x.T @ C @ x) / (x.T @ x)

Spectral Theorem bounds:
lambda_min <= R(C, x) <= lambda_max
where:
lambda_min = lambda_1 = 0.001252
lambda_max = lambda_12 = 3.768481

### 2.2 10,000 Random Unit Vector Sampling Results
Generating 10,000 vectors x_k on S^{11}:
- Empirical Minimum R(C, x): 0.055232 >= lambda_min (0.001252)
- Empirical Maximum R(C, x): 3.319951 <= lambda_max (3.768481)
- Empirical Mean R(C, x): 1.000782 approx trace(C) / 12 = 1.000000
- Courant-Fischer bounds strictly confirmed across all 10,000 iterations.

### 2.3 Smallest Eigenvector (v_min) Loadings and Cricket Collinearity
Loadings for lambda_min = 0.001252:
- `strike_rate`: -0.6897
- `dot_pct`: -0.4799
- `boundary_pct`: +0.4579
- `singles_pct`: -0.2480
- `six_share`: +0.1337
- `boundary_run_pct`: -0.0625
- All other 6 features: approx 0.00 (< 0.02)

#### Explanation:
Strike rate measures runs per 100 balls. Every ball faced is approximately partitioned into a dot (0 runs), single (1 run), four (4 runs), or six (6 runs):
Runs approx 0 * dots + 1 * singles + 4 * fours + 6 * sixes
dot_pct + singles_pct + boundary_pct approx 100%
This structural algebraic dependency forces C to compress variance along this direction into an extremely small eigenvalue lambda_min = 0.001252.  
The dependency is inexact (lambda_min > 0) because running twos, threes, and overthrows are not captured as distinct features.

### 2.4 Quadratic Accuracy of the Rayleigh Quotient
Let (lambda, v) be an exact eigenpair with norm(v) = 1. For perturbed vector x = v + eps * w with norm(w) = 1:
R(C, v + eps * w) - lambda = eps^2 * (w.T @ C @ w - lambda) + O(eps^3)
Because nabla R(C, v) = 0 at any eigenvector, the first-order linear term in eps identically cancels.

#### Empirical Log-Log Regression:
Evaluating eps in [10^-8, 10^-1]:
Fitted Slope = 1.9997 (Theoretical expectation = 2.0000)
Proves that eigenvalue estimates derived from Rayleigh quotients double their precision relative to eigenvector estimates.

---

## 3. Task B2: Custom Eigensolvers Performance and Theory

### 3.1 Spectral Properties on Batter Covariance Matrix
- Dominant Eigenvalue lambda_1: 3.768481
- Subdominant Eigenvalue lambda_2: 3.479006
- Spectral Ratio: lambda_2 / lambda_1 = 0.923185
- Squared Ratio: (lambda_2 / lambda_1)^2 = 0.852271

### 3.2 Power Iteration Convergence Rate
- Eigenvector Error decay factor: abs(lambda_2 / lambda_1) = 0.923185
  Theoretical semilog slope: log10(0.923185) = -0.0347
  Empirical measured slope: -0.0338
- Eigenvalue Error decay factor: abs(lambda_2 / lambda_1)^2 = 0.852271
  Theoretical semilog slope: log10(0.852271) = -0.0694
  Empirical measured slope: -0.0675
- Confirms that the eigenvalue error decays at exactly twice the rate of the eigenvector error.

### 3.3 Rayleigh Quotient Iteration (RQI) Performance
Update step: solve (C - sigma_k * I) @ y_{k+1} = x_k with sigma_k = R(C, x_k).  
- Exhibits local cubic convergence O(norm(x_k - v_1)^3).
- Starting from perturbed vector with 40% subdominant component, RQI achieves machine precision floor (4.44e-16) in 4 iterations.

---

## 4. Task B3: PCA Variance Maximization and Scouting Map

### 4.1 Hotelling Deflation Algorithm
Deflation recurrence:
C^(1) = C
C^(m+1) = C^(m) - lambda_m * (v_m @ v_m.T)
Eliminates previously computed eigenmodes by mapping lambda_m to 0 while leaving all other eigenvalues and eigenvectors strictly invariant.

### 4.2 Top 3 Principal Components Spectrum

| Component | Eigenvalue (lambda_j) | EVR (%) | Cumulative EVR (%) | Cricket Tactical Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| PC1 | 3.768481 | 31.40% | 31.40% | Boundary Aggression: boundary %, boundary run %, strike rate |
| PC2 | 3.479006 | 28.99% | 60.40% | Strike Rotation vs Dots: dot % vs singles % and average |
| PC3 | 2.417643 | 20.15% | 80.54% | Innings Depth: balls faced per innings, 30+ score consistency |
| Total Top 3 | 9.665130 | 80.54% | 80.54% | Captures over 80.5% of total standardized variance |

### 4.3 Outlier Batters on PC1
- Extreme Positive (Aggressive boundary striker): R Satheesan (PC1 score = +6.06)
- Extreme Negative (Low boundary accumulator / anchor): Waqas Barkat (PC1 score = -4.80)

### 4.4 Parity Verification with scikit-learn PCA
- Direction alignment abs(cos(theta)):
  PC1: 0.9999999999999998
  PC2: 0.9999999999999999
  PC3: 1.0000000000000000
- EVR parity: Scratch [0.3140, 0.2899, 0.2015] vs Sklearn [0.3140, 0.2899, 0.2015]

---

## 5. Task B4: Fisher Linear Discriminant Analysis

### 5.1 Formulation as Generalized Rayleigh Quotient
J(w) = (w.T @ S_B @ w) / (w.T @ S_W @ w)
where:
- S_B in R^{12 x 12} is between-class scatter matrix
- S_W in R^{12 x 12} is within-class scatter matrix

### 5.2 Cholesky Reduction to Standard Eigenvalue Problem
1. Factorize within-class scatter: S_W = L @ L.T
2. Coordinate transform: u = L.T @ w <=> w = L^{-T} @ u
3. Symmetric transformed matrix: M = L^{-1} @ S_B @ L^{-T}
4. Computed without matrix inversion using custom forward substitution and back substitution.

### 5.3 Theoretical Rank Property and Exact Spectrum
Because there are K = 3 roles whose mean vectors sum to zero, rank(S_B) <= K - 1 = 2.
Exactly 2 non-zero eigenvalues exist:
- lambda_1 = 2.719583 (dominant role discriminant)
- lambda_2 = 0.477241 (secondary role discriminant)
- lambda_3 to lambda_12 = 0.000000 (< 1e-15, null space of dimension 10)

### 5.4 Parity with scikit-learn LinearDiscriminantAnalysis
- Discriminant 1 Alignment: abs(cos(theta_1)) = 1.0000000000000002
- Discriminant 2 Alignment: abs(cos(theta_2)) = 1.0000000000000000

---

## 6. Task B5: Spectral Graph Partitioning via Graph Laplacian

### 6.1 Bipartite Benchmark Setup
- Subset: N = 64 batters consisting of 50 `top` batters and 14 `lower` batters.
- Affinity matrix W constructed via k = 10 nearest neighbors.
- Graph Laplacian: L = D - W, where D is diagonal degree matrix.

### 6.2 Spectral Partitioning Metrics
- Trivial first eigenvalue: lambda_1 = 0.000000, eigenvector v_1 = (1 / sqrt(N)) * 1
- Fiedler eigenvalue (Algebraic Connectivity): lambda_2 = 1.2005
- Edge cuts across partition: 31 edges
- Unsupervised role classification accuracy: 96.88% (62 of 64 batters correctly partitioned without training labels)

### 6.3 Sensitivity & Graph Connectivity across k in {5, 10, 20}
- **Disconnection Check (Step 3)**:
  - Multiplicity of eigenvalue $0$ equals the number of connected components $c$.
  - At $k = 5$: Exactly 1 zero eigenvalue ($\lambda_1 = -5.8 \times 10^{-15} \approx 0, \lambda_2 = 0.2745 > 0$), confirming the graph is fully connected. No increment $5 \to 6$ was necessary.
  - At $k = 10$: Fully connected, $\lambda_2 = 1.2005 > 0$.
  - At $k = 20$: Fully connected, $\lambda_2 = 8.1055 > 0$.

| Parameter $k_{\text{req}}$ | $k_{\text{used}}$ | Status | Components ($c$) | Total Edges $|E|$ | $\lambda_2$ | Edges Cut | Cut % | Group Sizes $(|A|, |B|)$ | $\operatorname{RatioCut}$ | Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 5$** | 5 | Connected | 1 | 215 | **0.2745** | 14 | 6.51% | (47, 17) | **1.1214** | **95.31%** (61/64) |
| **$k = 10$** | 10 | Connected | 1 | 425 | **1.2005** | 31 | 7.29% | (48, 16) | **2.5833** | **96.88%** (62/64) |
| **$k = 20$** | 20 | Connected | 1 | 852 | **8.1055** | 224 | 26.29% | (35, 29) | **14.1241** | **73.44%** (47/64) |

### 6.4 Graph Topology & RatioCut Size Asymmetry Dynamics
1. **Structural Regimes**:
   - $k = 5$: Sparse, low connectivity ($\lambda_2 = 0.2745$), clean boundary ($14$ cuts), but fragile near disconnection.
   - $k = 10$: Optimal clustering, robust connectivity ($\lambda_2 = 1.2005$), minimal inter-cluster leakage ($31$ cuts), peak accuracy $96.88\%$.
   - $k = 20$: Over-smoothed, each lower batter forced into $20$ neighbors across the 14-node boundary, inducing cross-role bridging, cut explosion ($224$ cuts), and accuracy degradation to $73.44\%$.
2. **RatioCut Size Asymmetry**:
   - $\operatorname{RatioCut}(A, B) = \operatorname{cut}(A, B) (1/|A| + 1/|B|)$.
   - Size factor $S(A, B) = n / (|A|(n - |A|))$ is minimized when $|A| = |B| = 32$ ($S = 0.0625$).
   - For true ground truth ($50 : 14$), $S(48, 16) = 0.0833$ (a $33.3\%$ penalty).
   - Under dense graphs ($k=20$), cross-boundary edge noise overwhelms the spectral gap, forcing RatioCut toward a synthetic balanced partition ($(35, 29)$) rather than the natural cluster geometry. Moderately sparse graphs ($k=10$) allow the true $48 : 16$ cluster geometry to prevail.

---

## 7. Task B6: Cosine Vector Search and Semantic Retrieval

### 7.1 Algorithmic Retrieval
For query vector q and player vector p, cosine similarity is:
sim(q, p) = (q.T @ p) / (norm(q) * norm(p))

### 7.2 Empirical Query Results (Query Batter: DJ Mitchell, Middle Order, Index 27 = 867 mod 140)
Top 5 Similar Batters in 12D Feature Space:
1. H Klaasen (Role: middle): Similarity = 0.9185
2. HT Tector (Role: middle): Similarity = 0.7670
3. RR Pant (Role: middle): Similarity = 0.7614
4. SA Edwards (Role: lower): Similarity = 0.7413
5. GJ Delany (Role: middle): Similarity = 0.6952

Query Batter: Mohammad Rizwan (Role: top):
1. DA Warner (Role: top): Similarity = 0.9689
2. Jatinder Singh (Role: top): Similarity = 0.8623
3. JC Buttler (Role: top): Similarity = 0.8550
4. V Kohli (Role: middle): Similarity = 0.8540
5. BN Cooper (Role: middle): Similarity = 0.8513
