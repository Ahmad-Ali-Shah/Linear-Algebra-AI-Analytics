# Master Part A: Calculations, Derivations, and Diagnostic Working
## Complete Technical Ledger for Variant 3 (Seed 867)

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Student Roll Numbers**: `25i-0817` and `25I-1050`  
> **Variant & Seed Calculation**:  
> $R_1 = 250817, R_2 = 251050 \implies S = 501867$  
> $\text{VARIANT} = 501867 \pmod 8 = \mathbf{3}$ ("Men's T20Is, 2019–2021")  
> $\text{SEED} = 501867 \pmod{1000} = \mathbf{867}$  
> **Data Slice**: 400 Innings (`innings.csv`), 150 Batters (`batters.csv`)

---

## 1. Task A1: Data Preparation, Preprocessing & Traps

### 1.1 Ingestion & Missing Value Filtering
* Raw shape of `innings.csv`: $(400, 16)$.
* Columns with missing values: `runs_10`, `wkts_10`, `fours_10`, `sixes_10`, `dots_10`, `extras_10`, `runs_last3`, `crr_10` all have exactly 1 missing value (Row index 329).
* **Cricket Meaning**: Match ID 1198478 (Netherlands vs Scotland, 19 Sept 2019). The Netherlands were bowled all out for 44 in only 9.3 overs ($< 10$ overs). Because the innings terminated before the 10th over was completed, no 10-over match state exists.
* **Action**: Dropped row 329. Clean data size: $N = 399$ complete innings. Dropped 5 identifier columns (`match_id`, `date`, `batting_team`, `bowling_team`, `venue`).

### 1.2 The Dummy Variable Trap (Task A1.3)
* One-hot encoding `period` into all 3 dummies: `d_early`, `d_middle`, `d_late`.
* Linear dependency identity: For every row, $d_{\text{early}} + d_{\text{middle}} + d_{\text{late}} = 1.0 = \mathbf{x}_{\text{intercept}}$.
* Matrix singular values: $\sigma_{\min}(X_{\text{3dummies}}) = \mathbf{9.3908 \times 10^{-15}} \approx 0$.
* **Conclusion**: Column rank deficiency makes $X^T X$ singular and non-invertible.
* **Resolution**: Drop one category (`early`), retaining only `middle` and `late`.

### 1.3 The Continuous Collinearity Trap (Task A1.4)
* Adding `crr_10` alongside `runs_10`:
  $$\text{crr\_10} = \frac{\text{runs\_10}}{10} = 0.1 \times \text{runs\_10}$$
* Matrix singular values: $\sigma_{\min}(X_{\text{with\_crr}}) = \mathbf{8.1370 \times 10^{-14}} \approx 0$.
* **Conclusion**: Exact scalar multiple creates column linearly dependent on `runs_10`.
* **Resolution**: Dropped `crr_10` from the feature matrix; preserved separately for Task A5 naive baseline. Clean matrix condition: $\sigma_{\min}(X_{\text{clean}}) = \mathbf{0.7617}$.

### 1.4 Train/Test Split & Zero-Leakage Standardization
* Partition: 80% Train ($n = 319$), 20% Test ($n_{\text{test}} = 80$) with `random_state=867`.
* Scaling formula strictly on training data:
  $$\mu_j = \frac{1}{n} \sum_{i=1}^n X_{i,j}, \quad \sigma_j = \sqrt{\frac{1}{n} \sum_{i=1}^n (X_{i,j} - \mu_j)^2}$$
  $$X_{\text{train, std}} = \frac{X_{\text{train}} - \mu}{\sigma}, \quad X_{\text{test, std}} = \frac{X_{\text{test}} - \mu}{\sigma}$$
* Final design matrices: $X_{\text{train}} \in \mathbb{R}^{319 \times 11}$, $X_{\text{test}} \in \mathbb{R}^{80 \times 11}$ with column of ones prepended for intercept $\beta_0$.

---

## 2. Task A2: Normal Equations Solver & SVD Conditioning

### 2.1 Derivation and Solver
* Objective: Minimize squared Euclidean loss $f(\theta) = \frac{1}{2} \|X\theta - y\|_2^2$.
* Gradient: $\nabla_\theta f(\theta) = X^T(X\theta - y) = \mathbf{0} \implies X^T X \theta = X^T y$.
* Solved via `np.linalg.solve(X.T @ X, X.T @ y)`:

| Parameter | Feature Name | Standardized Coefficient $\theta_j$ |
| :--- | :--- | :--- |
| $\theta_0$ | `intercept` | $+146.1944$ |
| $\theta_1$ | `runs_10` | $+26.5435$ |
| $\theta_2$ | `wkts_10` | $-4.7237$ |
| $\theta_3$ | `fours_10` | $-1.4394$ |
| $\theta_4$ | `sixes_10` | $-1.9203$ |
| $\theta_5$ | `dots_10` | $-2.5141$ |
| $\theta_6$ | `extras_10` | $-0.6001$ |
| $\theta_7$ | `runs_last3` | $+2.0417$ |
| $\theta_8$ | `won_toss` | $-1.5584$ |
| $\theta_9$ | `late` | $-0.4426$ |
| $\theta_{10}$ | `middle` | $+1.0346$ |

### 2.2 Condition Number Squaring Theorem
* Singular values of $X$: $\sigma_{\max}(X) = 35.1253$, $\sigma_{\min}(X) = 1.9153 \implies \kappa(X) = \frac{35.1253}{1.9153} = \mathbf{18.3393}$.
* Singular values of $X^T X$: $\sigma_{\max}(X^T X) = 1233.7888$, $\sigma_{\min}(X^T X) = 3.6684 \implies \kappa(X^T X) = \mathbf{336.3310}$.
* Verification:
  $$(\kappa(X))^2 = (18.339329)^2 = \mathbf{336.331005}$$
  $$\kappa(X^T X) = \mathbf{336.331005}$$
  $$\text{Discrepancy} = |(\kappa(X))^2 - \kappa(X^T X)| = \mathbf{3.9790 \times 10^{-12}}$$
* Performance Metrics:
  * Train: RMSE = $21.8435$, MAE = $17.5245$, $R^2 = 0.6666$
  * Test: RMSE = $21.4652$, MAE = $17.3527$, $R^2 = 0.6648$

---

## 3. Task A3: QR Decomposition & Back-Substitution

### 3.1 Custom Factorization
* Factored $X = QR$ using Modified Gram-Schmidt: $Q \in \mathbb{R}^{319 \times 11}$, $R \in \mathbb{R}^{11 \times 11}$ upper triangular.
* Factorization verification:
  $$\|Q^T Q - I_{11}\|_F = \mathbf{9.7836 \times 10^{-15}}$$
  $$\|QR - X\|_F = \mathbf{6.7578 \times 10^{-15}}$$

### 3.2 Back-Substitution & Parameter Parity
* System: $R\theta = Q^T y$. Solved column by column from $j = p-1$ down to $0$:
  $$\theta_j = \frac{b_j - \sum_{k=j+1}^{p-1} R_{j,k}\theta_k}{R_{j,j}}$$
* Equivalence check:
  $$\max_j |\theta_{\text{QR}, j} - \theta_{\text{NE}, j}| = \mathbf{1.1653 \times 10^{-12}}$$
  $$\|\theta_{\text{QR}} - \theta_{\text{NE}}\|_2 = \mathbf{1.7764 \times 10^{-12}}$$
  Both methods produce identical predictions to 12 decimal places.

---

## 4. Task A4: Gradient Descent Dynamics & Stability Analysis

### 4.1 Gradient & Hessian Formulations
* Normalized Loss: $f(\theta) = \frac{1}{2n} \|X\theta - y\|_2^2$.
* Gradient: $\nabla f(\theta) = \frac{1}{n} X^T(X\theta - y)$.
* Hessian: $H = \nabla^2 f(\theta) = \frac{1}{n} X^T X \in \mathbb{R}^{11 \times 11}$.
* Eigenvalues of Hessian:
  $$\lambda_{\max}(H) = \mathbf{3.8677}, \quad \lambda_{\min}(H) = \mathbf{0.0115}$$

### 4.2 Divergence Limit Theorem
* Error recursion: $e^{(t+1)} = (I - \eta H) e^{(t)}$.
* Contraction requires spectral radius $\rho(I - \eta H) < 1$:
  $$-1 < 1 - \eta \lambda_{\max} < 1 \implies \eta < \frac{2}{\lambda_{\max}} = \frac{2}{3.867676} = \mathbf{0.517101}$$
* Experimental Verification:
  * $\eta = 0.510 < \eta_{\text{crit}}$: Converges cleanly (loss drops to $238.57$).
  * $\eta = 0.520 > \eta_{\text{crit}}$: Oscillates and diverges ($e_t$ magnitude increases).
  * $\eta = 0.530 \gg \eta_{\text{crit}}$: Explosive numerical overflow (loss reaches $9.27 \times 10^8$ in 100 iterations).

### 4.3 Unstandardized vs Standardized Conditioning
* Unstandardized Hessian: $H_{\text{raw}} = \frac{1}{n} X_{\text{raw}}^T X_{\text{raw}}$.
  $$\lambda_{\max}(H_{\text{raw}}) = 53,235.8, \quad \lambda_{\min}(H_{\text{raw}}) = 0.01185$$
  $$\kappa(H_{\text{raw}}) = \mathbf{4,491,332.2}$$
* Standardized Hessian: $\kappa(H_{\text{std}}) = \mathbf{336.331}$.
* Condition number ratio: $\frac{4,491,332.2}{336.331} = \mathbf{13,363.7\times}$.
* **Takeaway**: Unstandardized gradient descent forms severe elongated ellipsoids, requiring an extremely tiny step size ($\eta < 3.75 \times 10^{-5}$) and taking $> 13,000\times$ more iterations to traverse zigzagging valleys.

---

## 5. Task A5: Master Benchmark Table & TV Projection Comparison

### 5.1 Benchmark Comparison Table

| Model / Method | Intercept & Key Coefficients | Max Diff vs Sklearn | Test MSE | Test RMSE | Test MAE | Test $R^2$ | Fitting Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Normal Equations** | $\beta_0 = 146.19, \beta_{\text{runs}} = 26.54, \beta_{\text{wkts}} = -4.72$ | $2.06 \times 10^{-12}$ | $460.7550$ | **$21.4652$** | $17.3527$ | **$0.6648$** | $0.096$ ms |
| **QR Factorization** | $\beta_0 = 146.19, \beta_{\text{runs}} = 26.54, \beta_{\text{wkts}} = -4.72$ | $1.24 \times 10^{-12}$ | $460.7550$ | **$21.4652$** | $17.3527$ | **$0.6648$** | $0.518$ ms |
| **Gradient Descent** | $\beta_0 = 146.19, \beta_{\text{runs}} = 26.54, \beta_{\text{wkts}} = -4.72$ | $8.45 \times 10^{-4}$ | $460.7552$ | **$21.4652$** | $17.3528$ | **$0.6648$** | $17.79$ ms |
| **`scikit-learn`** | $\beta_0 = 146.19, \beta_{\text{runs}} = 26.54, \beta_{\text{wkts}} = -4.72$ | $0.0000$ (Ref) | $460.7550$ | **$21.4652$** | $17.3527$ | **$0.6648$** | $2.02$ ms |
| **TV Projection** | *(None: Heuristic $20 \times \text{crr\_10}$)* | N/A | $906.8750$ | **$30.1144$** | $24.6625$ | **$0.3403$** | $0.054$ ms |

### 5.2 Superiority Over TV Broadcast
* **RMSE Improvement**: The linear algebra model beats the broadcast projection by:
  $$\Delta \text{RMSE} = 30.1144 - 21.4652 = \mathbf{8.6492\text{ runs}}$$
* **Explained Variance ($R^2$)**: Increases from $0.3403$ to $0.6648$ (nearly doubled).

### 5.3 Systematic TV Underprediction Bias
* Average test set error: $\overline{y_{\text{test}} - \hat{y}_{\text{TV}}} = \mathbf{+19.6125\text{ runs}}$.
* Underprediction frequency: In **80.0%** of matches (64 of 80), the TV broadcast projection fell short of the actual score.
* **Cricket Rationale**: TV projection assumes constant scoring ($20 \times \text{crr}_{10}$). In modern T20 cricket, teams score at ~6.5 to 7.0 rpo in the first 10 overs, but explode to 10.0 to 12.0+ rpo during overs 16–20 (death overs) when wickets are intact.

---

## 6. Task A6: Geometric Interpretation & Diagnostics

### 6.1 Numerical Residual Orthogonality
* Target vector norm: $\|y\|_2 = 2697.1077$
* Projection vector norm: $\|\hat{y}\|_2 = 2668.7419$
* Residual vector norm: $\|r\|_2 = 390.1369$
* Maximum dot product violation: $\max_j |\mathbf{x}_j^T r| = \mathbf{7.6879 \times 10^{-12}}$
* Direction cosine: $\cos(\phi_j) = \frac{\mathbf{x}_j^T r}{\|\mathbf{x}_j\| \|r\|} \approx 10^{-16} \implies \phi_j = \mathbf{90.0000^\circ}$.
* Pythagorean identity:
  $$\|y\|_2^2 = (2697.1077)^2 = 7,274,390.0000$$
  $$\|\hat{y}\|_2^2 + \|r\|_2^2 = (2668.7419)^2 + (390.1369)^2 = 7,122,183.1764 + 152,206.8236 = 7,274,390.0000$$
  $$\text{Energy Conservation Difference} = \mathbf{0.000000}$$

### 6.2 Curvature Diagnostics
* Residual vs Predicted plot exhibits a shallow quadratic U-shape and widening spread at $> 180$ runs (heteroscedasticity).
* Suggests that death-overs scoring is slightly non-linear, as boundary rates surge exponentially when teams have 7+ wickets in hand.

### 6.3 Physical Wicket Cost Conversion
* Standardized weight: $\beta_{\text{std, wkts}} = -4.7237$.
* Standard deviation: $\sigma_{\text{wkts}} = 1.4849$ wickets.
* Physical unstandardized rate:
  $$\beta_{\text{raw, wkts}} = \frac{-4.7237}{1.4849} = \mathbf{-3.1812\text{ runs per wicket}}$$
* **Sentence Completion**:  
  > **"In this slice, each wicket lost by the 10-over mark costs about 3.18 runs."**

### 6.4 Top 3 Features & Multicollinearity Sign Flip
* **Top 3 Features by Magnitude**:
  1. `runs_10`: $+26.5435$ (Primary foundation)
  2. `wkts_10`: $-4.7237$ (Wicket loss penalty)
  3. `dots_10`: $-2.5141$ (Wasted delivery penalty)
* **The Boundary Sign Flip**:
  * Marginal correlations: `fours_10` ($r = +0.5852$), `sixes_10` ($r = +0.5210$).
  * Regression coefficients: `fours_10` ($\beta = -1.4394$), `sixes_10` ($\beta = -1.9203$).
* **Mathematical Explanation**:
  $$\beta_j = \frac{\partial \hat{y}}{\partial x_j} \quad \text{holding all other features fixed}$$
  Because `runs_10` is already fixed in the model with $\beta = +26.54$, increasing boundaries while keeping total runs constant implies scoring fewer singles/doubles and facing more dot balls. In cricket, excessive boundary dependence paired with poor strike rotation indicates fragile batting lineups prone to collapse.
