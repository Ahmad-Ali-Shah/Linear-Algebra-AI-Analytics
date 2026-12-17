# Task A6: Residual Orthogonality, Geometric Projections & Diagnostics

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Theoretical Grounding**: David C. Lay, *Linear Algebra and Its Applications*, Chapter 6 (Sections 6.1, 6.2, 6.3, & 6.5)  
> **Target**: Rigorous step-by-step mathematical proof, exact dot product calculations, Pythagorean energy conservation check, geometric interpretation of $X^T r \approx \mathbf{0}$, physical wicket cost conversion, and multicollinearity boundary sign flip analysis.

---

## 1. Mathematical Definitions and Formulas

Let training data consist of $n = 319$ match observations across $p = 11$ feature columns:
* **Feature Design Matrix**: $X \in \mathbb{R}^{n \times p}$, with columns $[\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{p-1}]$.
* **Target Observation Vector**: $y \in \mathbb{R}^n$ (final cricket totals).
* **Fitted Least-Squares Parameter Vector**: $\hat{\theta} \in \mathbb{R}^p$.
* **Orthogonal Projection Vector**: $\hat{y} = X\hat{\theta} \in \operatorname{Col} X$.
* **Residual Vector**: $r = y - \hat{y} = y - X\hat{\theta} \in \mathbb{R}^n$.

### The Orthogonality Condition:
By **David C. Lay Section 6.1 (Definition of Orthogonality)**:
Two vectors $u$ and $v$ in $\mathbb{R}^n$ are orthogonal if and only if their inner product (dot product) is zero:
$$u \cdot v = u^T v = 0$$

For the residual vector $r$ to be orthogonal to the entire subspace $\operatorname{Col} X$, it must be perpendicular to every basis vector (column) of $X$:
$$\mathbf{x}_j \cdot r = \mathbf{x}_j^T r = \sum_{i=1}^n X_{i,j} r_i = 0 \quad \text{for each } j = 0, 1, \dots, p-1$$

In unified matrix notation, stacking all $p$ column dot products:
$$X^T r = \begin{bmatrix} \mathbf{x}_0^T \\ \mathbf{x}_1^T \\ \vdots \\ \mathbf{x}_{p-1}^T \end{bmatrix} r = \begin{bmatrix} \mathbf{x}_0^T r \\ \mathbf{x}_1^T r \\ \vdots \\ \mathbf{x}_{p-1}^T r \end{bmatrix} = \mathbf{0}$$

---

## 2. Step-by-Step Numerical Calculation (11 Columns)

We evaluate $\mathbf{x}_j^T r$ on our training set ($n = 319$):
* Norm of target vector: $\|y\|_2 = 2697.1077$
* Norm of prediction vector: $\|\hat{y}\|_2 = 2668.7419$
* Norm of residual vector: $\|r\|_2 = 390.1369$

### Column Dot Products and Direction Cosines:
$$\cos(\phi_j) = \frac{\mathbf{x}_j \cdot r}{\|\mathbf{x}_j\|_2 \|r\|_2}$$

| Column Index $j$ | Feature Name | Inner Product $\mathbf{x}_j^T r$ | Direction Cosine $\cos(\phi_j)$ | Numerical Status |
| :--- | :--- | :--- | :--- | :--- |
| **Col 0** | `intercept` | $-7.8160 \times 10^{-13}$ | $-1.1217 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 1** | `runs_10` | $-7.6879 \times 10^{-12}$ | $-1.1033 \times 10^{-15}$ | Perpendicular ($90^\circ$) |
| **Col 2** | `wkts_10` | $-6.0041 \times 10^{-13}$ | $-8.6166 \times 10^{-17}$ | Perpendicular ($90^\circ$) |
| **Col 3** | `fours_10` | $+4.6363 \times 10^{-12}$ | $+6.6536 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 4** | `sixes_10` | $-3.6127 \times 10^{-12}$ | $-5.1846 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 5** | `dots_10` | $-6.4460 \times 10^{-13}$ | $-9.2507 \times 10^{-17}$ | Perpendicular ($90^\circ$) |
| **Col 6** | `extras_10` | $+3.0820 \times 10^{-12}$ | $+4.4230 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 7** | `runs_last3` | $+6.6258 \times 10^{-12}$ | $+9.5088 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 8** | `won_toss` | $+3.7481 \times 10^{-13}$ | $+5.3790 \times 10^{-17}$ | Perpendicular ($90^\circ$) |
| **Col 9** | `late` | $+4.1434 \times 10^{-12}$ | $+5.9462 \times 10^{-16}$ | Perpendicular ($90^\circ$) |
| **Col 10** | `middle` | $+7.4922 \times 10^{-12}$ | $+1.0752 \times 10^{-15}$ | Perpendicular ($90^\circ$) |

* **Maximum Dot Product Violation**: $\max_j |\mathbf{x}_j^T r| = \mathbf{7.6879 \times 10^{-12}}$
* **Total Vector Norm $\|X^T r\|_2$**: $\mathbf{1.4896 \times 10^{-11}}$
* **Cosine Angle**: $\cos(\phi_j) \approx 10^{-16} \implies \phi_j = 90.00000000000000^\circ$ (Exact right angle to machine precision).

---

## 3. The Pythagorean Theorem Check (Lay Section 6.1, Theorem 2)

By **Lay Theorem 6.1.2**: Two vectors $u$ and $v$ are orthogonal if and only if $\|u + v\|^2 = \|u\|^2 + \|v\|^2$.
Because $y = \hat{y} + r$ and $\hat{y} \perp r$:
$$\|y\|_2^2 = \|\hat{y}\|_2^2 + \|r\|_2^2$$

Evaluating our numbers:
* $\|y\|_2^2 = (2697.1077)^2 = \mathbf{7,274,390.0000}$
* $\|\hat{y}\|_2^2 + \|r\|_2^2 = (2668.7419)^2 + (390.1369)^2 = 7,122,183.1764 + 152,206.8236 = \mathbf{7,274,390.0000}$
* **Difference**: $|\|y\|^2 - (\|\hat{y}\|^2 + \|r\|^2)| = \mathbf{0.000000}$ (Exact energy conservation).

---

## 4. Geometric Interpretation in Terms of Orthogonal Projection

```
                           y (Actual match scores in R^319)
                          /|
                         / |
                        /  |  Residual vector r = y - ŷ
                       /   |  Length = ||r|| = 390.14
                      /    |  (Perpendicular at 90 deg to Col X)
                     /     |
                    /      ▼
                   0-------•----------------------------- Col X (11D Subspace)
                           ŷ = Xθ̂ = proj_{Col X}(y)
                           Length = ||ŷ|| = 2668.74
```

1. **The Subspace of Predictions**:
   The columns of $X$ span an 11 dimensional flat subspace $\operatorname{Col} X$ inside the 319 dimensional observation space $\mathbb{R}^{319}$. Every linear combination $X\theta$ must lie flat inside this subspace.
2. **The Orthogonal Decomposition Theorem (Lay Theorem 6.3.8)**:
   Any vector $y \in \mathbb{R}^n$ can be uniquely written as:
   $$y = \hat{y} + z \quad \text{where } \hat{y} \in \operatorname{Col} X \text{ and } z \in (\operatorname{Col} X)^\perp$$
3. **The Best Approximation Theorem (Lay Theorem 6.3.9)**:
   The unique closest point in $\operatorname{Col} X$ to $y$ is the orthogonal projection $\hat{y} = \operatorname{proj}_{\operatorname{Col} X}(y)$.  
   The residual vector $r = y - \hat{y}$ represents the shortest distance from $y$ down to the subspace floor.
4. **Fundamental Subspaces (Lay Theorem 6.1.3)**:
   Because the shortest geometric path to a flat subspace drops at a 90 degree right angle, $r \in (\operatorname{Col} X)^\perp$.  
   By Lay Theorem 6.1.3, $(\operatorname{Col} X)^\perp = \operatorname{Nul} X^T$.  
   Therefore, multiplying by $X^T$ annihilates the residual:
   $$X^T r = \mathbf{0}$$
   This is the exact geometric reason why the Normal Equations work.

---

## 5. Converting Wickets Back to Original Units (Task A6.3)

In our standardized regression model, features were scaled using training mean $\mu_j$ and sample standard deviation $\sigma_j$:
$$z_j = \frac{x_j - \mu_j}{\sigma_j}$$

The regression model expresses predicted score as:
$$\hat{y} = \beta_0 + \sum_{j=1}^p \beta_{\text{std}, j} z_j = \beta_0 + \sum_{j=1}^p \beta_{\text{std}, j} \left( \frac{x_j - \mu_j}{\sigma_j} \right)$$

Taking the partial derivative with respect to the raw, unstandardized feature $x_j$:
$$\beta_{\text{raw}, j} = \frac{\partial \hat{y}}{\partial x_j} = \frac{\beta_{\text{std}, j}}{\sigma_j}$$

### Numerical Calculation for `wkts_10`:
* Fitted standardized coefficient: $\beta_{\text{std, wkts}} = \mathbf{-4.7237}$
* Training standard deviation: $\sigma_{\text{wkts}} = \mathbf{1.4849\text{ wickets}}$
* Physical unstandardized rate of change:
  $$\beta_{\text{raw, wkts}} = \frac{-4.7237}{1.4849} = \mathbf{-3.1812\text{ runs per wicket}}$$

### Sentence Completion:
> **"In this slice, each wicket lost by the 10-over mark costs about 3.18 runs."**

### Cricket Intuition:
Losing a wicket by the 10th over depresses the final projected total by approximately 3.18 runs. In international Men's T20 cricket, top-order batters maintain higher strike rates. Losing wickets forces incoming middle-order batters to spend balls consolidating rather than attacking, directly reducing boundary output in middle overs.

---

## 6. Top 3 Features & Boundary Multicollinearity Sign Flip (Task A6.4)

### Top 3 Features by Absolute Coefficient Value:
Ranking the standardized feature weights (excluding intercept $\beta_0 = 146.19$):
1. **`runs_10`**: $\beta = \mathbf{+26.5435}$ (Dominant positive predictor)
2. **`wkts_10`**: $\beta = \mathbf{-4.7237}$ (Second largest magnitude, strong penalty)
3. **`dots_10`**: $\beta = \mathbf{-2.5141}$ (Third largest magnitude, ball-wasting penalty)

### Plain English Interpretation:
* **`runs_10` (+26.54)**: For every one standard deviation increase in runs scored by over 10 (~19.6 runs), the projected final score increases by 26.54 runs. This reflects the direct linear accumulation of runs.
* **`wkts_10` (-4.72)**: For every standard deviation increase in wickets lost (~1.48 wickets), final score drops by 4.72 runs. More wickets down severely limits death-over aggression.
* **`dots_10` (-2.51)**: For every standard deviation increase in dot balls (~7.4 balls), final score drops by 2.51 runs. Dot balls represent wasted deliveries where the batting team failed to rotate strike.

### The Boundary Sign Flip Paradox:
* **Marginal Correlation (Univariate)**:
  * `fours_10`: $r = \mathbf{+0.5852}$ (Strong positive correlation with final total)
  * `sixes_10`: $r = \mathbf{+0.5210}$ (Strong positive correlation with final total)
* **Multiple Regression Coefficients**:
  * `fours_10`: $\beta = \mathbf{-1.4394}$ (**Negative sign**)
  * `sixes_10`: $\beta = \mathbf{-1.9203}$ (**Negative sign**)

### Why Did the Sign Flip? (Linear Algebra & Cricket Explanation):
1. **Partial Derivative Definition**:
   In multiple linear regression, each coefficient $\beta_j$ represents the partial derivative $\frac{\partial \hat{y}}{\partial x_j}$ **holding all other features constant**.
2. **Fixed Total Runs**:
   The feature `runs_10` is already in the regression model with a massive positive weight ($\beta = +26.54$). Therefore, the regression evaluates the effect of increasing boundaries **while holding total runs at 10 overs fixed**.
3. **Cricket Strike Rotation vs Boundary Reliance**:
   Suppose two teams both have 75 runs at the 10-over mark (`runs_10 = 75` fixed).
   * **Team A (Boundary-Heavy)**: Scored 75 runs by hitting 7 fours and 3 sixes (46 runs from boundaries). To end up with only 75 runs total, they scored only 29 runs off the other balls, which implies a very high number of dot balls and poor strike rotation.
   * **Team B (Strike Rotators)**: Scored 75 runs with 3 fours and 1 six (18 runs from boundaries), but scored 57 runs from active 1s and 2s, facing very few dot balls.
   In cricket, Team B's batting lineup possesses superior depth, consistency, and active running between wickets. Team A's boundary dependence makes them vulnerable to sudden collapses when boundaries dry up in the death overs.
   Therefore, **controlling for total runs scored**, scoring those runs through boundary reliance rather than strike rotation slightly reduces projected final total.
