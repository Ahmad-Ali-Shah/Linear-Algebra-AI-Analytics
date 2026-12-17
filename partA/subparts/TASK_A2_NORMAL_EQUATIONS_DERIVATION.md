# Task A2: Rigorous Derivation of the Normal Equations

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Theoretical Grounding**: David C. Lay, *Linear Algebra and Its Applications*, Chapters 6 & 7  
> **Target**: Prove and derive $X^T X \theta = X^T y$ by minimizing the squared Euclidean norm $\|X\theta - y\|_2^2$, connecting algebraic expansion, geometric orthogonal projection, and multivariable matrix calculus.

---

## 1. Problem Formulation & Definitions

Let our dataset consist of $N$ observations and $p$ features (including the intercept column $\mathbf{1}$).

* **Design Matrix**: $X \in \mathbb{R}^{N \times p}$, where each row is an observation vector and each column is a feature vector:
  $$X = \begin{bmatrix} \mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \vdots \\ \mathbf{x}_N^T \end{bmatrix} = \begin{bmatrix} x_{1,0} & x_{1,1} & \cdots & x_{1,p-1} \\ x_{2,0} & x_{2,1} & \cdots & x_{2,p-1} \\ \vdots & \vdots & \ddots & \vdots \\ x_{N,0} & x_{N,1} & \cdots & x_{N,p-1} \end{bmatrix}$$
* **Parameter Vector**: $\theta \in \mathbb{R}^p$ (weights / regression coefficients).
* **Target Observation Vector**: $y \in \mathbb{R}^N$ (e.g., actual final cricket totals).
* **Predicted Vector**: $\hat{y} = X\theta \in \mathbb{R}^N$. Since $\hat{y}$ is a linear combination of the columns of $X$, $\hat{y} \in \operatorname{Col} X$.
* **Residual (Error) Vector**:
  $$r(\theta) = y - X\theta \in \mathbb{R}^N$$

In practical settings ($N \gg p$, e.g., $N = 319$ training innings, $p = 11$ features), the linear system $X\theta = y$ is **overdetermined** and inconsistent because $y \notin \operatorname{Col} X$. 

Therefore, we seek an optimal vector $\hat{\theta} \in \mathbb{R}^p$ that minimizes the squared Euclidean length of the residual vector.

---

## 2. Objective Function: The Squared $\ell_2$ Norm

By Lay Section 6.1 (Definition of Length and Norm), for any vector $v \in \mathbb{R}^N$:
$$\|v\|_2 = \sqrt{v \cdot v} = \sqrt{v^T v} \implies \|v\|_2^2 = v^T v = \sum_{i=1}^N v_i^2$$

Substituting $v = r(\theta) = X\theta - y$ (or $y - X\theta$):
$$\mathcal{L}(\theta) = \|X\theta - y\|_2^2 = (X\theta - y)^T (X\theta - y)$$

We want to find:
$$\hat{\theta} = \arg\min_{\theta \in \mathbb{R}^p} \mathcal{L}(\theta)$$

---

## 3. Derivation Path 1: Pure Algebraic Expansion & Matrix Calculus

### Step 1: Expand the Transpose Product
Using the properties of transpose $(A - B)^T = A^T - B^T$ and $(AB)^T = B^T A^T$ (Lay Section 2.1):
$$(X\theta - y)^T = (X\theta)^T - y^T = \theta^T X^T - y^T$$

Now, multiply out the terms:
$$\mathcal{L}(\theta) = (\theta^T X^T - y^T)(X\theta - y)$$
$$\mathcal{L}(\theta) = \theta^T X^T X \theta - \theta^T X^T y - y^T X \theta + y^T y$$

### Step 2: Simplify the Cross-Product Scalars
Examine the middle two terms:
* $\theta^T X^T y$ is a $(1 \times p)(p \times N)(N \times 1) = 1 \times 1$ scalar.
* $y^T X \theta$ is a $(1 \times N)(N \times p)(p \times 1) = 1 \times 1$ scalar.

Because the transpose of any $1 \times 1$ scalar equals itself ($c^T = c$):
$$(\theta^T X^T y)^T = y^T (X^T)^T (\theta^T)^T = y^T X \theta$$

Therefore, $\theta^T X^T y = y^T X \theta$. We combine them:
$$\mathcal{L}(\theta) = \theta^T (X^T X) \theta - 2 y^T X \theta + y^T y$$

Notice the structure of $\mathcal{L}(\theta)$ as a **quadratic form** (Lay Chapter 7.2):
* $\theta^T (X^T X) \theta$ is a quadratic form in $\theta$ with symmetric matrix $A = X^T X$.
* $- 2 (X^T y)^T \theta$ is a linear form in $\theta$.
* $y^T y = \|y\|_2^2$ is a constant scalar with respect to $\theta$.

---

### Step 3: Compute the Matrix Gradient $\nabla_\theta \mathcal{L}(\theta)$

We differentiate scalar $\mathcal{L}(\theta)$ with respect to column vector $\theta = [\theta_0, \theta_1, \dots, \theta_{p-1}]^T$:

$$\nabla_\theta \mathcal{L}(\theta) = \begin{bmatrix} \frac{\partial \mathcal{L}}{\partial \theta_0} \\ \frac{\partial \mathcal{L}}{\partial \theta_1} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial \theta_{p-1}} \end{bmatrix}$$

Applying the standard rules of matrix derivatives:
1. **Constant term**:
   $$\nabla_\theta (y^T y) = \mathbf{0}$$
2. **Linear term**: For any constant vector $a = X^T y$:
   $$\nabla_\theta (2 a^T \theta) = 2 a = 2 X^T y$$
   *(Proof coordinate-wise: $\frac{\partial}{\partial \theta_k} \sum_{j} a_j \theta_j = a_k$)*
3. **Quadratic term**: For any symmetric matrix $M = X^T X$:
   $$\nabla_\theta (\theta^T M \theta) = 2 M \theta = 2 (X^T X) \theta$$
   *(Proof coordinate-wise: $\theta^T M \theta = \sum_{i} \sum_{j} M_{ij} \theta_i \theta_j$. Because $M = M^T$, $\frac{\partial}{\partial \theta_k} (\theta^T M \theta) = 2 \sum_{j} M_{kj} \theta_j = 2 (M\theta)_k$)*

Combining these derivatives:
$$\nabla_\theta \mathcal{L}(\theta) = 2 X^T X \theta - 2 X^T y$$

---

### Step 4: First-Order Necessary Condition (Stationary Point)
To find the minimum, set the gradient vector to zero:
$$\nabla_\theta \mathcal{L}(\hat{\theta}) = \mathbf{0}$$
$$2 X^T X \hat{\theta} - 2 X^T y = \mathbf{0}$$
Divide by 2:
$$X^T X \hat{\theta} - X^T y = \mathbf{0}$$
$$\mathbf{X^T X \hat{\theta} = X^T y}$$

**These are the celebrated Normal Equations.**

---

### Step 5: Second-Order Sufficient Condition (Hessian Verification)
To guarantee that $\hat{\theta}$ is a strict global minimum (and not a maximum or saddle point), we inspect the Hessian matrix (second derivative):
$$\mathbf{H} = \nabla_\theta^2 \mathcal{L}(\theta) = \nabla_\theta (2 X^T X \theta - 2 X^T y) = 2 X^T X$$

From **Lay Section 7.2 (Quadratic Forms) and Supplementary Exercise 7.9**:
For any non-zero vector $z \in \mathbb{R}^p, z \neq \mathbf{0}$:
$$z^T (X^T X) z = (X z)^T (X z) = \|X z\|_2^2 \ge 0$$
* Since the columns of $X$ are linearly independent, $X z = \mathbf{0}$ if and only if $z = \mathbf{0}$ (definition of linear independence, Lay Section 1.7).
* Therefore, for all $z \neq \mathbf{0}$:
  $$z^T (X^T X) z = \|X z\|_2^2 > 0$$
* This proves that $X^T X$ is **strictly positive definite** ($X^T X \succ 0$).
* Hence, the Hessian $\mathbf{H} = 2 X^T X$ is positive definite everywhere, proving that $\mathcal{L}(\theta)$ is strictly convex and $\hat{\theta}$ is the **unique global minimum**.

---

## 4. Derivation Path 2: Geometric Proof via Lay Chapter 6 (Orthogonality & Subspaces)

This path provides the intuitive geometric proof favored in David C. Lay (Sections 6.3 & 6.5).

```
                      y (actual target in R^N)
                     /|
                    / |
                   /  |  residual vector r = y - Xθ̂
                  /   |  (perpendicular to Col X)
                 /    |
                /     ▼
               0------•-------------------- Col X (subspace in R^N)
                      ŷ = Xθ̂ = proj_{Col X}(y)
```

### Step 1: Subspace Projection (Lay Theorem 6.3.8 - Orthogonal Decomposition)
Let $W = \operatorname{Col} X = \{X\theta : \theta \in \mathbb{R}^p\} \subset \mathbb{R}^N$.
By the **Best Approximation Theorem** (Lay Section 6.3, Theorem 9):
The point in $W$ closest to $y$ is the orthogonal projection $\hat{y} = \operatorname{proj}_W y$.
That is:
$$\|y - \hat{y}\| < \|y - w\| \quad \text{for all } w \in W, w \neq \hat{y}$$

Because $\hat{y} \in W = \operatorname{Col} X$, there exists some vector $\hat{\theta} \in \mathbb{R}^p$ such that:
$$\hat{y} = X\hat{\theta}$$

### Step 2: The Orthogonality Condition
The residual vector is:
$$r = y - \hat{y} = y - X\hat{\theta}$$

By the Orthogonal Decomposition Theorem, $r \in W^\perp = (\operatorname{Col} X)^\perp$.
This means $r$ must be perpendicular to every column of $X$:
$$\mathbf{x}_j \cdot (y - X\hat{\theta}) = 0 \quad \text{for each column } j = 0, 1, \dots, p-1$$

In matrix form, grouping all column dot products together:
$$\begin{bmatrix} \mathbf{x}_0^T \\ \mathbf{x}_1^T \\ \vdots \\ \mathbf{x}_{p-1}^T \end{bmatrix} (y - X\hat{\theta}) = \begin{bmatrix} 0 \\ 0 \\ \vdots \\ 0 \end{bmatrix}$$

Notice that the left matrix is precisely $X^T$:
$$X^T (y - X\hat{\theta}) = \mathbf{0}$$

### Step 3: Fundamental Subspaces (Lay Theorem 6.1.3)
Recall Theorem 3 in Lay Section 6.1:
$$(\operatorname{Col} X)^\perp = \operatorname{Nul} X^T$$
Since the residual $r = (y - X\hat{\theta}) \in (\operatorname{Col} X)^\perp$, it must belong to $\operatorname{Nul} X^T$.
Therefore:
$$X^T (y - X\hat{\theta}) = \mathbf{0}$$
Distributing $X^T$:
$$X^T y - X^T X \hat{\theta} = \mathbf{0} \implies \mathbf{X^T X \hat{\theta} = X^T y}$$

---

## 5. Existence and Uniqueness of the Solution (Lay Section 6.5, Theorem 14)

### Theorem (Invertibility of the Normal Equations Matrix):
Let $X$ be an $N \times p$ matrix. The following statements are logically equivalent:
1. The equation $X\theta = y$ has a unique least-squares solution $\hat{\theta}$ for each $y \in \mathbb{R}^N$.
2. The columns of $X$ are **linearly independent**.
3. The $p \times p$ matrix $X^T X$ is **invertible** ($\det(X^T X) \neq 0$).
4. The unique solution is:
   $$\hat{\theta} = (X^T X)^{-1} X^T y$$

### Proof of Equivalent Statement (2 $\iff$ 3):
* **Assume columns of $X$ are linearly independent**:
  Suppose $(X^T X) v = \mathbf{0}$ for some $v \in \mathbb{R}^p$.
  Multiply on the left by $v^T$:
  $$v^T (X^T X) v = 0 \implies (X v)^T (X v) = 0 \implies \|X v\|_2^2 = 0 \implies X v = \mathbf{0}$$
  Since the columns of $X$ are linearly independent, the only solution to $X v = \mathbf{0}$ is $v = \mathbf{0}$.
  Therefore, $\operatorname{Nul}(X^T X) = \{\mathbf{0}\}$.
  By the Invertible Matrix Theorem (Lay Section 2.3), since $X^T X$ is a square $p \times p$ matrix with a trivial null space, $X^T X$ is **invertible**.
* **Conversely**, if $X^T X$ is invertible, $X v = \mathbf{0} \implies X^T X v = \mathbf{0} \implies v = (X^T X)^{-1} \mathbf{0} = \mathbf{0}$, meaning the columns of $X$ are linearly independent. $\blacksquare$

---

## 6. SVD Connection & Conditioning (Lay Chapter 7.4)

Let $X = U \Sigma V^T$ be the Singular Value Decomposition of $X$.
Then:
$$X^T X = (U \Sigma V^T)^T (U \Sigma V^T) = V \Sigma^T U^T U \Sigma V^T = V (\Sigma^T \Sigma) V^T$$
Since $U^T U = I_N$, the eigenvalues of the symmetric matrix $X^T X$ are the squares of the singular values of $X$:
$$\lambda_i(X^T X) = \sigma_i(X)^2$$

### The Condition Number Trap:
$$\kappa(X^T X) = \frac{\lambda_{\max}(X^T X)}{\lambda_{\min}(X^T X)} = \frac{\sigma_{\max}(X)^2}{\sigma_{\min}(X)^2} = (\kappa(X))^2$$

* **If $X$ has collinearity** (e.g. Trap 1 with 3 dummies or Trap 2 with `crr_10`):
  $\sigma_{\min}(X) \approx 0 \implies \sigma_{\min}(X^T X) \approx 0 \implies \kappa(X^T X) \to \infty$.
  The matrix becomes singular, leading to catastrophic numerical failure.
* **With clean features**:
  $\sigma_{\min}(X) = 0.7617 > 0 \implies X^T X$ is well-conditioned and strictly positive definite, allowing a stable, unique solution!
