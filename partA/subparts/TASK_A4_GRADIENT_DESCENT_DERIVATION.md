# Task A4: Gradient Descent Dynamics, Hessian Spectrum & Conditioning Analysis

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Theoretical Grounding**: David C. Lay, *Linear Algebra and Its Applications*, Chapter 7 (Sections 7.1, 7.2, & 7.3)  
> **Target**: Prove the theoretical divergence boundary $\eta_{\text{crit}} = \frac{2}{\lambda_{\max}(H)}$, explain why unstandardized features destroy convergence speed using the condition number $\kappa(H)$, and provide experimental verification.

---

## 1. Problem Formulation & Objective Function

Let training data have $n$ observations and $p$ features: $X \in \mathbb{R}^{n \times p}$, $y \in \mathbb{R}^n$.
The mean squared error loss function is defined as:
$$J(\theta) = \frac{1}{2n} \|X\theta - y\|_2^2 = \frac{1}{2n} (X\theta - y)^T (X\theta - y)$$

Expanding the quadratic form (Lay Section 7.2):
$$J(\theta) = \frac{1}{2} \theta^T \left( \frac{1}{n} X^T X \right) \theta - \frac{1}{n} y^T X \theta + \frac{1}{2n} y^T y$$

### Gradient and Hessian:
* **Gradient**:
  $$\nabla_\theta J(\theta) = \frac{1}{n} X^T (X\theta - y)$$
* **Hessian Matrix**:
  $$H = \nabla_\theta^2 J(\theta) = \frac{1}{n} X^T X$$
  Notice that $H$ is a symmetric, positive semidefinite matrix ($H = H^T \in \mathbb{R}^{p \times p}$).

---

## 2. Theoretical Derivation of the Divergence Boundary $\eta > \frac{2}{\lambda_{\max}(H)}$

### Step 1: The Error Dynamical System
Let $\theta^*$ denote the global analytical least-squares solution satisfying $\nabla J(\theta^*) = \mathbf{0}$, meaning:
$$\frac{1}{n} X^T X \theta^* = \frac{1}{n} X^T y \iff H \theta^* = \frac{1}{n} X^T y$$

The batch gradient descent update at iteration $t$ is:
$$\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t) = \theta_t - \eta \left( H \theta_t - \frac{1}{n} X^T y \right)$$

Define the error vector at step $t$ as $e_t = \theta_t - \theta^*$:
$$e_{t+1} = \theta_{t+1} - \theta^* = (\theta_t - \theta^*) - \eta \left( H \theta_t - H \theta^* \right)$$
$$\mathbf{e_{t+1} = (I - \eta H) e_t}$$

After $t$ iterations, the error evolves as:
$$e_t = (I - \eta H)^t e_0$$

### Step 2: Spectral Decoupling (Lay 7.1 Spectral Theorem)
Because $H$ is symmetric, by **Lay Section 7.1 Theorem 2 & 3**, there exists an orthogonal matrix $P$ ($P^T P = I$) such that:
$$H = P D P^T \quad \text{where } D = \operatorname{diag}(\lambda_1, \lambda_2, \dots, \lambda_p)$$
with real eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p > 0$.

Substitute $H = P D P^T$ into the iteration matrix:
$$(I - \eta H) = P I P^T - \eta P D P^T = P (I - \eta D) P^T$$
$$(I - \eta H)^t = P (I - \eta D)^t P^T$$

Now, project the error vector onto the orthonormal eigenvector basis (Lay Section 6.2 & 7.1) by defining $z_t = P^T e_t$:
$$\mathbf{z_{t+1} = (I - \eta D) z_t}$$

### Step 3: Eigenvalue-by-Eigenvalue Convergence
Because $D$ is diagonal, the $p$ coordinates decouple completely into 1D independent scalar equations:
$$z_{t, i} = (1 - \eta \lambda_i)^t z_{0, i} \quad \text{for } i = 1, 2, \dots, p$$

For the error to vanish ($z_{t, i} \to 0$ as $t \to \infty$) from any arbitrary initialization, the contraction factor must have magnitude strictly less than 1:
$$|1 - \eta \lambda_i| < 1 \quad \forall i \in \{1, \dots, p\}$$
$$-1 < 1 - \eta \lambda_i < 1$$
$$-2 < -\eta \lambda_i < 0$$
Since all eigenvalues $\lambda_i > 0$:
$$\eta \lambda_i < 2 \implies \mathbf{\eta < \frac{2}{\lambda_i}}$$

To guarantee convergence across *all* eigenspaces simultaneously, $\eta$ must be bounded by the most restrictive (largest) eigenvalue:
$$\mathbf{\eta_{\text{crit}} = \frac{2}{\lambda_{\max}(H)}}$$

* **If $\eta < \frac{2}{\lambda_{\max}(H)}$**: $|1 - \eta \lambda_i| < 1$ for all $i \implies$ **Convergence guaranteed**.
* **If $\eta > \frac{2}{\lambda_{\max}(H)}$**: For the first eigenvector axis, $1 - \eta \lambda_{\max} < -1 \implies |1 - \eta \lambda_{\max}| > 1 \implies$ **Exponential geometric divergence (explosion)**.

---

## 3. Why Feature Scale Destroys Convergence: The Condition Number $\kappa(H)$

### Geometric Meaning of $\kappa(H)$ (Lay Chapter 7.2 & 7.3)
The level curves of the quadratic loss surface $J(\theta)$ are hyper-ellipsoids with principal axes aligned along the eigenvectors of $H$ (Lay Section 7.2, Principal Axes Theorem).
The eccentricity (elongation) of the elliptical contours is given by the condition number:
$$\kappa(H) = \frac{\lambda_{\max}(H)}{\lambda_{\min}(H)}$$

### The Convergence Rate Formula:
When optimizing with the optimal step size $\eta^* = \frac{2}{\lambda_{\max} + \lambda_{\min}}$, the worst-case contraction factor per step is:
$$\rho = \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa(H) - 1}{\kappa(H) + 1}$$

* **When $\kappa(H) \approx 1$ (Well-conditioned, circular contours)**:
  $\rho \approx 0 \implies$ Error drops to zero in very few steps!
* **When $\kappa(H) \gg 1$ (Ill-conditioned, extremely narrow, steep valley)**:
  $$\rho = 1 - \frac{2}{\kappa(H) + 1} \approx 1 - \frac{2}{\kappa(H)}$$
  $\rho$ is nearly $1.000$, causing severe zig-zagging across the steep walls while crawling at an agonizingly slow pace along the flat valley floor.

---

## 4. Empirical Comparison: Standardized vs Unstandardized Features

### In our Cricket Dataset:
* `runs_10` spans $[18, 132]$ (variance $\approx 384$).
* `wkts_10` spans $[0, 7]$ (variance $\approx 2.2$).
* `won_toss` spans $\{0, 1\}$ (variance $\approx 0.25$).

Because eigenvalues scale with the diagonal entries of $X^T X$, features with massive scale (`runs_10` squared $\approx 10,000$) inflate $\lambda_{\max}$ into thousands, while binary features leave $\lambda_{\min}$ close to zero.

### Spectrum Comparison Table:

| Metric | Standardized System ($X_{\text{std}}$) | Unstandardized System ($X_{\text{raw}}$) | Practical Impact |
| :--- | :--- | :--- | :--- |
| **$\lambda_{\max}(H)$** | $3.8677$ | $6121.9301$ | $1,582\times$ larger scale |
| **$\lambda_{\min}(H)$** | $0.011500$ | $0.001362$ | Highly compressed floor |
| **Condition Number $\kappa(H)$** | **$336.33$** | **$4,494,362.30$** | **$13,363\times$ more distorted!** |
| **Max Stable Learning Rate $\eta_{\text{crit}}$** | **$0.5171$** | **$0.000327$** | Must drop learning rate by $1,580\times$ |
| **Step Contraction Factor $\rho$** | $0.9940$ | $0.99999955$ | Unstandardized barely moves |

### Experimental Results after 1,200 Gradient Descent Steps:
* **Theoretical Minimum Loss**: $J^* = 238.5686$
* **Standardized System ($\eta = 0.450$)**:
  - Final Loss: **$238.5686$** (Absolute error: $1.08 \times 10^{-5}$)
  - Status: **Fully converged to the Normal Equations solution.**
* **Unstandardized System ($\eta = 0.00030$)**:
  - Final Loss: **$256.8807$** (Absolute error: $+18.31$ runs)
  - Status: **Severely stalled in the elongated valley floor; would require over 500,000 steps to reach the optimum.**

---

## 5. Summary of Saved Artifacts
1. **Divergence Verification Script**: [`pythonCode/task_a4_step3.py`](file:///home/ahmad-ali/Downloads/linear%20algebra/pythonCode/task_a4_step3.py)
2. **Standardized vs Unstandardized Comparison Script**: [`pythonCode/task_a4_step4.py`](file:///home/ahmad-ali/Downloads/linear%20algebra/pythonCode/task_a4_step4.py)
3. **Loss Comparison Visualizations**:
   - [`pythonCode/task_a4_loss_curves.png`](file:///home/ahmad-ali/Downloads/linear%20algebra/pythonCode/task_a4_loss_curves.png)
   - [`pythonCode/task_a4_divergence_check.png`](file:///home/ahmad-ali/Downloads/linear%20algebra/pythonCode/task_a4_divergence_check.png)
   - [`pythonCode/task_a4_unstandardized_comparison.png`](file:///home/ahmad-ali/Downloads/linear%20algebra/pythonCode/task_a4_unstandardized_comparison.png)
