# Task A3: Mathematical Derivation & Back-Substitution Solver

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Theoretical Grounding**: David C. Lay, *Linear Algebra and Its Applications*, Chapter 6 (Sections 6.4 & 6.5)  
> **Target**: Prove how QR factorization transforms the inconsistent system $X\theta = y$ into an upper-triangular system $R\theta = Q^T y$, derive the back-substitution algorithm, and report numerical verification metrics.

---

## 1. QR Decomposition Theorem (Lay Section 6.4, Theorem 12)

### Theorem Statement:
If $X$ is an $m \times n$ matrix with linearly independent columns ($m \ge n$), then $X$ can be factored as:
$$X = Q R$$
where:
* $Q \in \mathbb{R}^{m \times n}$ has **orthonormal columns**:
  $$Q^T Q = I_n$$
* $R \in \mathbb{R}^{n \times n}$ is an **upper-triangular invertible matrix** with positive diagonal entries ($r_{ii} > 0$).

---

## 2. Deriving the Upper-Triangular System $R\theta = Q^T y$ (Lay Section 6.5, Theorem 15)

Recall the Normal Equations from Task A2:
$$X^T X \theta = X^T y$$

Substitute the QR factorization $X = QR$ into both sides of the Normal Equations:
$$(QR)^T (QR) \theta = (QR)^T y$$

Using the transpose product rule $(AB)^T = B^T A^T$:
$$(R^T Q^T)(Q R) \theta = R^T Q^T y$$
$$R^T (Q^T Q) R \theta = R^T Q^T y$$

Because $Q$ has orthonormal columns, $Q^T Q = I_n$:
$$R^T I_n R \theta = R^T Q^T y$$
$$R^T R \theta = R^T Q^T y$$

Since $R$ is upper-triangular with positive diagonal entries ($r_{ii} > 0$), $\det(R) = \prod_{i=1}^n r_{ii} \neq 0$. Thus $R$ is invertible, which implies $R^T$ is also invertible.

Multiplying both sides on the left by $(R^T)^{-1}$:
$$(R^T)^{-1} R^T R \theta = (R^T)^{-1} R^T Q^T y$$
$$\mathbf{R \theta = Q^T y}$$

---

## 3. Back-Substitution Algorithm from Scratch

Because $R$ is upper-triangular, the matrix equation $R\theta = b$ (where $b = Q^T y \in \mathbb{R}^n$) expands into a triangular system:

$$\begin{bmatrix}
r_{0,0} & r_{0,1} & r_{0,2} & \cdots & r_{0,n-1} \\
0       & r_{1,1} & r_{1,2} & \cdots & r_{1,n-1} \\
0       & 0       & r_{2,2} & \cdots & r_{2,n-1} \\
\vdots  & \vdots  & \vdots  & \ddots & \vdots    \\
0       & 0       & 0       & \cdots & r_{n-1,n-1}
\end{bmatrix}
\begin{bmatrix}
\theta_0 \\ \theta_1 \\ \theta_2 \\ \vdots \\ \theta_{n-1}
\end{bmatrix}
=
\begin{bmatrix}
b_0 \\ b_1 \\ b_2 \\ \vdots \\ b_{n-1}
\end{bmatrix}$$

### Step-by-Step Backward Recurrence:
1. **Base Case (last row $i = n - 1$)**:
   $$r_{n-1,n-1} \theta_{n-1} = b_{n-1} \implies \theta_{n-1} = \frac{b_{n-1}}{r_{n-1,n-1}}$$
2. **General Backward Step ($i = n - 2, n - 3, \dots, 0$)**:
   $$r_{i,i} \theta_i + \sum_{j=i+1}^{n-1} r_{i,j} \theta_j = b_i$$
   $$\theta_i = \frac{b_i - \sum_{j=i+1}^{n-1} r_{i,j} \theta_j}{r_{i,i}}$$

This algorithm runs in $\mathcal{O}(n^2)$ arithmetic flops and requires zero matrix inversions.

---

## 4. Factorization Verification (PDF Requirements)

Executed on training design matrix $X \in \mathbb{R}^{319 \times 11}$:

| Metric | Theoretical Target | Computed Value | Status |
| :--- | :--- | :--- | :--- |
| **Orthonormality Error $\|Q^T Q - I_p\|_F$** | $0.0$ | **$9.7751 \times 10^{-15}$** | **Machine Zero** |
| **Max Elementwise $|Q^T Q - I_p|$** | $0.0$ | **$4.6080 \times 10^{-15}$** | **Machine Zero** |
| **Reconstruction Error $\|QR - X\|_F$** | $0.0$ | **$6.7622 \times 10^{-15}$** | **Machine Zero** |
| **Max Elementwise $|QR - X|$** | $0.0$ | **$8.8818 \times 10^{-16}$** | **Machine Zero** |

---

## 5. Mathematical Comparison: $\theta_{\text{QR}}$ vs $\theta_{\text{Normal}}$

| Feature | $\theta_{\text{QR}}$ (Task A3) | $\theta_{\text{NE}}$ (Task A2) | Difference $(\theta_{\text{QR}} - \theta_{\text{NE}})$ |
| :--- | :--- | :--- | :--- |
| **`intercept`** | $146.194357$ | $146.194357$ | $+2.8422 \times 10^{-14}$ |
| **`runs_10`** | $26.543513$ | $26.543513$ | $-9.4502 \times 10^{-13}$ |
| **`wkts_10`** | $-4.723663$ | $-4.723663$ | $+6.2172 \times 10^{-15}$ |
| **`fours_10`** | $-1.439412$ | $-1.439412$ | $+3.9968 \times 10^{-13}$ |
| **`sixes_10`** | $-1.920335$ | $-1.920335$ | $+3.5127 \times 10^{-13}$ |
| **`dots_10`** | $-2.514089$ | $-2.514089$ | $-3.6415 \times 10^{-13}$ |
| **`extras_10`** | $-0.600131$ | $-0.600131$ | $+1.6165 \times 10^{-13}$ |
| **`runs_last3`** | $2.041693$ | $2.041693$ | $+8.0824 \times 10^{-14}$ |
| **`won_toss`** | $-1.558408$ | $-1.558408$ | $-5.1070 \times 10^{-15}$ |
| **`late`** | $-0.442612$ | $-0.442612$ | $+4.6851 \times 10^{-14}$ |
| **`middle`** | $1.034621$ | $1.034621$ | $+4.9960 \times 10^{-14}$ |

* **Euclidean Norm Difference**:
  $$\|\theta_{\text{QR}} - \theta_{\text{Normal}}\|_2 = \mathbf{1.1606 \times 10^{-12}}$$
* **Maximum Absolute Parameter Difference**:
  $$\max_j |\theta_{\text{QR}, j} - \theta_{\text{Normal}, j}| = \mathbf{9.4502 \times 10^{-13}}$$

### Conclusion:
Both methods produce identical solutions up to machine precision ($\approx 10^{-12}$), completely verifying Theorem 15 of David C. Lay Section 6.5.
