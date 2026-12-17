# TASK B5 MATHEMATICAL & ALGORITHMIC LEDGER: SPECTRAL GRAPH PARTITIONING & SENSITIVITY

**Course**: Linear Algebra (CS-3004 / EE-2003) — Fall 2026 Project  
**Variant**: 3 (Men’s T20Is, 2019–2021) | **Seed**: 867  
**Roll Numbers**: 25i-0817 & 25I-1050  
**Dataset**: `data/variant_3/batters.csv` ($N = 140$ sampled batters, $d = 12$ standardized features)

---

## 1. Mathematical Formulation of the Graph Laplacian

### 1.1 Mutual $k$-Nearest-Neighbor Graph
For the subset of $N_{\text{sub}} = 64$ batters ($50$ `top` order, $14$ `lower` order), we construct an undirected, unweighted similarity graph $G = (V, E)$ based on manual Euclidean distances in $\mathbb{R}^{12}$:
$$D_{ij} = \|z_i - z_j\|_2 = \sqrt{\sum_{m=1}^{12} (z_{im} - z_{jm})^2}$$

The symmetric mutual adjacency matrix $W \in \mathbb{R}^{n \times n}$ is defined as:
$$W_{ij} = W_{ji} = \begin{cases} 1, & \text{if } j \in \mathcal{N}_k(i) \lor i \in \mathcal{N}_k(j) \quad (i \neq j) \\ 0, & \text{otherwise} \end{cases}$$
with diagonal entries $W_{ii} = 0$ (no self-loops).

The diagonal degree matrix $D \in \mathbb{R}^{n \times n}$ has entries:
$$d_i = \sum_{j=1}^n W_{ij}$$

The unnormalized graph Laplacian $L \in \mathbb{R}^{n \times n}$ is defined as:
$$L = D - W$$

---

## 2. Fundamental Properties of the Laplacian $L$

### 2.1 Quadratic Form Identity
**Theorem**: For any vector $x \in \mathbb{R}^n$,
$$x^\top L x = \sum_{(i,j) \in E} (x_i - x_j)^2 = \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n W_{ij} (x_i - x_j)^2$$

**Derivation**:
$$\begin{aligned}
x^\top L x &= x^\top (D - W) x = x^\top D x - x^\top W x \\
&= \sum_{i=1}^n d_i x_i^2 - \sum_{i=1}^n \sum_{j=1}^n W_{ij} x_i x_j \\
&= \sum_{i=1}^n \left(\sum_{j=1}^n W_{ij}\right) x_i^2 - \sum_{i=1}^n \sum_{j=1}^n W_{ij} x_i x_j \\
&= \frac{1}{2} \left[ \sum_{i=1}^n \sum_{j=1}^n W_{ij} x_i^2 + \sum_{j=1}^n \sum_{i=1}^n W_{ji} x_j^2 - 2 \sum_{i=1}^n \sum_{j=1}^n W_{ij} x_i x_j \right] \\
&= \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n W_{ij} (x_i^2 - 2 x_i x_j + x_j^2) \\
&= \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n W_{ij} (x_i - x_j)^2 = \sum_{(i,j) \in E} (x_i - x_j)^2
\end{aligned}$$

### 2.2 Positive Semidefiniteness & Trivial Nullspace
1. **Positive Semidefiniteness**:
   Since $W_{ij} \ge 0$ and $(x_i - x_j)^2 \ge 0$ for all $i, j$:
   $$x^\top L x = \sum_{(i,j) \in E} (x_i - x_j)^2 \ge 0 \quad \forall x \in \mathbb{R}^n \implies L \succeq 0$$
   All eigenvalues of $L$ are real and non-negative: $0 \le \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$.

2. **Nullspace of Constant Vectors**:
   For the all-ones vector $\mathbf{1} = [1, 1, \dots, 1]^\top$:
   $$(L \mathbf{1})_i = (D \mathbf{1})_i - (W \mathbf{1})_i = d_i (1) - \sum_{j=1}^n W_{ij} (1) = d_i - d_i = 0$$
   Thus, $L \mathbf{1} = \mathbf{0}$, meaning $\lambda_1 = 0$ is always an eigenvalue with eigenvector $v_1 = \frac{1}{\sqrt{n}} \mathbf{1}$.

### 2.3 Algebraic Multiplicity Theorem & Graph Connectivity
**Theorem**: The multiplicity of the eigenvalue $0$ of $L$ is exactly equal to the number of connected components $c$ of the graph $G$.
- **Proof**:
  Suppose $x \in \operatorname{Null}(L)$, so $x^\top L x = 0$.
  Then $\sum_{(i,j) \in E} (x_i - x_j)^2 = 0 \iff x_i = x_j$ for all edges $(i,j) \in E$.
  By transitivity, for any pair of vertices $i, j$ connected by a path, $x_i = x_j$.
  Therefore, $x$ must be constant on each connected component of $G$.
  If $G$ has $c$ connected components $A_1, A_2, \dots, A_c$, the nullspace is spanned by the indicator vectors $\mathbf{1}_{A_1}, \dots, \mathbf{1}_{A_c}$.
  Hence, $\operatorname{dim}(\operatorname{Null}(L)) = c$.
- **Connectivity Criterion**:
  A graph is connected $\iff c = 1 \iff \lambda_1 = 0$ has multiplicity 1 $\iff \lambda_2 > 0$.
  The second eigenvalue $\lambda_2$ is called the **algebraic connectivity** (Fiedler value). If $\lambda_2 = 0$, the graph is disconnected.

---

## 3. RatioCut Relaxation & The Fiedler Vector

### 3.1 The Discrete RatioCut Problem
Given a graph $G = (V, E)$, partitioning the vertices into two disjoint sets $A$ and $B = V \setminus A$ aims to minimize the cross-cluster edge cut while penalizing extreme size imbalances:
$$\operatorname{RatioCut}(A, B) = \frac{\operatorname{cut}(A, B)}{|A|} + \frac{\operatorname{cut}(A, B)}{|B|} = \operatorname{cut}(A, B) \left(\frac{1}{|A|} + \frac{1}{|B|}\right)$$
where $\operatorname{cut}(A, B) = \sum_{i \in A, j \in B} W_{ij}$.

### 3.2 Continuous Relaxation
Define an indicator vector $f \in \mathbb{R}^n$ with entries:
$$f_i = \begin{cases} \sqrt{\frac{|B|}{|A|}}, & i \in A \\ -\sqrt{\frac{|A|}{|B|}}, & i \in B \end{cases}$$

Key algebraic properties of $f$:
1. **Zero-Sum / Orthogonality**:
   $$f^\top \mathbf{1} = \sum_{i=1}^n f_i = |A| \sqrt{\frac{|B|}{|A|}} - |B| \sqrt{\frac{|A|}{|B|}} = \sqrt{|A||B|} - \sqrt{|A||B|} = 0 \implies f \perp \mathbf{1}$$
2. **Norm Normalization**:
   $$f^\top f = \sum_{i \in A} \frac{|B|}{|A|} + \sum_{j \in B} \frac{|A|}{|B|} = |A| \frac{|B|}{|A|} + |B| \frac{|A|}{|B|} = |B| + |A| = n$$
3. **Laplacian Quadratic Form**:
   $$f^\top L f = \frac{1}{2} \sum_{i,j} W_{ij}(f_i - f_j)^2 = \sum_{i \in A, j \in B} W_{ij} \left(\sqrt{\frac{|B|}{|A|}} + \sqrt{\frac{|A|}{|B|}}\right)^2$$
   Notice:
   $$\left(\sqrt{\frac{|B|}{|A|}} + \sqrt{\frac{|A|}{|B|}}\right)^2 = \frac{|B|}{|A|} + \frac{|A|}{|B|} + 2 = \frac{|A| + |B|}{|A|} + \frac{|A| + |B|}{|B|} = n \left(\frac{1}{|A|} + \frac{1}{|B|}\right)$$
   Therefore:
   $$f^\top L f = n \operatorname{cut}(A, B) \left(\frac{1}{|A|} + \frac{1}{|B|}\right) = n \operatorname{RatioCut}(A, B)$$
   $$\implies \operatorname{RatioCut}(A, B) = \frac{f^\top L f}{f^\top f} = R(L, f)$$

### 3.3 Continuous Relaxation via Rayleigh Quotient
Minimizing discrete $\operatorname{RatioCut}$ is an NP-hard combinatorial problem.
By relaxing the discrete constraints $f_i \in \{\sqrt{|B|/|A|}, -\sqrt{|A|/|B|}\}$ to arbitrary real values $x \in \mathbb{R}^n$, the problem becomes:
$$\min_{x \neq 0} \frac{x^\top L x}{x^\top x} \quad \text{subject to } x \perp \mathbf{1}$$

By the **Courant-Fischer Min-Max Theorem**, the solution to minimizing $R(L, x)$ over the subspace orthogonal to the first eigenvector $v_1 = \frac{1}{\sqrt{n}}\mathbf{1}$ is **precisely the second eigenvector $v_2$ of $L$** (the **Fiedler vector**), and the minimum value is the algebraic connectivity $\lambda_2$:
$$\min_{x \perp \mathbf{1}, x \neq 0} R(L, x) = \lambda_2, \quad \text{achieved at } x = v_2$$

- **Why $x \perp \mathbf{1}$ prevents the trivial solution**: Without $x \perp \mathbf{1}$, the unconstrained minimum is $x = \mathbf{1}$ with $R(L, \mathbf{1}) = 0$, which corresponds to putting all vertices in a single cluster ($\operatorname{cut} = 0$, $|A| = n, |B| = 0$, giving an invalid partition). The orthogonality constraint forces $x$ to have both positive and negative components, guaranteeing a non-trivial split.
- **Approximating the partition**: We threshold the continuous components:
  $$i \in A \iff v_{2, i} \ge 0, \quad i \in B \iff v_{2, i} < 0$$

---

## 4. Task B5.7 Sensitivity & Connectivity Across $k \in \{5, 10, 20\}$

### 4.1 Empirical Results Table

| Parameter $k_{\text{req}}$ | $k_{\text{used}}$ | Graph Status | Zero Eigvals ($c$) | Total Edges $|E|$ | Algebraic Conn. $\lambda_2$ | Edges Cut | Cut % of $|E|$ | Group Sizes $(|A|, |B|)$ | $\operatorname{RatioCut}$ Metric | Unsupervised Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 5$** | 5 | **Connected** | 1 | 215 | **0.2745** | 14 | 6.51% | (47, 17) | **1.1214** | **95.31%** (61/64) |
| **$k = 10$** | 10 | **Connected** | 1 | 425 | **1.2005** | 31 | 7.29% | (48, 16) | **2.5833** | **96.88%** (62/64) |
| **$k = 20$** | 20 | **Connected** | 1 | 852 | **8.1055** | 224 | 26.29% | (35, 29) | **14.1241** | **73.44%** (47/64) |

*Note on Step 3 Check: In our dataset (Variant 3, Seed 867), the graph is fully connected already at $k = 5$ (exactly one zero eigenvalue $\lambda_1 = -5.8 \times 10^{-15} \approx 0$, $\lambda_2 = 0.2745 > 0$). Hence, no increment $5 \to 6$ was required.*

---

## 5. In-Depth Discussion of Graph Construction and RatioCut Imbalance

### 5.1 How Graph Construction ($k$) Governs the Partition
1. **Under-connectivity / Sparse Regime ($k = 5$)**:
   - The graph has only $215$ edges ($\bar{d} = 6.72$).
   - Clusters are loosely bound, leading to a small algebraic connectivity $\lambda_2 = 0.2745$.
   - The boundary between top and lower-order batters is clean: only $14$ edges are cut ($6.51\%$).
   - Accuracy is high ($95.31\%$), but the graph is close to the disconnection threshold ($\lambda_2 \ll 1$).
2. **Optimal Structural Regime ($k = 10$)**:
   - The graph has $425$ edges ($\bar{d} = 13.28$) with healthy algebraic connectivity $\lambda_2 = 1.2005$.
   - Strong intra-cluster reinforcement occurs while inter-cluster bridging remains minimal ($31$ cuts, $7.29\%$).
   - Yields the **peak unsupervised classification accuracy of $96.88\%$** ($62/64$ batters correctly labeled).
3. **Over-smoothing / Dense Regime ($k = 20$)**:
   - The graph becomes excessively dense ($852$ edges, $\bar{d} = 26.63$).
   - With $k = 20$, each lower-order batter ($14$ in total) is forced to connect to at least $20$ neighbors, meaning every lower-order batter is compelled to connect to multiple top-order batters.
   - This creates an artificial mesh of spurious cross-role edges across the semantic boundary.
   - Algebraic connectivity surges to $\lambda_2 = 8.1055$.
   - The cut size explodes to $224$ edges ($26.29\%$ of all edges), and unsupervised classification accuracy plummets to **$73.44\%$** ($17$ misclassified batters).

### 5.2 The Effect of Group Size Asymmetry on RatioCut
In our subset of $64$ batters, the ground truth is inherently unbalanced:
$$N_{\text{top}} = 50 \quad (78.1\%), \quad N_{\text{lower}} = 14 \quad (21.9\%)$$

The RatioCut objective function is:
$$\operatorname{RatioCut}(A, B) = \operatorname{cut}(A, B) \left(\frac{1}{|A|} + \frac{1}{|B|}\right)$$

Let us analyze the size factor $S(A, B) = \frac{1}{|A|} + \frac{1}{|B|}$ for a fixed total $n = |A| + |B| = 64$:
$$S(A, B) = \frac{|A| + |B|}{|A| |B|} = \frac{n}{|A| (n - |A|)}$$

1. **Symmetric Partition ($|A| = 32, |B| = 32$)**:
   $$S(32, 32) = \frac{64}{32 \times 32} = \frac{64}{1024} = \mathbf{0.0625}$$
2. **True Asymmetric Partition ($|A| = 48, |B| = 16$)**:
   $$S(48, 16) = \frac{64}{48 \times 16} = \frac{64}{768} = \mathbf{0.0833} \quad (33.3\% \text{ penalty increase})$$
3. **Extreme Imbalance ($|A| = 63, |B| = 1$)**:
   $$S(63, 1) = \frac{64}{63 \times 1} = \mathbf{1.0159} \quad (16.3\times \text{ penalty increase})$$

**Theoretical Impact on RatioCut Optimization**:
- The denominator $|A| |B|$ is maximized when $|A| = |B| = n/2$. Hence, the RatioCut objective has an inherent **mathematical bias favoring balanced cuts** over unbalanced ones.
- However, unlike the unnormalized standard min-cut $\operatorname{cut}(A, B)$ (which trivially separates a single isolated outlier node because $1$ cut edge minimizes $\operatorname{cut}$), RatioCut imposes a massive penalty $\frac{1}{|B|}$ when $|B| \to 0$.
- In our empirical results at $k = 10$, the continuous Fiedler relaxation successfully balances this tension:
  - Group sizes recovered: $|A| = 48, |B| = 16$, which mirrors the true $50 : 14$ split with astounding fidelity.
  - At $k = 20$, the dense cross-edges drown out the sparse cut signal, and the RatioCut penalty forces the partition toward a more artificially balanced split ($35 : 29$), dragging accuracy down to $73.4\%$.
- **Conclusion**: RatioCut prevents singleton trivial splits, but when the underlying ground truth is skewed ($50$ vs $14$), dense graphs ($k=20$) over-regularize toward equal sizes ($35$ vs $29$), whereas moderately sparse graphs ($k=10$) allow the natural cluster geometry to dominate.
