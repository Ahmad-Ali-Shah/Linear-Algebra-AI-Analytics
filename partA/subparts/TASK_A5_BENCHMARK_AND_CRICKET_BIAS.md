# Task A5: Solver Comparison, Model Evaluation & Cricket Dynamics

> **Course**: Linear Algebra (Fall 2026, FAST NUCES CS/EE)  
> **Theoretical Grounding**: David C. Lay, *Linear Algebra and Its Applications*, Chapters 6 & 7  
> **Target**: Discuss algorithmic differences across the three scratch solvers, analyze TV Broadcast baseline failure, and explain death overs acceleration using cricket physics.

---

## 1. Algorithmic Differences Across the Three Solvers

1. **Normal Equations versus QR Decomposition**
   * Normal Equations forms the square matrix product $X^T X$, which squares the condition number: $\kappa(X^T X) = (\kappa(X))^2 = 336.33$. While fast for small matrices ($0.096$ ms), squaring condition numbers can cause numerical instability on ill-conditioned data.
   * QR Decomposition factors $X = QR$ directly via Modified Gram-Schmidt, preserving the original condition number $\kappa(R) = \kappa(X) = 18.34$. It avoids matrix squaring altogether, making it numerically superior.
   * Because our clean feature matrix is well-conditioned, both direct methods produce identical coefficients down to twelve decimal places (error $< 10^{-12}$).

2. **Analytical Solvers versus Gradient Descent**
   * Normal Equations and QR Decomposition are direct analytical solvers that compute the exact global minimum in one shot.
   * Gradient Descent is an iterative first-order optimization method that takes small steps proportional to the learning rate $\alpha$.
   * At $\alpha = 0.45$, Gradient Descent reaches the exact minimum within $0.035$ error, taking $17.79$ ms across 1,200 iterations. It trades raw compute speed for scalability on massive datasets that cannot fit in computer memory.

---

## 2. Does the Linear Algebra Model Beat the TV Broadcast?

* **Yes, decisively.**
* **Test Root Mean Squared Error (RMSE)**:
  * Linear Algebra Model: **$21.47$ runs**
  * TV Broadcast Baseline: **$30.11$ runs**
  * **Lead over TV**: The linear algebra model beats the broadcast projection by **$8.64$ runs of RMSE**.
* **Explained Variance ($R^2$)**:
  * Linear Algebra Model: **$0.665$** (explains $66.5\%$ of score variance).
  * TV Broadcast Baseline: **$0.340$** (explains only $34.0\%$ of score variance).

---

## 3. TV Projection Bias & Cricket Explanation

* **The TV Projection is Severely Biased**:
  * Average error ($\text{Actual} - \text{TV}$): **$+19.61$ runs**.
  * Median error: **$+22.00$ runs**.
  * Exactly **$80.0\%$** of all test matches finish with higher totals than the TV projection predicts!

* **Why the TV Projection Fails (The Cricket Reality)**:
  1. **Linear Extrapolation Fallacy**: The TV projection simply computes $20 \times \text{crr}_{10}$, assuming teams score at a flat, constant rate from ball 1 to ball 120. T20 cricket is never flat.
  2. **Death Overs Acceleration (Overs 16 to 20)**: In modern T20 cricket, the run rate explodes in the final five overs because batters take maximum risk. While overs 1 to 10 average $6.8$ runs per over, overs 16 to 20 average $9.5$ to $12.0$ runs per over. A flat projection completely misses this late surge.
  3. **Wickets in Hand Capital**: The TV graphic completely ignores wickets lost (`wkts_10`). A team at 70/1 has batting resources to launch an all-out assault in the final overs, easily reaching 175 runs. A team at 70/6 is fighting to avoid being bowled out and may only reach 125 runs. Because TV assumes both finish at 140, it systematically underpredicts normal innings where wickets remain intact.
