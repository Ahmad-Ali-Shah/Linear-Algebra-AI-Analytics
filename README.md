# Linear Algebra & AI Analytics — Least Squares, Rayleigh Quotient & Vector Search

**Author:** Ahmad Ali Shah (`25i-0817`) & Akibur Islam (`25i-1050`) · FAST-NUCES Islamabad (MT1004, Fall 2026)  
**Dataset Slice:** Variant 3 — Men's T20Is (2019–2021) · Seed `867`  
**Full Technical Report:** [`report.pdf`](./report.pdf)

---

## What This Project Does

Built core **machine learning, spectral analysis, and AI vector-retrieval algorithms from scratch in Python/NumPy** on real ball-by-ball cricket match data, benchmarked directly against `scikit-learn`.

### Part A — Score Prediction via Least Squares (`part_A.ipynb`, `partA/`)
- **Three From-Scratch Solvers:** Implemented Ordinary Least Squares via **Normal Equations**, **QR Decomposition with Back-Substitution**, and **Gradient Descent**, verifying numerical accuracy and stability against `scikit-learn`.
- **Feature & Residual Geometry:** Analyzed feature correlation, orthogonality of residual vectors to the column space, and bias/variance tradeoffs compared against standard broadcast run-rate projections.

### Part B — Eigenvectors, Rayleigh Quotient & AI Vector Search (`part_B.ipynb`, `partB/`)
- **Principal Component Analysis (PCA):** Computed covariance eigendecomposition from scratch to compress multi-dimensional batter profiles while preserving maximum variance.
- **Fisher's Linear Discriminant (LDA):** Solved the generalized Rayleigh quotient to find optimal class-separating projection axes for player archetypes.
- **Spectral Graph Partitioning:** Constructed player similarity graphs and used the Fiedler vector (second-smallest Laplacian eigenvalue) to cluster player roles.
- **Vector Similarity Search (AI Retrieval):** Implemented cosine/inner-product vector search over normalized player embeddings — the exact retrieval primitive behind modern recommendation systems and RAG pipelines.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`report.pdf`](./report.pdf) | Complete 13-page technical report + appendix with plots, derivations, and verification outputs |
| [`part_A.ipynb`](./part_A.ipynb) | Executable notebook for Part A (Least Squares solvers & benchmark) |
| [`part_B.ipynb`](./part_B.ipynb) | Executable notebook for Part B (PCA, Fisher LDA, Spectral Clustering, Vector Search) |
| `partA/` & `partB/` | Modular Python implementation (`partAMain.py`, `partBMain.py`, and per-task modules) |
| `figures/` | Generated plots, heatmaps, and console verification screenshots |
| `requirements.txt` | Python dependencies (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `jupyter`) |

---

## Quick Run

```bash
pip install -r requirements.txt

# Run modular scripts
python3 partA/partAMain.py
python3 partB/partBMain.py

# Or open notebooks
jupyter notebook part_A.ipynb part_B.ipynb
```
