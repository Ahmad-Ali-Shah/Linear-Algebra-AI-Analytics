# TASK B6 MASTER LEDGER: SELF-LEARNING SCOUTING SEARCH WITH VECTORS & MODERN AI

**Course**: Linear Algebra (CS-3004 / EE-2003) — Fall 2026 Project  
**Variant**: 3 (Men’s T20Is, 2019–2021) | **Seed**: 867  
**Roll Numbers**: 25i-0817 & 25I-1050  
**Dataset**: `data/variant_3/batters.csv` ($N = 140$ sampled batters, $d = 12$ standardized features)

---

## 1. What is an Embedding? (Connecting High Dimensions to Semantic Space)

An **embedding** is a mapping from a high-dimensional, discrete, or categorical object into a dense, continuous vector space $\mathbb{R}^d$ where **geometric proximity reflects semantic and functional similarity**:
$$f: \mathcal{X} \longrightarrow \mathbb{R}^d$$

1. **In Modern AI & LLMs**: Text sentences, audio clips (Spotify), or multimodal documents are mapped into continuous embedding spaces by transformer neural networks (e.g., BERT, OpenAI `text-embedding-3`, CLIP).
2. **In Cricket Player Scouting**: Every batter in our cohort is represented by a 12-dimensional standardized metric vector $z_i \in \mathbb{R}^{12}$, encoding distinct dimensions of batting behavior:
   $$z_i = [\text{strike\_rate}, \text{average}, \text{balls\_per\_inns}, \dots, \text{thirty\_plus\_pct}]^\top$$
   Because these features are standardized to zero mean and unit variance, each coordinate reflects how many standard deviations the batter deviates from the international average. Proximity in this embedding space indicates identical tactical utility on the cricket field.

---

## 2. Mathematical Retrieval Primitives

### 2.1 Cosine Similarity
For any two non-zero batter embedding vectors $u, v \in \mathbb{R}^d$, the cosine similarity measures the cosine of the angle $\theta$ between them:
$$\operatorname{sim}(u, v) = \cos(\theta) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = \frac{\sum_{m=1}^d u_m v_m}{\sqrt{\sum_{m=1}^d u_m^2} \sqrt{\sum_{m=1}^d v_m^2}}$$

- **Domain**: $\operatorname{sim}(u, v) \in [-1, 1]$. In standardized spaces, positive values indicate alignment in relative skill profiles.
- **Scale Invariance**: For any positive scalar $\alpha, \beta > 0$,
  $$\operatorname{sim}(\alpha u, \beta v) = \frac{(\alpha u) \cdot (\beta v)}{\|\alpha u\|_2 \|\beta v\|_2} = \frac{\alpha \beta (u \cdot v)}{\alpha \beta \|u\|_2 \|v\|_2} = \operatorname{sim}(u, v)$$
  Cosine similarity evaluates the **compositional profile and shape** of a batter's metrics rather than raw magnitude.

### 2.2 Top-$k$ Nearest Neighbor Ranking
Given a query vector $q$, a matrix of candidate embeddings $M \in \mathbb{R}^{N \times d}$, and candidate player labels, `top_k(query, M, k)` computes the similarity score $\operatorname{sim}(q, M_i)$ for all $i$, excludes the query batter ($M_i \neq q$), sorts the candidates in descending order, and returns the top $k$ candidates:
$$\operatorname{TopK}(q, M) = \arg\max_{S \subset \{1, \dots, N\} \setminus \{q_{\text{idx}}\}, |S| = k} \sum_{i \in S} \operatorname{sim}(q, M_i)$$

---

## 3. Four Empirical Scouting Search Benchmark Lists

### 3.1 Deterministic Query Batter Selection
- Sort all 140 batters alphabetically by `player`.
- Query Batter Index: $\text{Index} = \text{SEED} \bmod 140 = 867 \bmod 140 = \mathbf{27}$.
- **Query Batter**: **DJ Mitchell** (Daryl Mitchell, New Zealand) — Role: `middle` order accelerator / finisher.

#### List 1: DJ Mitchell in Full 12D Standardized Space
| Rank | Player Name | True Role | Cosine Similarity | Tactical Profile Match |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **H Klaasen** | `middle` | **0.9185** | Elite match. South African explosive spin/pace death-over destroyer. |
| **2** | **HT Tector** | `middle` | **0.7670** | Irish middle-order anchor with rapid acceleration capability. |
| **3** | **RR Pant** | `middle` | **0.7614** | Dynamic wicketkeeper middle-order counter-attacking finisher. |
| **4** | **SA Edwards** | `lower` | **0.7413** | Dutch middle-to-lower order strike rotator and boundary finder. |
| **5** | **GJ Delany** | `middle` | **0.6952** | High strike-rate lower-middle order boundary hitter. |

*Observation: 4 of the top 5 matches are identical `middle`-order finishers, proving that 12D Euclidean directional alignment clusters tactical roles without labels.*

#### List 2: DJ Mitchell in Compressed 3D PCA Space
Dimensionality reduced to $z_{\text{3D}} = z_{12\text{D}} W_3$ ($80.54\%$ captured cumulative variance):
| Rank | Player Name | True Role | Cosine Similarity | Projection Distortion Analysis |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **B Ward** | `lower` | **0.9989** | Lower-order finisher with high boundary run % and death ball exposure. |
| **2** | **B Bhandari** | `lower` | **0.9854** | Lower-order quick-hitter. |
| **3** | **RR Pant** | `middle` | **0.9710** | Retained from 12D list (Rank 3 $\to$ Rank 3). |
| **4** | **H Klaasen** | `middle` | **0.9648** | Retained from 12D list (Rank 1 $\to$ Rank 4). |
| **5** | **SA Edwards** | `lower` | **0.9604** | Retained from 12D list (Rank 4 $\to$ Rank 5). |

---

### 3.2 Custom Query Batter Selection
- **Custom Batter of Choice**: **Mohammad Rizwan** (Pakistan) — Role: `top` order anchor, Alphabetical Index: **82**.

#### List 3: Mohammad Rizwan in Full 12D Standardized Space
| Rank | Player Name | True Role | Cosine Similarity | Tactical Profile Match |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **DA Warner** | `top` | **0.9689** | Elite opening anchor/accumulator with high powerplay dominance. |
| **2** | **Jatinder Singh** | `top` | **0.8623** | Oman primary opening anchor facing maximal powerplay deliveries. |
| **3** | **JC Buttler** | `top` | **0.8550** | World-class wicketkeeper-opener with longevity and high average. |
| **4** | **V Kohli** | `middle` | **0.8540** | The quintessential T20 anchor: high average, low dot-ball frequency. |
| **5** | **BN Cooper** | `middle` | **0.8513** | Top-to-middle order accumulator. |

*Observation: Flawlessly matches international top-order accumulators (David Warner, Jos Buttler, Virat Kohli).*

#### List 4: Mohammad Rizwan in Compressed 3D PCA Space
| Rank | Player Name | True Role | Cosine Similarity | Projection Distortion Analysis |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **DA Warner** | `top` | **0.9916** | Retained as undisputed #1 clone match. |
| **2** | **DJ Malan** | `middle` | **0.9818** | England's top/No. 3 anchor; high average and steady rotation. |
| **3** | **Jatinder Singh** | `top` | **0.9812** | Retained from 12D list (Rank 2 $\to$ Rank 3). |
| **4** | **BN Cooper** | `middle` | **0.9734** | Retained from 12D list (Rank 5 $\to$ Rank 4). |
| **5** | **KIC Asalanka** | `middle` | **0.9631** | Sri Lankan top-order anchor. |

---

## 4. Theoretical Analysis & Report Answers

### 4.1 How Modern Vector Databases Find Nearest Neighbors
Modern vector databases (e.g., Pinecone, Milvus, Chroma, Qdrant, FAISS) index continuous embedding vectors to perform sub-millisecond similarity retrieval over millions of records:
1. **Normalization to Inner Product**: If all database vectors and query vectors are $\ell_2$-normalized ($\|u\|_2 = 1, \|v\|_2 = 1$), cosine similarity reduces to a standard matrix-vector dot product:
   $$\operatorname{sim}(u, v) = u^\top v = 1 - \frac{1}{2} \|u - v\|_2^2$$
   Thus, maximizing cosine similarity is strictly equivalent to minimizing Euclidean distance on the unit hypersphere $\mathbb{S}^{d-1}$.
2. **Approximate Nearest Neighbor (ANN) Indexing**:
   - **Hierarchical Navigable Small World (HNSW)**: Constructs multi-layer geometric proximity graphs where high layers allow long-distance greedy skips, and bottom layers refine local clustering.
   - **Inverted File Indexing with Product Quantization (IVF-PQ)**: Clusters the space via $k$-means into Voronoi cells, querying only the centroids nearest to the query vector.
3. **Retrieval-Augmented Generation (RAG)**:
   In an AI assistant pipeline, unstructured text chunks are converted to vectors via embedding models. At runtime, the user's prompt is embedded, the vector DB retrieves the top-$k$ nearest context passages via cosine similarity, and these ground-truth chunks are injected into the LLM context window to eliminate hallucination.

### 4.2 Why Cosine Similarity is Preferred Over Euclidean Distance in Scouting
1. **Length Invariance vs Profile Shape**:
   Euclidean distance $\|u - v\|_2 = \sqrt{\sum (u_m - v_m)^2}$ is sensitive to the **absolute vector magnitude** (length). In cricket analytics, extreme batters (such as aggressive outliers with $+6.0$ standard deviations in boundary metrics) have very large $\ell_2$-norms. Under Euclidean distance, an aggressive batter would appear distant from a similar aggressive batter who played in slightly fewer innings or had marginally tempered numbers.
2. **Directional Tactical Archetypes**:
   Cosine similarity measures purely the **relative balance and trade-offs** of a player’s skills (e.g., ratio of boundaries to singles, powerplay bias vs death overs bias). It clusters batters who distribute their efforts across the same dimensions, capturing "how" they bat rather than "how much".

### 4.3 What is Gained and Lost by Searching in 3 PCA Dimensions vs 12 Dimensions?
1. **What is Gained**:
   - **Computational Acceleration**: Inner products require only $3$ multiply-accumulate operations instead of $12$ ($75\%$ arithmetic reduction and cache footprint contraction).
   - **Denoising / Noise Filtering**: The trailing 9 dimensions account for $19.46\%$ of total variance, which often contains idiosyncratic variance, noise, or sample artifacts (e.g., tiny variations in extras or rare thirty-plus scores). Projecting onto the top 3 PCs extracts the dominant latent macro-archetypes: PC1 (Boundary Aggression), PC2 (Longevity & Strike Rotation), and PC3 (Death Overs Specialization).
2. **What is Lost**:
   - **Loss of Nuanced Niche Features**: By discarding $19.46\%$ of variance, subtle tactical differences get compressed. For example, a lower-order slogger and a middle-order accumulator might project close to each other in PC1-PC2 space if their longevity scores average out, resulting in boundary batters like B Ward ranking slightly above middle-order anchors.
   - **False Proximity (Metric Collapsing)**: Two batters who differ drastically in a minor feature (e.g., high six-share vs pure fours) may map to nearly identical 3D coordinates if the deleted eigenvectors captured that specific orthogonal distinction.
