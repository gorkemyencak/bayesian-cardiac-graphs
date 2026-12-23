# Bayesian graph recovery and cardiac outcome prediction  

When several plausible graphs explain the same preoperative data, does averaging their predictions give better estimates of in-hospital mortality than choosing a single graph? Can we recover the dependencies among preoperative predictors?

**Project Status** - The data loader and exploratory analysis are complete. We selected 19 predictors for the primary graph and two additional indicators for sensitivity analyses. The next step is preprocessing. Graph recovery and prediction experiments are planned.  
  
## Data and scope  
  
The cardiac surgery dataset contains 1,486 procedures with 50 fields. Loader module downloads the versioned data and codebook, verifies theşr checksums and checks the schema. It caches the files under `data/raw/`, which Git ignores.  
  
The outcome is death during the index admission. The unit of analysis is a procedure. The released data do not let us reliably link repeat procedures for the same patient across years.  
  
| Surgery years | Procedures | Use |
|---|---:|---|
| 2019–2023 | 1,096 | Develop the predictor specification, learn graphs and fit prediction models |
| 2024–2025 | 374 | Evaluate predictions on later procedures |
| 2026 | 16 | Set aside because follow-up may be incomplete |
  
The initial data audit covered the full release. We used the training period for detailed predictor analyses, the outcome summary and the final node specification. We will fit preprocessing and graph estimation wtihin each training split, keeping mortality and published risk scores outside the predictor graph.  
  
### What the exploratory analysis established  
  
- **Predictor definitions:** Five numeric fields, one ordered renal category and 13 binary indicators give 19 nodes and 171 possible undirected pairs. We keep one representation of each concept where coding rules create redundant fields.
- **Sparse indicators:** Only two training procedures `recent_mi_sts = 1` and four have `extracardiac_art = 1`. We reserve these fields for sensitivity analyses when they vary in the fitting sample.
- **Missing data:** Four predictors have 130 missing entries across 102 procedures. A complete-case restriction would remove 60 procedures from 2019 alone. We preserve missing entries for the graph analysis and will evaluate a complete-case fit separately.
- **Mortality:** There were 94 in-hospital deaths among the 1,096 training procedures (8.58%). Predicting no deaths would give 91.42% accuracy while missing every death. We will assess the quality of predicted probabilities.  
  
  
The clinical cohort has no known reference graph. We can evaluate edge stability and prediction here. Simulations with known edges will let us measure graph recovery directly.  
  
## Planned experiments  
  
### 1. Recover the predictor graph  
  
Each node represents a predictor. In the Gaussian model, an undirected edge connects two variables that remain dependent after conditioning on all other variables. With covariance matrix $\Sigma$ and precision matrix $K = \Sigma^{-1}$, the reference graph has an edge between distinct nodes $j$ and $k$ exactly when $K_{jk} \ne 0$.  
  
We will estimate graph weights from training predictors alone. For a finite set of graphs, an edge's posterior inclusion probability is the sum of the weights of graphs that contain it.  

 ```math
\pi_{jk} = P\bigl((j,k) \in E(G) \mid X_{\mathrm{train}}\bigr)
= \sum_{m=1}^{M} w_m \, \mathbf{1}\bigl\{(j,k) \in E(G_m)\bigr\}
```
  
Here, $E(G_m)$ i the edge set of graph $G_m$, and $w_m$ is its normalized posterior weight.  
  
1. **Check the graph calculation:** Enumerate all undirected graphs on a small labelled node set. Wen want to verify that each edge retains its prior inclusion probability with no observations.
2. **Simulate mixed predictors:** We will generate a Gaussian vector with a known sparse precision matrix, and threshold selected components to obtain binary and ordered variables. We will fit a Gaussian copula graphical model with BDgraph, and score recovery against the latent graph since thresholding can change conditional dependencies among observed variables.
3. **Measure recovery:** We will rank the same unordered pairs by Bayesian edge inclusion probabilities and by scores from a graph neural network (GNN). We will report average precision and ROC AUC, ad use the Brier score to assess edge probabilities. We will investigate whether the GNN used target labels to learn its scores.  
  
  
### 2. Compare a single graph with graph averaging  
  
For each candidate graph, we will fit a regularized logistic model with main effects and interactions selected by its edges. Training targets enter the prediction models while the graph weights remain fixed.  
  
 ```math
\widehat{p}(x) = \sum_{m=1}^{M} w_m \, \widehat{p}_m(x),
\qquad \sum_{m=1}^{M} w_m = 1.
```

  A hypothetical example illustrates the distinction between uncertainty about an edge and uncertainty about a prediction.  
  
| Candidate graph | Posterior weight | Predicted mortality | Contains the edge of interest |
|---|---:|---:|---|
| $G_1$ | 50% | 2% | Yes |
| $G_2$ | 30% | 4% | No |
| $G_3$ | 20% | 7% | Yes |  
  
The edge has a 70% posterior inclusion probability. This describes *structural uncertainty* among features considering the underlying true graph structure. The most probable graph predicts **2% mortality** for this example. The weighted prediction is **3.6%**.  
  
### 3. Evaluate prediction under controlled conditions  
  
We will hold the predictors and splits fixed while generating outcomes with interactions on graph edges, interactions on unconnected predictor pairs or no interactions. Each experiment will compare a main-effects baseline, the maximum a posteriori (MAP) graph and a weighted average across graphs.  
  
```math
\Delta = \mathrm{LogLoss}_{\mathrm{average}} - \mathrm{LogLoss}_{\mathrm{MAP}}
```
  
Comparing the difference with edge recovery across simulations and reporting the calibration and variation in individual predictions will be the next natural step in measuring whether averaging several plausible graphs improves the prediction over model outcomes. Note that **a negative difference favours averaing.**  
  
Later work will investigate how posterior graphs can guide a tabular model and how to learn graph structure jointly with neural network parameters. The current release supports in-hospital mortality. Studying postoperative quality of life would require a dataset with that outcome. Certain GNN components will be subject to prediction accuracy whether graph-level deep learning methods helps recovering the underlying true graph feature dependency structure; thus, it will improve the model predictions.
  
### Reproduce the exploratory analysis  
  
Use Python 3.12 and Poetry 2. From the repository root, run the following commands.  
  
```bash
poetry config virtualenvs.in-project true --local
poetry env use python3.12
poetry install
poetry run python -c "from cardiac_graphs.data.loader import CardiacSurgeryLoader"
```

In VS Code, open the eda notebook, select the project's Poetry environment as the Jupyter kernel and choose **Run All**. The loader reuses locally cached files after verifying their checksums.  

### Research direction

The project builds on a PhD topic studying the feature interactions by asking how uncertainty over predictor graphs affects risk predictions.