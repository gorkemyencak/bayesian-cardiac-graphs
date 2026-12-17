# Bayesian graph recovery and cardiac outcome prediction

When several plausible graphs explain the same preoperative data, does averaging their predictions give better estimates of in-hospital mortality than choosing a single graph? Can we recover the dependencies among preoperative predictors?

**Project Status** - The Python package and Poetry environment are in place. The immediate next step is to implement and test a data loader class for a real-world cardiac surgery dataset. The experiments below are planned, no model results are available yet. We will test graph recovery and prediction separately.  
  
### Recover the predictor graph  

Each node represents a predictor. In the Gaussian model, an undirected edge connects two variables that remain dependent after conditioning on all other variables. With covariance matrix $\Sigma$ and precision matrix $K = \Sigma^{-1}$, the reference graph has an edge between distinct nodes $j$ and $k$ exactly when $K_{jk} \ne 0$.  
  
The first Bayesian analysis will estimate a distribution over graphs from training predictors $X_{\mathrm{train}}$ alone. For a finite set of $M$ possible graphs, an edge's posterior inclusion probability is the total weight of all graphs containing it.  
  
 ```math
\pi_{jk} = P\bigl((j,k) \in E(G) \mid X_{\mathrm{train}}\bigr)
= \sum_{m=1}^{M} w_m \, \mathbf{1}\bigl\{(j,k) \in E(G_m)\bigr\}
```

Here, $E(G_m)$ i the edge set of graph $G_m$, and $w_m$ is its normalized posterior weight. For sampled graphs, we will estimate this sum using their sampling weights;  

- **Check the graph calculation:** A toy example will be conducted on a pre-determined set of labelled nodes to enumerate all undirected graphs. We want to verify that each edge retains its prior inclusion probability with no observations.  
- **Simulate mixed predictors:** We will generate a Gaussian vector with a known sparse precision matrix, and threshold selected components to create binary and ordered variables. We will fit a Gaussian copula graphical model with BDgraph, and socre recovery against the latent graph since thresholding can change conditional dependencies among observed variables.  
- **Measure recovery:** We would rank the same unordered pairs twice, once by posterior inclusion probability and once by the edge scores learned by a graph neural network (GNN), and using average precision and ROC AUC to evaluate both rankings. The edge probabilities will be assessed using the Brier score. We will investigate whether the GNN used target labels to learn its scores. 
  
  
 ### Test whether averaging over graphs improves prediction  
  
A graph represents interactions among predictors. We still need to compare several graphs since an edge can be uncertain even when both variable in scope are meaningful predictors. 

E.g. Consider a hypothetical patient. 3 candidate graphs lead to 3 different predictions.
Graph | Posterior probability | Predicted mortality |
|---|---:|---:|
| $G_1$ | 50% | 2% |
| $G_2$ | 30% | 4% |
| $G_3$ | 20% | 7%
  
**Structural uncertainty** - The edge appears in $G_1$ and $G_3$, so its posterior inclusion probability is **70%**. This describes *structural uncertainty* among features considering the underlying true graph structure.  
     
**Prediction** - Selecting the most probable graph yields **2%**. Averaging the predictions yields **3.6%**. These numbers illustrate the decision the project will evaluate on held-out cases.  
  
```math
\hat{p}(x) = \sum_{m=1}^{M} w_m \hat{p}_m(x),
\qquad \sum_{m=1}^{M} w_m = 1
```
Here, $w_m$ is the normalized posterior weight of graph $G_m$, and $\hat{p}_m(x)$ is the probability predicted for a patient with features $x$ using that graph $G_m$. We will fit the prediction models using the training outcomes while keeping the graph weights fixed.  
  
### Controlled comparison  
  
While keeping the same mixed-type predictors and data splits, we would generate outcomes with interactions on graph edges, interactions only between unconnected edges, or no interactions. In each setting, we would evaluate the most probable graph, a weighted average across plausible graphs by fitting regularized logistic regression, and letting each candidate graph select the interaction dependency structure.  
  
Then, we would compare a baseline model using the *maximum a posteriori* (MAP) graph, and the graph-weighted average. The primary comparison on each held-out test set will be  
  
```math
\Delta = \mathrm{LogLoss}_{\mathrm{average}} - \mathrm{LogLoss}_{\mathrm{MAP}}
```
Comparing the difference with edge recovery across simulationsand reporting the calibration and variation in individual predictions wiill be the next natural step in measuring whether averaging several plausible graphs improves the prediction over model outcomes. Note that **a negative difference favours averaing.**  
  
### Data and scope  
  
This section will be revisited after performing data loader class and its data verification steps...  
  
The true graph is unknown in tihs cohort. We can assess edge stability across training splits and predictive accuracy on held-out targets. Only the simulations will allow direct measurement of graph recovery.

Later experiments will use posterior graphs to guide a tabular foundation model and explore joint inference of graph structure and neural network parameters. Certain GNN components will be subject to investigating the postoperative quality-of-life prediction accuracy whether graph-level deep learning methods helps recovering the underlying true graph feature dependency structure; thus, it will improve the model predictions.
  
### Run the package import check
  
Use Python 3.121 and Poetry 2. From the repository root, run  
```bash
poetry env use python3.12
poetry install
poetry run python -c "import cardiac_graphs.data; print(cardiac_graphs.data.__file__)"
```

### Research direction

The project builds on a PhD topic studying the feature interactions by asking how uncertainty over predictor graphs affects risk predictions.