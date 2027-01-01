""" Exact Bayesian graph recovery on a finite grid of four-node precision matrices """
import numpy as np
import pandas as pd

from itertools import combinations, product
from scipy.special import logsumexp
from numbers import Real
from pandas.api.types import is_complex_dtype, is_numeric_dtype

class FourNodeGaussianModel:
    """
    Model independent Gaussian rows with known zero mean and unit precision diagonal.

    Each edge has prior probability q, independently of the others. Conditional on a graph, the prior is uniform 
    over its admissible precision matrices. Exact enumeration is practical here since the grid has only six pairs. 
    """

    nodes = ("A", "B", "C", "D")
    _levels = (-0.35, -0.15, 0.15, 0.35)
    _eigenvalue_tol = 1e-12

    def __init__(
            self,
            q: float = 0.25
    ) -> None:
        # validate prior probability
        if not isinstance(q, Real) or not 0.0 < q < 1.0:
            raise ValueError(
                "The prior edge probability q must be strictly between 0 and 1."
            )

        # private attributes
        pairs = list(combinations(self.nodes, 2))
        self._graphs = pd.DataFrame(
            list(product((0, 1), repeat = len(pairs))),
            columns = [f"{i}-{j}" for i, j in pairs]
        )
        self._graphs.index.name = "Graph"
        size = self._graphs.sum(axis = 1).to_numpy(dtype = int)
        log_graph_prior = size * np.log(q) + (len(pairs) - size) * np.log(1 - q)
        self._prior = pd.Series(
            np.exp(log_graph_prior),
            index = self._graphs.index,
            name = "Prior"
        )

        # each block contains all valid precision matrices for a single graph
        blocks = [self._candidates(row = row) for row in self._graphs.to_numpy(dtype = bool)]

        # counting number of valid precision matrices for each graph configuration
        counts = np.array([len(block) for block in blocks], dtype = int)

        self._precision = np.concatenate(blocks, axis = 0)

        # log determinant of precision matrix
        self._logdet = np.linalg.slogdet(self._precision)[1]
        self._graph_ids = np.repeat(np.arange(len(blocks)), counts)

        # split each graph's mass among its own admissible parameter settings
        self._log_prior = np.repeat(log_graph_prior - np.log(counts), counts)
    

    @classmethod
    def _candidates(
        cls,
        row: np.ndarray
    ) -> np.ndarray:
        """ 
        Fill the upper triangle, reflect it and then check positive definiteness 
        
        For a non-degenerate multivariate Gaussian distribution, both the covariance matrix and precision matrix
        must be symmetric and positive definite.
        """
        p = len(cls.nodes)

        # triangular identity matrix
        i, j = np.triu_indices(p, k = 1)
        row = np.asarray(row)
        if row.shape != (len(i), ) or not np.isin(row, [0, 1]).all():
            raise ValueError(
                "Expected sixx binary edge indicators."
            )
        present = row.astype(bool, copy = False)
        i, j = i[present], j[present]

        # cartesian product of levels repeated for the number of edges present in a given graph configuration
        values = np.array(
            list(product(cls._levels, repeat = len(i))),
            dtype = float
        )

        # define candidate precision matrices -> (number of candidate matrices x number of rows x number of columns)
        matrices = np.repeat(np.eye(p)[None, :, :], len(values), axis = 0)

        # guarantee that candidate precision matrices must be symmetric
        matrices[:, i, j] = values
        matrices[:, j, i] = values

        # verify that candidate precision matrices must be positive definite
        valid = np.linalg.eigvalsh(matrices)[:, 0] > cls._eigenvalue_tol
        if not valid.any():
            raise ValueError(
                "A graph has no admissible precision matrix on this grid"
            )

        return matrices[valid]

    @property
    def graphs(self) -> pd.DataFrame:
        """ Return one row per graph in the same pair order as notebook 03_graph_prior_check. """
        return self._graphs.copy()

    @property
    def prior(self) -> pd.Series:
        """ Return the prior probability of each graph, indexed by graph ID. """
        return self._prior.copy()

    @property
    def candidate_count(self) -> int:
        """ Count all positive-definite matrices across the 64 graphs. """
        return len(self._precision)

    def posterior(
            self,
            observations: pd.DataFrame
    ) -> pd.Series:
        """  
        Return posterior graph probabilities P(G | X) using only the observations by summing over precision matrices.

        Each call starts from the original prior. Passing a zero-row table with the four column names provides a direct check of that prior.        
        """
        # validate observations whether an instance of pandas DataFrame
        if not isinstance(observations, pd.DataFrame):
            raise ValueError(
                "Observations must be an instance of pandas DataFrame."
            )

        # validate observations that all 4 variables are present exactly once
        if not observations.columns.is_unique or set(observations.columns) != set(self.nodes):
            raise ValueError(
                "Observations table must have exactly one column for each node A, B, C, and D."
            )

        # validate observations data types
        if len(observations) and any(is_complex_dtype(dtype) or not is_numeric_dtype(dtype) for dtype in observations.dtypes):
            raise ValueError(
                "The Gaussian model requires real numeric columns."
            )
        
        # observation matrix, ensuring that all 4 variables are in order
        x = observations.loc[:, list(self.nodes)].to_numpy(dtype = float, na_value = np.nan)

        # validate that all observations are finite numerical values
        if not np.isfinite(x).all():
            raise ValueError(
                "Gaussian experiment requires compelete finite observations."
            )

        # asssume that population mean is known to be zero, so S = X.T @ X is uncentered
        scatter = x.T @ x

        # tr(KS)
        trace = np.array([
            np.trace(K @ scatter)
            for K in self._precision
        ])

        # log-likelihood of precision matrix -> l(K) = 1/2 [n log|K| - tr(KS)]
        log_likelihood = 0.5 * (len(x) * self._logdet - trace)

        # log_joint -> P(G, K | X) = P(X | K) P(G, K)
        log_joint = self._log_prior + log_likelihood

        # validate the joint likelihoods are finite numerical values
        if not np.isfinite(log_joint).all():
            raise ValueError(
                "The joint likelihood is outside the supported numerical range."
            )

        # normalized posterior probability
        mass = np.exp(log_joint - logsumexp(log_joint))

        # integrate out the unknown edge values by adding their posterior masses -> marginalization step over precision matrices
        weights = np.bincount(
            self._graph_ids,
            weights = mass,
            minlength = len(self._graphs)
        )

        return pd.Series(
            weights,
            index = self._graphs.index,
            name = 'Posterior'
        )