""" Build the graph and prediction inputs specified in the EDA module """

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

class CardiacPreprocessor:
    """ 
    Preserve observed graph inputs and prepare a logistic regression design.

    Pass raw procedure rows with surgery_year to fit. The caller chooses the cutoff within 2019-2023 and fits a fresh instance
    for each time split. Only the listed predictors enter either representation.
    """

    numeric = ("age_years", "weight_kg", "height_cm", "lvef_pct", "creatinine_mgdl")
    ordinal = "renal_failure_cat"
    binary = (
        "female",
        "urgency_noelec",
        "hypertension",
        "diabetes_insulin",
        "copd_sts",
        "neuro_dysfunction",
        "active_endocarditis",
        "prior_cardiac_surgery",
        "cardiogenic_shock",
        "critical_preop",
        "af_flutter_preop",
        "heart_failure",
        "recent_mi_add"
    )
    nodes = (*numeric, ordinal, *binary)
    renal_indicators = ("renal_failure_cat_1", "renal_failure_cat_2")

    def __init__(self) -> None:
        # private attributes
        self._numeric_pipeline = None

    @staticmethod
    def _years(
        rows: pd.DataFrame
    ) -> pd.Series:
        """ Validate the procedure table and return its surgery years """
        # validate the provided dataset
        if rows.empty or not rows.index.is_unique or not rows.columns.is_unique:
            raise ValueError(
                "Expected non-empty rows with unique indices and column names."
            )

        if 'surgery_year' not in rows:
            raise ValueError(
                "Include surgery_year for chronological splitting and fitting."
            )

        year = rows['surgery_year']
        if not year.isin(range(2019, 2027)).all():
            raise ValueError (
                "Review missing or unexpected surgery years for this release."
            )

        return year

    @classmethod
    def split(
        cls,
        rows: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """ Return the independent copies of the three chronological subsets """
        year = cls._years(rows = rows)

        return (
            rows.loc[year.between(2019, 2023)].copy(),
            rows.loc[year.between(2024, 2025)].copy(),
            rows.loc[year.eq(2026)].copy()
        )

    @classmethod
    def graph_input(
        cls,
        rows: pd.DataFrame
    ) -> pd.DataFrame:
        """ Select 19 nodes in EDA order, preserving values and missingness """
        # validate the provided dataset
        if not rows.columns.is_unique or not rows.index.is_unique:
            raise ValueError(
                "Check duplicate column names or row indices."
            )

        # validate missing fields
        missing = [
            field for field in cls.nodes
            if field not in rows
        ]
        if missing:
            raise ValueError(
                f"Missing primary predictors {missing}"
            )

        # this release has complete binary and ordinal fields
        x = rows.loc[:, list(cls.nodes)].copy()
        if not x[list(cls.binary)].isin([0, 1]).all().all():
            raise ValueError(
                "Review missing or non-binary values in the binary predictors."
            )
        if not x[cls.ordinal].isin([0, 1, 2]).all().all():
            raise ValueError(
                "Renal categories must be coded 0, 1, or 2."
            )

        # missing measurements stay in the observed graph input
        measurements = x[list(cls.numeric)]
        if not measurements.dtypes.map(pd.api.types.is_numeric_dtype).all():
            raise ValueError(
                "Measurements and age must be numeric."
            )
        if np.isinf(measurements.to_numpy(dtype = float, na_value = np.nan)).any():
            raise ValueError(
                "Review infinite measurements before preprocessing."
            )

        return x

    @classmethod
    def column_to_node(cls) -> dict[str, str]:
        """ Map the 20 prediction columns to their 19 source nodes in design order """
        return {
            **{field: field for field in cls.numeric},
            **{field: cls.ordinal for field in cls.renal_indicators},
            **{field: field for field in cls.binary}
        }

    def fit(
            self,
            training_rows: pd.DataFrame
    ):
        """ Learn imputation and scaling parameters from the supplied training fold only """
        # a failed refit must not leave the previous fold's estimates in use
        self._numeric_pipeline = None

        # validate the training_rows refers to the training period
        if not self._years(training_rows).between(2019, 2023).all():
            raise ValueError(
                "Fitting is restricted to the 2019-2023 development period."
            )

        x = self.graph_input(rows = training_rows)

        # validate the constant fields
        variation = x.nunique(dropna = True)
        constant = variation.index[variation.lt(2)].tolist()
        if constant:
            raise ValueError(
                f"Review constant or fully missing nodes in this split {constant}"
            )

        # validate the lacking ordinal values
        if set(x[self.ordinal].unique()) != {0, 1, 2}:
            raise ValueError(
                "This fitting split lacks a renal level. Review the contrasts."
            )

        # fit the scaler on the imputed training values
        pipeline = make_pipeline(SimpleImputer(strategy = 'median'), StandardScaler())
        self._numeric_pipeline = pipeline.fit(x[list(self.numeric)])
        return self

    def transform(
            self,
            rows: pd.DataFrame
    ) -> pd.DataFrame:
        """ Apply the fitted pipeline and encode renal levels 1 and 2 relative to level 0 """
        # validate whether preprocessor pipeline has already been fitted
        if self._numeric_pipeline is None:
            raise RuntimeError(
                "Call fit method on the training rows before transform."
            )

        x = self.graph_input(rows = rows)

        # apply transformation on numeric fields
        numeric = pd.DataFrame(
            self._numeric_pipeline.transform(x[list(self.numeric)]),
            columns = list(self.numeric),
            index = x.index
        )

        # reference coding gives level 0 two zeros, both columns share one node
        renal = pd.DataFrame(
            {
                col: x[self.ordinal].eq(level).astype(int)
                for level, col in enumerate(self.renal_indicators, start = 1)
            },
            index = x.index
        )

        return pd.concat(
            [numeric, renal, x[list(self.binary)]],
            axis = 1
        )