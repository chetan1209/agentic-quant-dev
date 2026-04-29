
import pandas as pd
import numpy as np
from .research_spec_models import FeatureAnalysisModel


'''
self.ps_coef - contains the pearson-spearman co-efficient for each column along with the future returns
It is a dictionary with the column name as key and the value is a dictionary with first key as pearson co-efficient and second key as spearman co-efficient

self.quantile_analysis_data - contains data related to quantile analysis. It is a dictionarty with first key as spread, the second key is a dictionary which contains the 
mean future returns of each bucket, and the last key is also a dictionary that contains the count of values in each bucket.

self.cross_cor_data - contains data related to cross correlation. Multiple lags for future returns are taken - the correlation between each of the columns and the particular future lag is calculated and stored. Keys are the different input columns. The values are dictionaries having key as the return lag and value as the
corresponding correlation coefficient.

SOME ML BASED FEATURE IMPORTANCE TECHNIQUES HAVE TO BE ADDED
'''


class FeatureAnalysis:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["target_returns"] = self.df["returns"].shift(-1)

        self.ps_coef = {}
        self.quantile_analysis_data = {}
        self.cross_corr_data = {}

    def _get_feature_columns(self):
        return [
            col
            for col in self.df.select_dtypes(include=[np.number]).columns
            if col not in ["target_returns"]
        ]

    def find_pearson_spearman_coefficient(self):
        cols = self._get_feature_columns()

        for col in cols:
            p_coef = self.df[col].corr(self.df["target_returns"], method="pearson")
            s_coef = self.df[col].corr(self.df["target_returns"], method="spearman")
            self.ps_coef[col] = {
                "pearson": p_coef,
                "spearman": s_coef,
            }

    def perform_quantile_analysis(self):
        cols = self._get_feature_columns()
        labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]

        for col in cols:
            temp_df = self.df[[col, "target_returns"]].dropna().copy()

            temp_df["quartile"] = pd.qcut(
                temp_df[col], q=5, labels=labels, duplicates="drop"
            )

            self.quantile_analysis_data[col] = {
                "mean_future_return": {},
                "median_future_return": {},
                "count": {},
                "spread": None,
            }

            for label in labels:
                bucket = temp_df[temp_df["quartile"] == label]
                self.quantile_analysis_data[col]["mean_future_return"][label] = bucket["target_returns"].mean()
                self.quantile_analysis_data[col]["median_future_return"][label] = bucket["target_returns"].median()
                self.quantile_analysis_data[col]["count"][label] = bucket["target_returns"].count()

            q1 = self.quantile_analysis_data[col]["mean_future_return"].get("Q1")
            q5 = self.quantile_analysis_data[col]["mean_future_return"].get("Q5")

            if q1 is not None and q5 is not None:
                self.quantile_analysis_data[col]["spread"] = q5 - q1

    def calculate_cross_correlation(self):
        lags = range(1, 6)
        cols = [
            col for col in self._get_feature_columns()
            if col != "returns"
        ]

        for col in cols:
            self.cross_corr_data[col] = {}

        for lag in lags:
            temp_df = self.df.copy()
            col_name = f"future_return_lag_{lag}"
            temp_df[col_name] = temp_df["returns"].shift(-lag)
            temp_df = temp_df.dropna()

            for col in cols:
                corr = temp_df[col].corr(temp_df[col_name])
                self.cross_corr_data[col][col_name] = corr

    def run(self) -> FeatureAnalysisModel:
        self.find_pearson_spearman_coefficient()
        self.perform_quantile_analysis()
        self.calculate_cross_correlation()

        return FeatureAnalysisModel(
            ps_coef_data=self.ps_coef,
            quantile_analysis_data=self.quantile_analysis_data,
            cross_corr_data=self.cross_corr_data,
        )