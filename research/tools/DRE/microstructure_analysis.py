import pandas as pd
from sklearn.linear_model import LinearRegression
from .research_spec_models import MicrostructureAnalysisModel
'''
CALCULATE KYLE'S LAMBDA
SIGNED VOLUME, VOLUME IMBALANCE, TRADE INTENSITY HAVE ALREADY BEEN CALCULATED
'''

class MicrostructureAnalysis:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def calculate_kyle_lambda(self):
        temp = self.df[["signed_volume", "returns"]].dropna().copy()

        x = temp["signed_volume"].values.reshape(-1, 1)
        y = temp["returns"].values

        model = LinearRegression()
        model.fit(x, y)

        return {
            "kyles_lambda": model.coef_[0],
            "intercept": model.intercept_,
            "r_squared": model.score(x, y),
            "n_obs": len(temp),
        }
    
    def run(self) -> MicrostructureAnalysisModel:
        result = self.calculate_kyle_lambda()
        return MicrostructureAnalysisModel(
            kyles_lambda=result["kyles_lambda"],
            intercept=result["intercept"],
            score=result["r_squared"],
            n_obs=result["n_obs"],
        )


