from Agents.A3_researcher import ResearchFamily
from typing import Dict, List, Type
import pandas as pd

from .feature_analysis import FeatureAnalysis
from .microstructure_analysis import MicrostructureAnalysis
from .predictive_modelling import PredictiveModelling
from .regime_analysis import RegimeAnalysis
from .sentiment_analysis import SentimentAnalysis


class DeterministicResearchEngine:

    METHOD_TO_CLASS: Dict[ResearchFamily, Type] = {
        ResearchFamily.FEATURE_ANALYSIS: FeatureAnalysis,
        ResearchFamily.MICROSTRUCTURE_ANALYSIS: MicrostructureAnalysis,
        ResearchFamily.PREDICTIVE_MODELING: PredictiveModelling,
        ResearchFamily.REGIME_ANALYSIS: RegimeAnalysis,
        ResearchFamily.SENTIMENT_ANALYSIS: SentimentAnalysis,
    }

    def __init__(self, df: pd.DataFrame, methods: List[ResearchFamily], sentiment_kwargs: dict = None):
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("df must be a non-empty pandas DataFrame.")

        if not methods:
            raise ValueError("methods list must not be empty.")

        invalid = [m for m in methods if not isinstance(m, ResearchFamily)]
        if invalid:
            raise ValueError(
                f"Unrecognized research method(s): {[str(m) for m in invalid]}. "
                f"Must be ResearchFamily enum values."
            )

        if ResearchFamily.SENTIMENT_ANALYSIS in methods and not sentiment_kwargs:
            raise ValueError(
                "sentiment_kwargs must be provided when SENTIMENT_ANALYSIS is requested. "
                "Required keys: symbol, start_time, end_time."
            )

        self.df = df
        self.methods = methods
        self.sentiment_kwargs = sentiment_kwargs or {}
        self.research_data = {}

    def _get_analysis_class(self, method: ResearchFamily) -> Type:
        if method not in self.METHOD_TO_CLASS:
            raise ValueError(
                f"No analysis class registered for method: {method.value}"
            )
        return self.METHOD_TO_CLASS[method]

    def router(self, method: ResearchFamily) -> dict:
        analysis_cls = self._get_analysis_class(method)

        try:
            if method == ResearchFamily.SENTIMENT_ANALYSIS:
                obj = analysis_cls(df=self.df, **self.sentiment_kwargs)
            else:
                obj = analysis_cls(self.df)
            output = obj.run()

            return {
                "status": "success",
                "method": method.value,
                "analysis_class": analysis_cls.__name__,
                "output": output,
            }

        except Exception as e:
            return {
                "status": "error",
                "method": method.value,
                "analysis_class": analysis_cls.__name__,
                "error": str(e),
                "output": None,
            }

    def route_methods(self):
        for method in self.methods:
            result = self.router(method)
            self.research_data[method.value] = result

    def execute(self) -> dict:
        self.route_methods()
        return self.research_data
