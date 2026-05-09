from pydantic import BaseModel
from typing import Optional, Literal, List


class ComputationFamily(BaseModel):
    family : Literal[
    "acceleration",
    "cumulative_expanding",
    "difference_change",
    "interaction",
    "lag_shift",
    "raw_identity",
    "regime_state",
    "rolling_dependence",
    "rolling_normalization",
    "rolling_stat",
    "threshold_flag"
]



class AccelerationModel(BaseModel):
    feature_name : str
    source_col : str
    lag : int
    change_type : Literal["absolute", "relative"]
    fillna_value : Optional[int | float] = None


class CumulativeExpandingModel(BaseModel):
    feature_name : str
    source_col : str
    expanding_type : Literal["cumsum", "cummax", "cummin", "expanding_mean", "expanding_std"]
    min_periods : int
    fillna_value : Optional[int | float] = None


class DifferenceChangeModel(BaseModel):
    feature_name : str
    source_col : str
    lag : int
    change_type : Literal["absolute", "relative", "pct"]
    fillna_value : Optional[int | float] = None


class InteractionModel(BaseModel):
    feature_name : str
    left_input : str
    right_input : str
    operation_type : Literal["add", "subtract", "multiply", "divide"]
    fillna_value : Optional[int | float] = None


class LagShiftModel(BaseModel):
    feature_name : str
    source_col : str
    lag : int
    fillna_value : Optional[int | float] = None


class RawIdentityModel(BaseModel):
    feature_name : str
    source_col : str
    dtype_cast : Optional[str] = None
    fillna_value : Optional[int | float | bool | str] = None


class RegimeStateModel(BaseModel):
    feature_name : str
    source_col : str
    regime_method : Literal["threshold", "quantile_bucket", "sign_state"]
    output_type : Literal["string", "int", "category"]
    threshold : Optional[float] = None
    upper_threshold : Optional[float] = None
    n_buckets : Optional[int] = None
    labels : Optional[List[str]] = None
    fillna_value : Optional[int | float | str] = None


class RollingDependenceModel(BaseModel):
    feature_name : str
    left_input : str
    right_input : str
    window : int
    dependence_type : Literal["correlation", "covariance"]
    min_periods : int
    fillna_value : Optional[int | float] = None


class RollingNormalizationModel(BaseModel):
    feature_name : str
    source_col : str
    window : int
    normalization_type : Literal["zscore", "demean", "ratio_to_mean"]
    min_periods : int
    fillna_value : Optional[int | float] = None


class RollingStatModel(BaseModel):
    feature_name : str
    source_col : str
    window : int
    stat_type : Literal["mean", "std", "sum", "min", "max", "median"]
    min_periods : int
    fillna_value : Optional[int | float] = None


class ThresholdFlagModel(BaseModel):
    feature_name : str
    source_col : str
    comparison_type : Literal["gt", "ge", "lt", "le", "between", "eq", "ne"]
    threshold : float
    output_type : Literal["int", "bool"]
    upper_threshold : Optional[float] = None
    fillna_value : Optional[int | float | bool] = None



mapping = {"acceleration" : AccelerationModel,
    "cumulative_expanding" : CumulativeExpandingModel,
    "difference_change" : DifferenceChangeModel,
    "interaction" : InteractionModel,
    "lag_shift" : LagShiftModel,
    "raw_identity" : RawIdentityModel,
    "regime_state" : RegimeStateModel,
    "rolling_dependence" : RollingDependenceModel,
    "rolling_normalization" : RollingNormalizationModel,
    "rolling_stat" : RollingStatModel,
    "threshold_flag" : ThresholdFlagModel}