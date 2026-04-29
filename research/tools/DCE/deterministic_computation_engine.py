from typing import Any, Dict, Type

# Import your spec models
from tools.DCE.computation_spec_models import (
    AccelerationModel,
    CumulativeExpandingModel,
    DifferenceChangeModel,
    InteractionModel,
    LagShiftModel,
    RawIdentityModel,
    RegimeStateModel,
    RollingDependenceModel,
    RollingNormalizationModel,
    RollingStatModel,
    ThresholdFlagModel,
)

# Import your handlers
from .acceleration import AccelerationHandler
from .cumulative_expanding import CumulativeExpandingHandler
from .difference_change import DifferenceChangeHandler
from .interaction import InteractionHandler
from .lag_shift import LagShiftHandler
from .raw_identity import RawIdentityHandler
from .regime_state import RegimeStateHandler
from .rolling_dependence import RollingDependenceHandler
from .rolling_normalization import RollingNormalizationHandler
from .rolling_stat import RollingStatHandler
from .threshold_flag import ThresholdFlagHandler


class DeterministicComputationEngine:
    """
    Umbrella deterministic computation engine.

    Responsibilities:
    - accept a family-specific Pydantic spec
    - route it to the correct handler
    - instantiate the handler with df + spec params
    - execute the computation
    - validate output
    - return structured execution metadata
    """

    SPEC_TO_HANDLER: Dict[Type, Type] = {
        AccelerationModel: AccelerationHandler,
        CumulativeExpandingModel: CumulativeExpandingHandler,
        DifferenceChangeModel: DifferenceChangeHandler,
        InteractionModel: InteractionHandler,
        LagShiftModel: LagShiftHandler,
        RawIdentityModel: RawIdentityHandler,
        RegimeStateModel: RegimeStateHandler,
        RollingDependenceModel: RollingDependenceHandler,
        RollingNormalizationModel: RollingNormalizationHandler,
        RollingStatModel: RollingStatHandler,
        ThresholdFlagModel: ThresholdFlagHandler,
    }

    def __init__(self, df):
        self.df = df

    def _get_handler_class(self, spec: Any) -> Type:
        spec_type = type(spec)

        if spec_type not in self.SPEC_TO_HANDLER:
            raise ValueError(
                f"No handler registered for spec type: {spec_type.__name__}"
            )

        return self.SPEC_TO_HANDLER[spec_type]

    def _build_handler(self, spec: Any):
        """
        Convert a spec model into a handler instance.
        Assumes:
        - spec fields align with handler constructor args
        - handler constructor expects df plus the spec fields
        """
        handler_cls = self._get_handler_class(spec)
        spec_dict = spec.model_dump()

        handler = handler_cls(df=self.df, **spec_dict)
        return handler

    def execute(self, spec: Any) -> Dict[str, Any]:
        """
        Execute a single computation spec.
        Returns structured execution metadata.
        """
        handler = self._build_handler(spec)

        try:
            self.df = handler.compute()
            validation_passed = handler.validate_output()

            return {
                "status": "success",
                "feature_name": spec.feature_name,
                "spec_type": type(spec).__name__,
                "handler_name": type(handler).__name__,
                "validation_passed": validation_passed,
                "dataframe": self.df,
            }

        except Exception as e:
            return {
                "status": "error",
                "feature_name": getattr(spec, "feature_name", None),
                "spec_type": type(spec).__name__,
                "handler_name": type(handler).__name__,
                "validation_passed": False,
                "error": str(e),
                "dataframe": self.df,
            }

    def get_dataframe(self):
        return self.df