"""
A2_feature_computer.py
----------------------
Computes features planned by A1 using the Deterministic Computation Engine (DCE).

NCSA version: instead of 2 LLM calls per feature (O(2N)), we make 2 batch calls
total — one to classify all features, one to generate all specs — then run the
DCE deterministically for each.  This keeps runtime predictable (~2 NCSA calls
regardless of how many features A1 proposed).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
from typing import List, Tuple

import pandas as pd
from pydantic import BaseModel
from dotenv import load_dotenv

from Agents.A1_feature_generator import Feature
from Agents.prompts import (
    agent2_find_computation_family_prompt,
    agent2_create_computational_model_prompt,
)
from tools.DCE.computation_spec_models import (
    ComputationFamily, mapping,
    AccelerationModel, CumulativeExpandingModel, DifferenceChangeModel,
    InteractionModel, LagShiftModel, RawIdentityModel, RegimeStateModel,
    RollingDependenceModel, RollingNormalizationModel, RollingStatModel,
    ThresholdFlagModel,
)
from tools.DCE.deterministic_computation_engine import DeterministicComputationEngine
from ncsa_llm import call_ncsa, parse_json

load_dotenv()
log = logging.getLogger("A2")

# ---------------------------------------------------------------------------
# Schema descriptions injected into the batch spec-generation prompt
# ---------------------------------------------------------------------------

_FAMILY_SCHEMAS = {
    "acceleration":          AccelerationModel,
    "cumulative_expanding":  CumulativeExpandingModel,
    "difference_change":     DifferenceChangeModel,
    "interaction":           InteractionModel,
    "lag_shift":             LagShiftModel,
    "raw_identity":          RawIdentityModel,
    "regime_state":          RegimeStateModel,
    "rolling_dependence":    RollingDependenceModel,
    "rolling_normalization": RollingNormalizationModel,
    "rolling_stat":          RollingStatModel,
    "threshold_flag":        ThresholdFlagModel,
}

_SCHEMA_HINT = "\n".join(
    f"  {name}: {json.dumps(model.model_json_schema()['properties'], indent=4)}"
    for name, model in _FAMILY_SCHEMAS.items()
)


# ---------------------------------------------------------------------------
# Batch classification
# ---------------------------------------------------------------------------

def _batch_classify(features: List[Feature]) -> dict:
    """
    Classify all features in ONE NCSA call.
    Returns {feature_name -> family_string}.
    """
    families = list(_FAMILY_SCHEMAS.keys())
    feature_list = json.dumps(
        [{"feature_name": f.feature_name, "definition": f.definition,
          "typical_transformations": f.typical_transformations,
          "derived_from": f.derived_from}
         for f in features],
        indent=2,
    )

    prompt = (
        f"{agent2_find_computation_family_prompt}\n\n"
        f"Classify ALL of the following {len(features)} features. "
        f"Each must map to exactly one of: {families}.\n\n"
        f"FEATURES:\n{feature_list}\n\n"
        f"Return ONLY a JSON array:\n"
        f'[{{"feature_name": "...", "family": "..."}}, ...]'
    )

    raw = call_ncsa(prompt, context="A2-classify-batch")
    if raw is None:
        return {}

    parsed = parse_json(raw, context="A2-classify-batch")
    if not isinstance(parsed, list):
        return {}

    result = {}
    for item in parsed:
        name   = item.get("feature_name", "")
        family = item.get("family", "")
        if name and family in _FAMILY_SCHEMAS:
            result[name] = family

    log.info("A2 batch classify: %d / %d features classified", len(result), len(features))
    return result


# ---------------------------------------------------------------------------
# Batch spec generation
# ---------------------------------------------------------------------------

def _batch_spec(features: List[Feature], family_map: dict,
                available_columns: List[str]) -> dict:
    """
    Generate computation specs for ALL features in ONE NCSA call.
    Returns {feature_name -> spec_dict}.
    """
    items = []
    for f in features:
        family = family_map.get(f.feature_name)
        if family:
            items.append({
                "feature_name": f.feature_name,
                "family":       family,
                "definition":   f.definition,
                "derived_from": f.derived_from,
                "parameterization_notes": f.parameterization_notes,
            })

    if not items:
        return {}

    prompt = (
        f"{agent2_create_computational_model_prompt}\n\n"
        f"AVAILABLE COLUMNS IN DATASET:\n{available_columns}\n\n"
        f"FAMILY SCHEMAS (use the correct one per family):\n{_SCHEMA_HINT}\n\n"
        f"FEATURES TO SPEC ({len(items)} total):\n"
        f"{json.dumps(items, indent=2)}\n\n"
        f"For each feature, produce the parameter spec matching its family schema.\n"
        f"Return ONLY a JSON array:\n"
        f'[{{"feature_name": "...", "family": "...", "spec": {{...}}}}, ...]'
    )

    raw = call_ncsa(prompt, context="A2-spec-batch")
    if raw is None:
        return {}

    parsed = parse_json(raw, context="A2-spec-batch")
    if not isinstance(parsed, list):
        return {}

    result = {}
    for item in parsed:
        name = item.get("feature_name", "")
        spec = item.get("spec")
        if name and isinstance(spec, dict):
            result[name] = spec

    log.info("A2 batch spec: %d / %d specs generated", len(result), len(items))
    return result


# ---------------------------------------------------------------------------
# Public API — called by mcp_server._run_research_pipeline
# ---------------------------------------------------------------------------

def compute_features_batch(
    features: List[Feature],
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Feature]]:
    """
    Classify + spec all features in 2 NCSA calls, then execute via DCE.

    Returns:
        (augmented_df, list_of_successfully_computed_features)
    """
    if not features:
        return df.copy(), []

    available_cols = list(df.columns)

    # ── 1. Classify all features (1 NCSA call) ──────────────────────────────
    family_map = _batch_classify(features)

    # ── 2. Generate all specs (1 NCSA call) ─────────────────────────────────
    spec_map = _batch_spec(features, family_map, available_cols)

    # ── 3. Execute deterministically via DCE ────────────────────────────────
    current_df = df.copy()
    computed: List[Feature] = []

    for i, feature in enumerate(features, 1):
        name   = feature.feature_name
        family = family_map.get(name)
        spec_d = spec_map.get(name)

        if not family or not spec_d:
            log.warning("[%d/%d] %s — no family/spec, skipping", i, len(features), name)
            continue

        model_cls = _FAMILY_SCHEMAS.get(family)
        if model_cls is None:
            log.warning("[%d/%d] %s — unknown family '%s', skipping", i, len(features), name, family)
            continue

        try:
            spec_model = model_cls(**spec_d)
            engine     = DeterministicComputationEngine(current_df)
            engine.execute(spec_model)
            current_df = engine.get_dataframe()
            computed.append(feature)
            log.info("[%d/%d] %s — computed OK (%s)", i, len(features), name, family)
        except Exception as exc:
            log.warning("[%d/%d] %s — DCE failed: %s", i, len(features), name, exc)

    log.info("A2 done: %d / %d features computed. df shape: %s",
             len(computed), len(features), current_df.shape)
    return current_df, computed


# ---------------------------------------------------------------------------
# Backward-compat shim (mcp_server still imports agent2 in some paths)
# ---------------------------------------------------------------------------

class _Agent2Shim:
    """Thin wrapper so mcp_server can do agent2.invoke({...}) if needed."""
    def invoke(self, state: dict) -> dict:
        feature = state["feature"]
        df      = state["original_df"]
        new_df, computed = compute_features_batch([feature], df)
        return {"final_df": new_df}


agent2 = _Agent2Shim()
