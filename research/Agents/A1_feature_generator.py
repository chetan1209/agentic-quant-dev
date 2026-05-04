import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from langgraph.graph import START, END, StateGraph
from typing import TypedDict, List, Literal, Optional
from pydantic import BaseModel
from dotenv import load_dotenv
from Agents.prompts import agent1_feature_prompt
from techniques.prepare_data import driver
from ncsa_llm import ncsa_structured

load_dotenv()


class Feature(BaseModel):
    feature_name: str
    category: str
    derived_from: List[str]
    definition: str
    economic_or_microstructure_rationale: str
    time_basis: str
    typical_transformations: List[str]
    parameterization_notes: str
    expected_use: str
    implementation_feasibility: Literal["high", "medium", "low"]
    leakage_risk: str
    redundancy_notes: str
    priority: Literal["high", "medium", "low"]


class ResearcherSummary(BaseModel):
    most_promising_feature_families: List[str]
    main_hypotheses: List[str]
    important_caveats: List[str]


class RejectedFeature(BaseModel):
    feature_idea: str
    reason_for_rejection: str


class FeaturePlannerOutput(BaseModel):
    feature_catalog: List[Feature]
    rejected_feature_ideas: List[RejectedFeature]
    researcher_style_summary: ResearcherSummary


class MyState(TypedDict):
    dataframe: pd.DataFrame
    failure_context: Optional[str]
    features_data: pd.DataFrame
    research_summary: dict
    rejected_features: dict


graph = StateGraph(state_schema=MyState)


def execute_computation(state: MyState) -> MyState:
    initial_df = state['dataframe']
    failure_ctx = state.get('failure_context') or ""

    prompt = (
        f"{agent1_feature_prompt}\n\n"
        f"Following is the dataframe:\n{initial_df}"
    )
    if failure_ctx:
        prompt += f"\n\n{failure_ctx}"

    res = ncsa_structured(FeaturePlannerOutput, prompt, context="A1-feature-planning")

    if res is None:
        # Fallback: empty catalog so pipeline can continue
        res = FeaturePlannerOutput(
            feature_catalog=[],
            rejected_feature_ideas=[],
            researcher_style_summary=ResearcherSummary(
                most_promising_feature_families=[],
                main_hypotheses=[],
                important_caveats=["LLM unavailable — no features planned"],
            ),
        )

    state['features_data'] = pd.DataFrame([f.model_dump() for f in res.feature_catalog])
    state['research_summary'] = res.researcher_style_summary.model_dump()
    state['rejected_features'] = [r.model_dump() for r in res.rejected_feature_ideas]
    return state


graph.add_node("execute_computation", execute_computation)
graph.add_edge(START, "execute_computation")
graph.add_edge("execute_computation", END)

agent1 = graph.compile()
