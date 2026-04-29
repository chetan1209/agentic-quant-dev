import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from langgraph.graph import START, END, StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic
from typing import TypedDict, List, Literal
from pydantic import BaseModel
from dotenv import load_dotenv
from Agents.prompts import agent1_feature_prompt
from techniques.prepare_data import driver

load_dotenv()

model = ChatAnthropic(model="claude-sonnet-4-6")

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
    features_data : pd.DataFrame
    research_summary: dict
    rejected_features : dict


graph = StateGraph(state_schema = MyState)


def execute_computation(state : MyState) -> MyState:
    structured_model = model.with_structured_output(FeaturePlannerOutput)
    initial_prompt = agent1_feature_prompt
    initial_df = state['dataframe']
    prompt = f"{initial_prompt} \n following is the dataframe \n {initial_df}"
    res = structured_model.invoke(prompt)
    state['features_data'] = pd.DataFrame([f.model_dump() for f in res.feature_catalog])
    state['research_summary'] = res.researcher_style_summary.model_dump()
    state['rejected_features'] = [r.model_dump() for r in res.rejected_feature_ideas]
    return state


graph.add_node("execute_computation", execute_computation)
graph.add_edge(START, "execute_computation")
graph.add_edge("execute_computation", END)


agent1 = graph.compile()



