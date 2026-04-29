import pandas as pd
from pydantic import BaseModel
from typing import TypedDict
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

from Agents.A1_feature_generator import Feature
from Agents.prompts import agent2_find_computation_family_prompt, agent2_create_computational_model_prompt
from tools.DCE.computation_spec_models import ComputationFamily, mapping
from tools.DCE.deterministic_computation_engine import DeterministicComputationEngine

import json
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)



model = ChatAnthropic(model="claude-sonnet-4-6")


#creating the state of the agent
class MyState(TypedDict):
    original_df : pd.DataFrame
    feature : Feature
    computational_family : str
    computational_model : BaseModel
    final_df : pd.DataFrame



#first node - finds out the computational family of the feature

def find_computation_family(state : MyState):
    logging.info("Node: find_computation_family — calling LLM...")
    structured_model = model.with_structured_output(schema = ComputationFamily)
    feature = state['feature']
    prompt = agent2_find_computation_family_prompt + f"\n {feature}"
    res = structured_model.invoke(prompt)
    state['computational_family'] = res.family
    logging.info(f"Node: find_computation_family — done. Family: {res.family}")
    return state



def generate_family_model(state : MyState):
    logging.info("Node: generate_family_model — calling LLM...")
    feature = state['feature']
    comp_fam = state['computational_family']
    comp_fam_model = mapping[comp_fam]
    df = state['original_df']
    structured_model = model.with_structured_output(schema = comp_fam_model)
    prompt = (
        agent2_create_computational_model_prompt
    + "\n\nFEATURE OBJECT:\n"
    + json.dumps(feature.model_dump(), indent=2)
    + "\n\nCOMPUTATION FAMILY:\n"
    + str(comp_fam)
    + "\n\nDATASET SCHEMA (AVAILABLE COLUMNS):\n"
    + "\n".join(df.columns)
    )
    res = structured_model.invoke(prompt)
    state['computational_model'] = res
    logging.info(f"Node: generate_family_model — done. Model: {res}")
    return state


def compute_feature(state : MyState):
    logging.info("Node: compute_feature — running DCE...")
    original_df = state['original_df']
    model = state['computational_model']
    engine = DeterministicComputationEngine(original_df)
    engine.execute(model)
    new_df = engine.get_dataframe()
    state['final_df'] = new_df
    logging.info("Node: compute_feature — done.")
    return state



#Initializing the graph
graph = StateGraph(state_schema = MyState)

#Adding the nodes of the graph
graph.add_node("find_computational_family", find_computation_family)
graph.add_node("generate_family_model", generate_family_model)
graph.add_node("compute_feature", compute_feature)

#Creating the edges
graph.add_edge(START, "find_computational_family")
graph.add_edge("find_computational_family", "generate_family_model")
graph.add_edge("generate_family_model", "compute_feature")
graph.add_edge("compute_feature", END)

#Compiling the graph
agent2 = graph.compile()





