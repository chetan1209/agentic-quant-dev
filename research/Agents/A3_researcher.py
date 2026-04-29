from langgraph.graph import StateGraph, START, END
from langchain_anthropic import ChatAnthropic
import pandas as pd
import numpy as np
import json
import io
import contextlib
import logging
from typing import TypedDict, List, Literal
from pydantic import BaseModel
from dotenv import load_dotenv

from Agents.A1_feature_generator import Feature
from Agents.prompts import (
    agent3_plan_analyses_prompt,
    agent3_generate_code_prompt,
    agent3_interpret_results_prompt,
    agent3_generate_strategies_prompt,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

model = ChatAnthropic(model="claude-sonnet-4-6")


# --- Supporting models ---

class Data(BaseModel):
    columns: List[str]
    time_structure: Literal["second", "minute", "hour", "day"]


class AnalysisTask(BaseModel):
    analysis_name: str
    objective: str
    columns_needed: List[str]
    approach: str


class AnalysisPlan(BaseModel):
    tasks: List[AnalysisTask]
    reasoning: str


class GeneratedCode(BaseModel):
    code: str


class ResearchInsight(BaseModel):
    finding: str
    supporting_analyses: List[str]
    implication_for_strategy: str
    confidence: Literal["high", "medium", "low"]


class InterpretedResults(BaseModel):
    insights: List[ResearchInsight]
    overall_market_characterization: str


class TradingStrategy(BaseModel):
    strategy_name: str
    hypothesis: str
    entry_signal: str
    exit_signal: str
    position_sizing_notes: str
    expected_holding_period: str
    key_risks: List[str]
    supporting_insights: List[str]
    priority: Literal["high", "medium", "low"]


class StrategyReport(BaseModel):
    strategies: List[TradingStrategy]
    rejected_ideas: List[str]
    final_researcher_notes: str


# --- State ---

class MyState(TypedDict):
    symbol: str
    dataframe: pd.DataFrame
    data: Data
    features: List[Feature]
    analysis_plan: List[AnalysisTask]
    execution_results: List[dict]
    insights: InterpretedResults
    strategies: StrategyReport


# --- Nodes ---

def plan_analyses(state: MyState) -> MyState:
    logging.info("Node: plan_analyses — calling LLM...")
    df = state['dataframe']
    features = state['features']
    data = state['data']

    df_sample = df.head(10).to_string()
    df_stats = df.describe().to_string()
    df_dtypes = df.dtypes.to_string()

    structured_model = model.with_structured_output(schema=AnalysisPlan)
    prompt = (
        f"{agent3_plan_analyses_prompt}\n\n"
        f"TIME STRUCTURE: {data.time_structure}\n\n"
        f"AVAILABLE COLUMNS:\n{df_dtypes}\n\n"
        f"DATA SAMPLE (first 10 rows):\n{df_sample}\n\n"
        f"SUMMARY STATISTICS:\n{df_stats}\n\n"
        f"FEATURE CATALOG (JSON):\n"
        f"{json.dumps([f.model_dump() for f in features], indent=2)}"
    )
    res = structured_model.invoke(prompt)
    state['analysis_plan'] = res.tasks
    logging.info(f"Node: plan_analyses — done. {len(res.tasks)} analyses planned.")
    return state


def generate_and_execute_code(state: MyState) -> MyState:
    logging.info("Node: generate_and_execute_code — starting...")
    df = state['dataframe'].copy()
    tasks = state['analysis_plan']
    results = []

    code_model = model.with_structured_output(schema=GeneratedCode)

    for task in tasks:
        logging.info(f"  Generating code for: {task.analysis_name}")

        available_cols = [c for c in task.columns_needed if c in df.columns]
        sample_str = df[available_cols].head(5).to_string() if available_cols else df.head(5).to_string()

        prompt = (
            f"{agent3_generate_code_prompt}\n\n"
            f"ANALYSIS TASK:\n"
            f"Name: {task.analysis_name}\n"
            f"Objective: {task.objective}\n"
            f"Columns needed: {task.columns_needed}\n"
            f"Approach: {task.approach}\n\n"
            f"AVAILABLE COLUMNS IN df:\n{list(df.columns)}\n\n"
            f"DATA SAMPLE:\n{sample_str}"
        )
        code_output = code_model.invoke(prompt)
        code = code_output.code

        namespace = {"df": df.copy(), "pd": pd, "np": np}
        stdout_capture = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_capture):
                exec(code, namespace)
            captured = stdout_capture.getvalue()
            result_var = namespace.get("result", None)
            if result_var is not None:
                try:
                    result_str = str(result_var)
                except Exception:
                    result_str = "[result variable could not be serialized]"
                output = captured + "\nresult variable:\n" + result_str
            else:
                output = captured if captured else "[no output produced]"

            results.append({
                "task_name": task.analysis_name,
                "status": "success",
                "output": output,
            })
            logging.info(f"  {task.analysis_name} — success")

        except Exception as e:
            results.append({
                "task_name": task.analysis_name,
                "status": "error",
                "error": str(e),
                "output": None,
            })
            logging.info(f"  {task.analysis_name} — error: {e}")

    state['execution_results'] = results
    logging.info("Node: generate_and_execute_code — done.")
    return state


def interpret_results(state: MyState) -> MyState:
    logging.info("Node: interpret_results — calling LLM...")
    execution_results = state['execution_results']
    features = state['features']

    feature_names = [f.feature_name for f in features]
    results_str = json.dumps(execution_results, indent=2)

    structured_model = model.with_structured_output(schema=InterpretedResults)
    prompt = (
        f"{agent3_interpret_results_prompt}\n\n"
        f"AVAILABLE FEATURES: {feature_names}\n\n"
        f"EXECUTION RESULTS:\n{results_str}"
    )
    res = structured_model.invoke(prompt)
    state['insights'] = res
    logging.info(f"Node: interpret_results — done. {len(res.insights)} insights extracted.")
    return state


def generate_strategies(state: MyState) -> MyState:
    logging.info("Node: generate_strategies — calling LLM...")
    insights = state['insights']

    structured_model = model.with_structured_output(schema=StrategyReport)
    prompt = (
        f"{agent3_generate_strategies_prompt}\n\n"
        f"RESEARCH INSIGHTS:\n{json.dumps(insights.model_dump(), indent=2)}"
    )
    res = structured_model.invoke(prompt)
    state['strategies'] = res
    logging.info(f"Node: generate_strategies — done. {len(res.strategies)} strategies generated.")
    return state


# --- Graph ---

graph = StateGraph(state_schema=MyState)

graph.add_node("plan_analyses", plan_analyses)
graph.add_node("generate_and_execute_code", generate_and_execute_code)
graph.add_node("interpret_results", interpret_results)
graph.add_node("generate_strategies", generate_strategies)

graph.add_edge(START, "plan_analyses")
graph.add_edge("plan_analyses", "generate_and_execute_code")
graph.add_edge("generate_and_execute_code", "interpret_results")
graph.add_edge("interpret_results", "generate_strategies")
graph.add_edge("generate_strategies", END)

agent3 = graph.compile()
