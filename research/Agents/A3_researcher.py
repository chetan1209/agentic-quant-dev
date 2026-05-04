"""
A3_researcher.py
----------------
Research agent: analyses the feature-enriched dataframe and generates
intraday trading strategies.

NCSA version: replaces ChatAnthropic with direct NCSA calls via ncsa_llm.
Same 4-node LangGraph structure, same prompts, same Pydantic schemas.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contextlib
import io
import json
import logging
from typing import List, Literal, Optional, TypedDict

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from Agents.A1_feature_generator import Feature
from Agents.prompts import (
    agent3_generate_code_prompt,
    agent3_generate_strategies_prompt,
    agent3_interpret_results_prompt,
    agent3_plan_analyses_prompt,
)
from ncsa_llm import call_ncsa, ncsa_structured, parse_json

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# Pydantic schemas (unchanged)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class MyState(TypedDict):
    symbol: str
    dataframe: pd.DataFrame
    data: Data
    features: List[Feature]
    analysis_plan: List[AnalysisTask]
    execution_results: List[dict]
    insights: InterpretedResults
    strategies: StrategyReport


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def plan_analyses(state: MyState) -> MyState:
    logging.info("Node: plan_analyses — calling NCSA...")
    df       = state['dataframe']
    features = state['features']
    data     = state['data']

    prompt = (
        f"{agent3_plan_analyses_prompt}\n\n"
        f"TIME STRUCTURE: {data.time_structure}\n\n"
        f"AVAILABLE COLUMNS:\n{df.dtypes.to_string()}\n\n"
        f"DATA SAMPLE (first 10 rows):\n{df.head(10).to_string()}\n\n"
        f"SUMMARY STATISTICS:\n{df.describe().to_string()}\n\n"
        f"FEATURE CATALOG (JSON):\n"
        f"{json.dumps([f.model_dump() for f in features], indent=2)}"
    )

    res = ncsa_structured(AnalysisPlan, prompt, context="A3-plan-analyses")

    if res is None:
        # Fallback: one generic analysis
        res = AnalysisPlan(
            tasks=[AnalysisTask(
                analysis_name="basic_return_autocorrelation",
                objective="Check if lagged returns predict next-period returns",
                columns_needed=["returns"],
                approach="Compute rolling autocorrelation of returns at lag 1 and 5",
            )],
            reasoning="Fallback — NCSA unavailable",
        )

    state['analysis_plan'] = res.tasks
    logging.info("Node: plan_analyses — %d analyses planned.", len(res.tasks))
    return state


def generate_and_execute_code(state: MyState) -> MyState:
    logging.info("Node: generate_and_execute_code — starting...")
    df      = state['dataframe'].copy()
    tasks   = state['analysis_plan']
    results = []

    for task in tasks:
        logging.info("  Generating code for: %s", task.analysis_name)

        available_cols = [c for c in task.columns_needed if c in df.columns]
        sample_str = (
            df[available_cols].head(5).to_string()
            if available_cols else df.head(5).to_string()
        )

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

        code_res = ncsa_structured(GeneratedCode, prompt, context=f"A3-codegen-{task.analysis_name}")
        if code_res is None:
            results.append({"task_name": task.analysis_name, "status": "error",
                            "error": "code generation failed", "output": None})
            continue

        code      = code_res.code
        namespace = {"df": df.copy(), "pd": pd, "np": np}
        stdout_capture = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_capture):
                exec(code, namespace)  # noqa: S102
            captured   = stdout_capture.getvalue()
            result_var = namespace.get("result")
            output = captured
            if result_var is not None:
                output += "\nresult variable:\n" + str(result_var)
            if not output.strip():
                output = "[no output produced]"
            results.append({"task_name": task.analysis_name, "status": "success", "output": output})
            logging.info("  %s — success", task.analysis_name)
        except Exception as exc:
            results.append({"task_name": task.analysis_name, "status": "error",
                            "error": str(exc), "output": None})
            logging.info("  %s — error: %s", task.analysis_name, exc)

    state['execution_results'] = results
    logging.info("Node: generate_and_execute_code — done. %d tasks run.", len(results))
    return state


def interpret_results(state: MyState) -> MyState:
    logging.info("Node: interpret_results — calling NCSA...")
    execution_results = state['execution_results']
    features          = state['features']

    prompt = (
        f"{agent3_interpret_results_prompt}\n\n"
        f"AVAILABLE FEATURES: {[f.feature_name for f in features]}\n\n"
        f"EXECUTION RESULTS:\n{json.dumps(execution_results, indent=2)}"
    )

    res = ncsa_structured(InterpretedResults, prompt, context="A3-interpret")

    if res is None:
        res = InterpretedResults(
            insights=[],
            overall_market_characterization="Could not interpret results — NCSA unavailable.",
        )

    state['insights'] = res
    logging.info("Node: interpret_results — %d insights extracted.", len(res.insights))
    return state


def generate_strategies(state: MyState) -> MyState:
    logging.info("Node: generate_strategies — calling NCSA...")
    insights = state['insights']

    prompt = (
        f"{agent3_generate_strategies_prompt}\n\n"
        f"RESEARCH INSIGHTS:\n{json.dumps(insights.model_dump(), indent=2)}"
    )

    res = ncsa_structured(StrategyReport, prompt, context="A3-strategies")

    if res is None:
        res = StrategyReport(
            strategies=[],
            rejected_ideas=[],
            final_researcher_notes="Strategy generation failed — NCSA unavailable.",
        )

    state['strategies'] = res
    logging.info("Node: generate_strategies — %d strategies generated.", len(res.strategies))
    return state


# ---------------------------------------------------------------------------
# Graph (structure unchanged)
# ---------------------------------------------------------------------------

graph = StateGraph(state_schema=MyState)

graph.add_node("plan_analyses",             plan_analyses)
graph.add_node("generate_and_execute_code", generate_and_execute_code)
graph.add_node("interpret_results",         interpret_results)
graph.add_node("generate_strategies",       generate_strategies)

graph.add_edge(START,                        "plan_analyses")
graph.add_edge("plan_analyses",              "generate_and_execute_code")
graph.add_edge("generate_and_execute_code",  "interpret_results")
graph.add_edge("interpret_results",          "generate_strategies")
graph.add_edge("generate_strategies",        END)

agent3 = graph.compile()
