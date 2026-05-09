import logging
import json

from techniques.prepare_data import driver
from Agents.A1_feature_generator import agent1, Feature
from Agents.A2_feature_computer import agent2
from Agents.A3_researcher import agent3, Data, StrategyReport

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

_RESOLUTION_TO_TIME_STRUCTURE = {
    "1s":   "second",
    "2s":   "second",
    "3s":   "second",
    "1min": "minute",
    "2min": "minute",
    "3min": "minute",
    "5min": "minute",
    "1h":   "hour",
    "1d":   "day",
}


def run_pipeline(
    symbol: str = "SPY",
    resolution: str = "3min",
    priority_filter: bool = True,
) -> StrategyReport:
    """
    Runs the full pipeline from raw data to trading strategies.

    Parameters
    ----------
    symbol : str
        Ticker symbol for the data being analysed.
    resolution : str
        Bar resolution used by driver() — must match the value hardcoded in
        techniques/prepare_data.py (default "3min").
    priority_filter : bool
        If True, only features with priority=="high" or
        implementation_feasibility=="high" are passed through Agent 2.
        Set to False to compute every feature in the catalog (slow).

    Returns
    -------
    StrategyReport
        Pydantic object containing 5-7 trading strategies, rejected ideas,
        and final researcher notes.
    """

    # ------------------------------------------------------------------
    # Step 1: Load raw data
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 1 — Loading raw data")
    logging.info("=" * 60)
    raw_df = driver()
    logging.info(f"Raw DataFrame shape: {raw_df.shape}")
    logging.info(f"Columns: {list(raw_df.columns)}")

    # ------------------------------------------------------------------
    # Step 2: Agent 1 — Feature planning
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 2 — Agent 1: Feature planning")
    logging.info("=" * 60)
    result1 = agent1.invoke({"dataframe": raw_df})
    features_data = result1["features_data"]
    logging.info(f"Agent 1 produced {len(features_data)} feature specs")
    logging.info(f"Research summary: {result1['research_summary']}")

    # ------------------------------------------------------------------
    # Step 3: Reconstruct Feature objects and apply priority filter
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 3 — Reconstructing Feature objects")
    logging.info("=" * 60)
    all_features = [
        Feature(**row.to_dict()) for _, row in features_data.iterrows()
    ]

    if priority_filter:
        features_to_compute = [
            f for f in all_features
            if f.priority == "high" or f.implementation_feasibility == "high"
        ]
        logging.info(
            f"Priority filter ON: {len(features_to_compute)} / {len(all_features)} "
            f"features selected for computation"
        )
    else:
        features_to_compute = all_features
        logging.info(
            f"Priority filter OFF: computing all {len(all_features)} features"
        )

    # ------------------------------------------------------------------
    # Step 4: Agent 2 loop — Feature computation (chained)
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 4 — Agent 2: Feature computation loop")
    logging.info("=" * 60)
    current_df = raw_df.copy()
    successfully_computed: list[Feature] = []

    for i, feature in enumerate(features_to_compute, start=1):
        logging.info(
            f"  [{i}/{len(features_to_compute)}] Computing: {feature.feature_name}"
        )
        try:
            result2 = agent2.invoke({
                "original_df": current_df,
                "feature": feature,
            })
            current_df = result2["final_df"]
            successfully_computed.append(feature)
            logging.info(f"    OK — df now has {len(current_df.columns)} columns")
        except Exception as e:
            logging.warning(
                f"    FAILED — {feature.feature_name}: {e} — skipping, df unchanged"
            )

    logging.info(
        f"Agent 2 loop complete: {len(successfully_computed)} / "
        f"{len(features_to_compute)} features successfully computed"
    )
    logging.info(f"Enriched DataFrame shape: {current_df.shape}")

    # ------------------------------------------------------------------
    # Step 5: Build Data object for Agent 3
    # ------------------------------------------------------------------
    time_structure = _RESOLUTION_TO_TIME_STRUCTURE.get(resolution, "minute")
    data_obj = Data(
        columns=list(current_df.columns),
        time_structure=time_structure,
    )

    # ------------------------------------------------------------------
    # Step 6: Agent 3 — Research and strategy generation
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 6 — Agent 3: Research and strategy generation")
    logging.info("=" * 60)
    result3 = agent3.invoke({
        "symbol": symbol,
        "dataframe": current_df,
        "data": data_obj,
        "features": successfully_computed,
    })
    strategies: StrategyReport = result3["strategies"]

    # ------------------------------------------------------------------
    # Step 7: Print results
    # ------------------------------------------------------------------
    logging.info("=" * 60)
    logging.info("STEP 7 — Results")
    logging.info("=" * 60)
    _print_strategy_report(strategies)

    return strategies


def _print_strategy_report(report: StrategyReport) -> None:
    print("\n" + "=" * 60)
    print("TRADING STRATEGY REPORT")
    print("=" * 60)

    for i, s in enumerate(report.strategies, start=1):
        print(f"\n[{i}] {s.strategy_name}  (priority: {s.priority})")
        print(f"    Hypothesis     : {s.hypothesis}")
        print(f"    Entry signal   : {s.entry_signal}")
        print(f"    Exit signal    : {s.exit_signal}")
        print(f"    Holding period : {s.expected_holding_period}")
        print(f"    Position sizing: {s.position_sizing_notes}")
        print(f"    Key risks      : {'; '.join(s.key_risks)}")
        print(f"    Supported by   : {', '.join(s.supporting_insights)}")

    if report.rejected_ideas:
        print("\nREJECTED IDEAS")
        for idea in report.rejected_ideas:
            print(f"  - {idea}")

    print(f"\nRESEARCHER NOTES\n{report.final_researcher_notes}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_pipeline(symbol="SPY", resolution="3min", priority_filter=True)
