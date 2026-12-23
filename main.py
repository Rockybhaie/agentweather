"""AgentWeather command-line entry point.

    python main.py backfill [--days 365]      # historical feature pipeline
    python main.py ingest                     # hourly feature pipeline
    python main.py train [--reason daily]     # training pipeline
    python main.py agents [--mode auto]       # LangGraph agents (forecast/alert/report/drift)
    python main.py hourly                     # ingest + agents
    python main.py eda                        # EDA report (reports/eda)
    python main.py evaluate-agents            # alert quality / drift detection / LLM failures
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AgentWeather pipelines")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("backfill")
    p.add_argument("--days", type=int, default=None)
    sub.add_parser("ingest")
    p = sub.add_parser("train")
    p.add_argument("--reason", default="scheduled")
    p.add_argument("--models", default=None, help="comma separated subset of model types")
    p.add_argument("--no-explain", action="store_true")
    p = sub.add_parser("agents")
    p.add_argument("--mode", default="auto", choices=["auto", "hourly", "daily"])
    p.add_argument("--force-report", action="store_true")
    p = sub.add_parser("hourly")
    p.add_argument("--mode", default="auto", choices=["auto", "hourly", "daily"])
    sub.add_parser("eda")
    p = sub.add_parser("evaluate-agents")
    p.add_argument("--drift-trials", type=int, default=40)
    args = parser.parse_args(argv)

    from agentweather import config
    from agentweather.store import get_store

    if args.cmd == "backfill":
        from agentweather.pipelines import backfill
        result = backfill.run(days=args.days or config.BACKFILL_DAYS)
    elif args.cmd == "ingest":
        from agentweather.pipelines import feature_pipeline
        result = feature_pipeline.run()
    elif args.cmd == "train":
        from agentweather.pipelines import training_pipeline
        models = args.models.split(",") if args.models else None
        result = training_pipeline.run(reason=args.reason, model_types=models, explain=not args.no_explain)
    elif args.cmd in ("agents", "hourly"):
        if args.cmd == "hourly":
            from agentweather.pipelines import feature_pipeline
            try:
                feature_pipeline.run()
            except Exception as exc:  # agents still forecast from the latest stored features
                print(f"Feature pipeline failed: {exc}", file=sys.stderr)
        from agentweather.agents.graph import run_graph
        result = run_graph(mode=args.mode, force_report=getattr(args, "force_report", False))
    elif args.cmd == "eda":
        from agentweather.eda import run as run_eda
        result = run_eda()
    elif args.cmd == "evaluate-agents":
        from agentweather.agent_evaluation import run as run_eval
        result = run_eval(drift_trials=args.drift_trials)
    else:  # pragma: no cover
        parser.error("unknown command")
        return 2
    get_store().flush()
    print(json.dumps(result, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
