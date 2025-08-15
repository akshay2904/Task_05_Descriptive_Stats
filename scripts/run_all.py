import argparse, json, os
from pathlib import Path
import pandas as pd

from src.ingest import ingest
from src.compute_stats import compute_team_metrics, compute_player_metrics
from src.coach import coach_recommendation
from src.visualize import bar_goals, bar_draw_controls, line_goals_by_game
from src.ask_llm import build_context, ask_gemini
from src.qa_suite import DEFAULT_QUESTIONS, ground_truth_answers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=str, default=None, help="Local PDF path")
    ap.add_argument("--source-url", type=str, default=None, help="Remote PDF/HTML URL")
    ap.add_argument("--auto-online", type=int, default=1, help="Fallback to official online sources if parse fails (1/0)")
    ap.add_argument("--ask-llm", action="store_true", help="If set, query Gemini for DEFAULT_QUESTIONS and write answers")
    ap.add_argument("--model", type=str, default="gemini-2.5-flash")
    ap.add_argument("--thinking-budget", type=int, default=0)
    args = ap.parse_args()

    outputs = Path("outputs"); outputs.mkdir(exist_ok=True, parents=True)

    data = ingest(source_pdf=args.pdf, source_url=args.source_url, auto_online=bool(args.auto_online))
    data.players.to_csv(outputs / "players.csv", index=False)
    data.goalies.to_csv(outputs / "goalies.csv", index=False)
    data.games.to_csv(outputs / "games.csv", index=False)

    team_metrics = compute_team_metrics(data.players, data.goalies, data.games, data.team_summary)
    with open(outputs / "team_summary.json", "w", encoding="utf-8") as f:
        json.dump(team_metrics, f, indent=2)

    players_ex = compute_player_metrics(data.players, team_metrics)
    players_ex.to_csv(outputs / "players_enhanced.csv", index=False)

    # Visuals
    bar_goals(players_ex, outputs)
    bar_draw_controls(players_ex, outputs)
    line_goals_by_game(data.games, outputs)

    # Coach recommendation
    rec, details = coach_recommendation(data.players, data.goalies, data.games, team_metrics, target_extra_wins=2.0)
    with open(outputs / "coach_report.md", "w", encoding="utf-8") as f:
        f.write(f"# Coach Recommendation\n\n{rec}\n\n")
        f.write("## Details\n\n")
        for k,v in details.items():
            f.write(f"- **{k}**: {v}\n")

    # LLM Q&A (optional)
    if args.ask_llm:
        if not os.getenv("GEMINI_API_KEY"):
            print("WARNING: GEMINI_API_KEY not set; skipping LLM calls.")
        else:
            ctx = build_context(players_ex, data.goalies, team_metrics, data.games)
            gt = ground_truth_answers(data.players, data.goalies, data.games, team_metrics)
            llm_answers = {}
            for q in DEFAULT_QUESTIONS:
                try:
                    llm_answers[q] = ask_gemini(q, ctx, model=args.model, thinking_budget=args.thinking_budget)
                except Exception as e:
                    llm_answers[q] = {"answer": f"ERROR: {e}", "supporting_stats": {}, "assumptions_or_limits": "exception", "confidence": "low"}
            with open(outputs / "llm_answers.json", "w", encoding="utf-8") as f:
                json.dump(llm_answers, f, indent=2)

            # Simple validation log
            validation_rows = []
            for q, truth in gt.items():
                got = llm_answers.get(q, {}).get("answer")
                validation_rows.append({"question": q, "ground_truth": truth, "llm_answer": got})
            pd.DataFrame(validation_rows).to_csv(outputs / "validation.csv", index=False)

    print("Done. See outputs/ for artifacts.")


if __name__ == "__main__":
    main()
