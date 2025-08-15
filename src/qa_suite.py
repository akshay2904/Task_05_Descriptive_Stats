from typing import Dict, Any
import pandas as pd
from .compute_stats import compute_team_metrics


def ground_truth_answers(players: pd.DataFrame, goalies: pd.DataFrame, games: pd.DataFrame, team_metrics: Dict) -> Dict[str, Any]:
    tm = compute_team_metrics(players, goalies, games, team_metrics)

    def leader(col):
        s = players[["name", col]].copy()
        s[col] = pd.to_numeric(s[col], errors="coerce").fillna(0)
        row = s.sort_values(col, ascending=False).head(1)
        return row.iloc[0]["name"], float(row.iloc[0][col])

    gt = {}
    gt["How many games did this team play?"] = len(games)
    gt["What was the team’s overall record?"] = f"{(games['result']=='W').sum()}-{(games['result']=='L').sum()}"
    g_name, g_val = leader("g")
    gt["Who led the team in goals?"] = {"name": g_name, "goals": int(g_val)}
    p_name, p_val = leader("pts")
    gt["Who led the team in points?"] = {"name": p_name, "points": int(p_val)}
    gt["What was the team’s shooting percentage?"] = round(players["g"].sum() / players["sh"].sum(), 3) if players["sh"].sum() else 0.0
    dc_name, dc_val = leader("dc")
    gt["Who recorded the most draw controls?"] = {"name": dc_name, "draw_controls": int(dc_val)}
    if "pct" in goalies.columns and not goalies.empty:
        gk = goalies.copy()
        gk["pct"] = pd.to_numeric(gk["pct"], errors="coerce")
        row = gk.sort_values("pct", ascending=False).head(1)
        if not row.empty:
            gt["Which goalie had the higher save percentage?"] = {"name": row.iloc[0]["name"], "save_pct": float(row.iloc[0]["pct"])}
    return gt


DEFAULT_QUESTIONS = [
    "How many games did this team play?",
    "What was the team’s overall record?",
    "Who led the team in goals?",
    "Who led the team in points?",
    "What was the team’s shooting percentage?",
    "Who recorded the most draw controls?",
    "Which goalie had the higher save percentage?",
]
