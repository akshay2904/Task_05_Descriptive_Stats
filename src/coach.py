from typing import Dict, Tuple
import pandas as pd
from .compute_stats import compute_team_metrics, compute_player_metrics, offense_vs_defense_to_gain_wins


def coach_recommendation(players: pd.DataFrame, goalies: pd.DataFrame, games: pd.DataFrame, team_metrics: Dict, target_extra_wins: float = 2.0) -> Tuple[str, Dict]:
    tm = compute_team_metrics(players, goalies, games, team_metrics)

    games_n = len(games) if not games.empty else tm.get("games", 0) or 0
    gf_pg = tm.get("goals_per_game") or (tm.get("goals") / games_n if games_n else 0)
    ga_pg = tm.get("goals_allowed_per_game") or (sum(games["goals_against"]) / games_n if games_n else 0)

    focus, details = offense_vs_defense_to_gain_wins(gf_pg, ga_pg, games_n, target_extra_wins)

    players_ex = compute_player_metrics(players, tm).copy()
    target_player = None
    reason = ""
    if focus == "offense":
        players_ex = players_ex.sort_values(["offense_leverage","improvement_gap_goals"], ascending=[False, False])
        row = players_ex.head(1).iloc[0]
        target_player = row["name"]
        reason = f"High shot volume and room to lift shooting% to team average → ~{row.get('improvement_gap_goals',0):.1f} additional goals if corrected."
    elif focus == "defense":
        if not goalies.empty and "pct" in goalies.columns:
            gk = goalies.copy()
            gk["pct"] = pd.to_numeric(gk["pct"], errors="coerce")
            row = gk.sort_values("pct", ascending=True).head(1).iloc[0]
            target_player = row["name"]
            reason = f"Save% improvement from {row['pct']:.3f} toward conference avg could cut GA by several goals across the season."
        else:
            players_ex = players_ex.sort_values(["defense_playmaking"], ascending=False)
            row = players_ex.head(1).iloc[0]
            target_player = row["name"]
            reason = "Top defensive playmaker (caused turnovers per game)."

    rec = f"Focus on **{focus}** to gain ~{target_extra_wins} extra wins."
    details.update({"target_player": target_player, "why": reason})
    return rec, details
