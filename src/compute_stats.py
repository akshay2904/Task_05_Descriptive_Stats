from __future__ import annotations
from typing import Dict, Tuple
import pandas as pd
import numpy as np


def compute_team_metrics(players: pd.DataFrame, goalies: pd.DataFrame, games: pd.DataFrame, team_summary: Dict) -> Dict:
    """Compute descriptive + derived team metrics."""
    out = {}

    if team_summary:
        out.update(team_summary)

    if not games.empty:
        out["games"] = len(games)
        out["wins"] = int((games["result"] == "W").sum())
        out["losses"] = int((games["result"] == "L").sum())
        out["goals_for"] = int(games["goals_for"].sum())
        out["goals_against"] = int(games["goals_against"].sum())
        out["goals_per_game"] = round(out["goals_for"] / out["games"], 3)
        out["goals_allowed_per_game"] = round(out["goals_against"] / out["games"], 3)

    if "goals" not in out and not players.empty and "g" in players.columns:
        out["goals_for"] = int(players["g"].sum())

    if "draw_controls" in out and "turnovers" in out:
        out["possession_margin"] = int(out["draw_controls"] - out.get("opponent_draw_controls", 0))

    if "shot_pct" not in out and {"g","sh"}.issubset(players.columns):
        shots = players["sh"].sum()
        goals = players["g"].sum()
        out["shot_pct"] = round(goals / shots, 3) if shots else None

    if not goalies.empty and "pct" in goalies.columns:
        goalies["pct_num"] = pd.to_numeric(goalies["pct"], errors="coerce")
        best_g = goalies.sort_values(["pct_num"], ascending=False).head(1)
        if not best_g.empty:
            out["best_goalie"] = best_g.iloc[0]["name"]
            out["best_goalie_save_pct"] = float(best_g.iloc[0]["pct_num"])

    return out


def compute_player_metrics(players: pd.DataFrame, team_metrics: Dict) -> pd.DataFrame:
    """Per-player derived features."""
    df = players.copy()
    if df.empty:
        return df
    for c in ["g","a","pts","sh","gp","gb","dc","to","ct"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df["shots_per_game"] = df["sh"] / df["gp"]
    df["goals_per_game"] = df["g"] / df["gp"]
    df["assists_per_game"] = df["a"] / df["gp"]
    df["shooting_pct"] = (df["g"] / df["sh"]).replace([np.inf, -np.inf], np.nan)
    df["usage_share"] = df["sh"] / df["sh"].sum()

    team_sh_pct = team_metrics.get("shot_pct", None)
    if team_sh_pct:
        df["improvement_gap_goals"] = (team_sh_pct - df["shooting_pct"]) * df["sh"]
        df["improvement_gap_goals"] = df["improvement_gap_goals"].fillna(0)

    df["turnovers_per_game"] = df["to"] / df["gp"]
    df["ct_per_game"] = df["ct"] / df["gp"]

    if "improvement_gap_goals" in df.columns:
        df["offense_leverage"] = (df["usage_share"].rank(pct=True) * 0.6 +
                                  df["improvement_gap_goals"].rank(pct=True) * 0.4)

    if "dc" in df.columns:
        df["draws_per_game"] = df["dc"] / df["gp"]
        df["possession_leverage"] = df["draws_per_game"].rank(pct=True)

    if "ct" in df.columns:
        df["defense_playmaking"] = df["ct_per_game"].rank(pct=True)

    df["game_changer_index"] = (
        df.get("offense_leverage", 0).fillna(0) * 0.5 +
        df.get("possession_leverage", 0).fillna(0) * 0.3 +
        df.get("defense_playmaking", 0).fillna(0) * 0.2
    )

    return df


def pythagorean_expected_wins(gf: float, ga: float, games: int, exponent: float = 2.2) -> float:
    if gf <= 0 and ga <= 0:
        return 0.0
    denom = (gf**exponent + ga**exponent)
    if denom == 0:
        return 0.0
    win_pct = (gf**exponent) / denom
    return games * win_pct


def offense_vs_defense_to_gain_wins(current_gf_pg: float, current_ga_pg: float, games: int, target_extra_wins: float = 2.0) -> Tuple[str, Dict]:
    base_wins = pythagorean_expected_wins(current_gf_pg, current_ga_pg, games)

    test_grid = np.arange(0.0, 3.01, 0.01)

    # Increase offense
    best_off = None
    for d in test_grid:
        wins = pythagorean_expected_wins(current_gf_pg + d, current_ga_pg, games)
        if wins - base_wins >= target_extra_wins:
            best_off = d; break

    # Decrease defense (lower GA)
    best_def = None
    for d in test_grid:
        wins = pythagorean_expected_wins(current_gf_pg, max(0.01, current_ga_pg - d), games)
        if wins - base_wins >= target_extra_wins:
            best_def = d; break

    if best_off is None and best_def is None:
        choice = "neither (impractical without very large changes)"
        details = {"base_expected_wins": base_wins, "note": "Could not reach +2 wins with +/-3.0 G/GM grid."}
    else:
        if best_def is None or (best_off is not None and best_off < best_def):
            choice = "offense"
            delta = round(best_off, 2)
            new_wins = pythagorean_expected_wins(current_gf_pg + best_off, current_ga_pg, games)
            details = {"base_expected_wins": round(base_wins, 2), "delta_goals_for_per_game": delta, "new_expected_wins": round(new_wins, 2)}
        else:
            choice = "defense"
            delta = round(best_def, 2)
            new_wins = pythagorean_expected_wins(current_gf_pg, max(0.01, current_ga_pg - best_def), games)
            details = {"base_expected_wins": round(base_wins, 2), "delta_goals_allowed_per_game": -delta, "new_expected_wins": round(new_wins, 2)}

    return choice, details
