import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def bar_goals(players: pd.DataFrame, outdir: Path):
    df = players.copy()
    if "g" not in df.columns: return
    df = df.sort_values("g", ascending=False).head(12)
    fig = plt.figure()
    plt.barh(df["name"], df["g"])
    plt.xlabel("Goals")
    plt.ylabel("Player")
    plt.title("Top 12 Goal Scorers")
    plt.gca().invert_yaxis()
    fig.savefig(outdir / "top_scorers.png", bbox_inches="tight")
    plt.close(fig)


def bar_draw_controls(players: pd.DataFrame, outdir: Path):
    df = players.copy()
    if "dc" not in df.columns: return
    df = df.sort_values("dc", ascending=False).head(12)
    fig = plt.figure()
    plt.barh(df["name"], df["dc"])
    plt.xlabel("Draw Controls")
    plt.ylabel("Player")
    plt.title("Top 12 Draw Controls")
    plt.gca().invert_yaxis()
    fig.savefig(outdir / "top_draw_controls.png", bbox_inches="tight")
    plt.close(fig)


def line_goals_by_game(games: pd.DataFrame, outdir: Path):
    if games.empty: return
    df = games.copy()
    fig = plt.figure()
    plt.plot(range(1, len(df)+1), df["goals_for"])
    plt.plot(range(1, len(df)+1), df["goals_against"])
    plt.xlabel("Game #")
    plt.ylabel("Goals")
    plt.title("Goals For / Against by Game")
    plt.legend(["Goals For", "Goals Against"])
    fig.savefig(outdir / "goals_by_game.png", bbox_inches="tight")
    plt.close(fig)
