import io
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pandas as pd
import requests

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
    
try:
    import camelot  # optional
except Exception:
    camelot = None


@dataclass
class IngestResult:
    players: pd.DataFrame
    goalies: pd.DataFrame
    games: pd.DataFrame
    team_summary: Dict


SU_2025_PDF = "https://s3.us-east-2.amazonaws.com/sidearm.nextgen.sites/suathletics.com/stats/wlacrosse/2025/pdf/cume.pdf"
STATS_PAGE_2025 = "https://cuse.com/sports/womens-lacrosse/stats/2025/"


def _get_bytes(path_or_url: str) -> bytes:
    if re.match(r"^https?://", path_or_url, flags=re.I):
        r = requests.get(path_or_url, timeout=30)
        r.raise_for_status()
        return r.content
    else:
        with open(path_or_url, "rb") as f:
            return f.read()


def _parse_pdf_with_pdfplumber(pdf_bytes: bytes) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    if pdfplumber is None:
        raise RuntimeError("pdfplumber is not installed; install it or use --auto-online.")
    players_rows = []
    goalie_rows = []
    team = {}

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[0]
        text = page.extract_text(x_tolerance=1.5, y_tolerance=1.5) or ""

    # --- Team block ---
    def _extract_val(pattern: str):
        m = re.search(pattern, text, flags=re.I)
        return m.group(1).strip() if m else None

    gs = _extract_val(r"Goals-Shot Att\.\s+(\d+\s*-\s*\d+)")
    if gs:
        g, s = re.split(r"\s*-\s*", gs)
        team["goals"] = int(g); team["shots"] = int(s)

    v = _extract_val(r"Goals Per Game\s+([0-9.]+)")
    if v: team["goals_per_game"] = float(v)

    v = _extract_val(r"Shot Pct\.\s+([.0-9]+)")
    if v: team["shot_pct"] = float(v)

    v = _extract_val(r"Shots on Goal-Att\.\s+(\d+\s*-\s*\d+)")
    if v:
        sog, _att = re.split(r"\s*-\s*", v); team["sog"] = int(sog)

    v = _extract_val(r"SOG Pct\.\s+([.0-9]+)")
    if v: team["sog_pct"] = float(v)

    v = _extract_val(r"Shots/Game\s+([0-9.]+)")
    if v: team["shots_per_game"] = float(v)

    v = _extract_val(r"Assists\s+(\d+)")
    if v: team["assists"] = int(v)

    v = _extract_val(r"Free Position Made-Att\.\s+(\d+)\s*-\s*(\d+)")
    if v:
        m = re.search(r"Free Position Made-Att\.\s+(\d+)\s*-\s*(\d+)", text)
        team["free_pos_made"] = int(m.group(1)); team["free_pos_att"] = int(m.group(2))

    v = _extract_val(r"Free Position pct\.\s+([.0-9]+)")
    if v: team["free_pos_pct"] = float(v)

    v = _extract_val(r"GROUND BALLS\s+(\d+)")
    if v: team["ground_balls"] = int(v)

    v = _extract_val(r"DRAW CONTROLS\s+(\d+)")
    if v: team["draw_controls"] = int(v)

    v = _extract_val(r"TURNOVERS\s+(\d+)")
    if v: team["turnovers"] = int(v)

    v = _extract_val(r"CAUSED TURNOVERS\s+(\d+)")
    if v: team["caused_turnovers"] = int(v)

    v = _extract_val(r"CLEARS\s+(\d+)\s*-\s*(\d+)")
    if v:
        m = re.search(r"CLEARS\s+(\d+)\s*-\s*(\d+)", text)
        team["clears_made"] = int(m.group(1)); team["clears_att"] = int(m.group(2))

    v = _extract_val(r"Clear Pct\.\s+([.0-9]+)")
    if v: team["clear_pct"] = float(v)

    # --- Players table ---
    players_block = re.split(r"#\s*Player\s*GP", text)[-1]
    players_block = re.split(r"#\s*Goalie\s*GP", players_block)[0]
    player_lines = [ln.strip() for ln in players_block.splitlines() if ln.strip()]
    row_pat = re.compile(
        r"^(?P<jersey>\d+)?\s*(?P<name>[A-Za-z\'\-\.\s,]+?)\s+"
        r"(?P<gp>\d+)\s+(?P<g>\d+)\s+(?P<a>\d+)\s+(?P<pts>\d+)\s+"
        r"(?P<sh>\d+)\s+(?P<gw>\d+)\s+(?P<gb>\d+)\s+(?P<dc>\d+)\s+(?P<to>\d+)\s+(?P<ct>\d+)\s+(?P<fouls>\d+)"
    )
    for ln in player_lines:
        m = row_pat.match(ln)
        if m:
            d = m.groupdict()
            d["name"] = d["name"].replace("  ", " ").strip().rstrip(",")
            players_rows.append(d)

    players = pd.DataFrame(players_rows)
    for col in ["gp","g","a","pts","sh","gw","gb","dc","to","ct","fouls"]:
        if col in players: players[col] = pd.to_numeric(players[col], errors="coerce").fillna(0).astype(int)

    # --- Goalies table ---
    goalies_block = re.split(r"#\s*Goalie\s*GP", text)[-1]
    goalies_block = re.split(r"Goals by Period", goalies_block)[0]
    goalie_lines = [ln.strip() for ln in goalies_block.splitlines() if ln.strip()]
    gpat = re.compile(
        r"^(?P<jersey>\d+)?\s*(?P<name>[A-Za-z\'\-\.\s,]+?)\s+(?P<gp>\d+)\s+(?P<min>\d+:\d+)\s+"
        r"(?P<ga>\d+)\s+(?P<gaa>[0-9.]+)\s+(?P<sv>\d+)\s+(?P<pct>[0-9.]+)\s+(?P<wlt>\d+-\d+-\d+)"
    )
    for ln in goalie_lines:
        m = gpat.match(ln)
        if m:
            d = m.groupdict()
            d["name"] = d["name"].replace("  ", " ").strip().rstrip(",")
            goalie_rows.append(d)

    goalies = pd.DataFrame(goalie_rows)
    if not goalies.empty:
        for col in ["gp","ga","sv"]:
            goalies[col] = pd.to_numeric(goalies[col], errors="coerce")
        for col in ["gaa","pct"]:
            goalies[col] = pd.to_numeric(goalies[col], errors="coerce")

    # --- Games (schedule) ---
    game_rows = []
    for ln in text.splitlines():
        m = re.search(r"(\d{1,2}/\d{2}/\d{2})\s+(.+?)\s+([WL])\s+(\d+)-(\d+)", ln)
        if m:
            date, opponent, wl, gf, ga = m.groups()
            game_rows.append({"date": date, "opponent": opponent.strip(), "result": wl, "goals_for": int(gf), "goals_against": int(ga)})
    games = pd.DataFrame(game_rows)

    return players, goalies, games, team


def _parse_html_tables(url: str):
    dfs = pd.read_html(url)
    players = pd.DataFrame()
    goalies = pd.DataFrame()
    for df in dfs:
        cols = [str(c).lower() for c in df.columns.astype(str)]
        if len(cols) and "player" in cols[0] and any("gp" in c for c in cols):
            players = df
        if "goalie" in cols[0] or ("min" in cols and "gaa" in cols):
            goalies = df
    games = pd.DataFrame()
    team = {}
    return players, goalies, games, team


def ingest(source_pdf: Optional[str] = None,
           source_url: Optional[str] = None,
           auto_online: bool = True) -> IngestResult:
    """
    Ingest from a local PDF path or a URL.
    If neither is given (or PDF parsing fails) and auto_online=True, tries official 2025 URLs.
    """
    last_err = None

    if source_pdf:
        try:
            pdf_bytes = _get_bytes(source_pdf)
            players, goalies, games, team = _parse_pdf_with_pdfplumber(pdf_bytes)
            return IngestResult(players, goalies, games, team)
        except Exception as e:
            last_err = e  # keep trying

    if source_url:
        try:
            if source_url.lower().endswith(".pdf"):
                pdf_bytes = _get_bytes(source_url)
                players, goalies, games, team = _parse_pdf_with_pdfplumber(pdf_bytes)
                return IngestResult(players, goalies, games, team)
            else:
                players, goalies, games, team = _parse_html_tables(source_url)
                return IngestResult(players, goalies, games, team)
        except Exception as e:
            last_err = e

    if auto_online:
        try:
            pdf_bytes = _get_bytes(SU_2025_PDF)
            players, goalies, games, team = _parse_pdf_with_pdfplumber(pdf_bytes)
            return IngestResult(players, goalies, games, team)
        except Exception as e:
            last_err = e
        try:
            players, goalies, games, team = _parse_html_tables(STATS_PAGE_2025)
            return IngestResult(players, goalies, games, team)
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Ingestion failed. Last error: {last_err}")
