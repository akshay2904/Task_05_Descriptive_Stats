import os, json
from typing import Dict, Any

# Official SDK (Aug 2025)
from google import genai
from google.genai import types


def build_context(players_df, goalies_df, team_metrics: Dict, games_df) -> Dict[str, Any]:
    ctx = {
        "team": team_metrics,
        "players": players_df[["name","gp","g","a","pts","sh","gb","dc","to","ct"]].to_dict(orient="records") if not players_df.empty else [],
        "goalies": goalies_df[["name","gp","ga","gaa","sv","pct"]].to_dict(orient="records") if not goalies_df.empty else [],
        "games": games_df[["date","opponent","result","goals_for","goals_against"]].to_dict(orient="records") if not games_df.empty else [],
    }
    return ctx


def ask_gemini(question: str, context: Dict[str, Any], system_prompt_path: str = "prompts/baseline_system_prompt.txt",
               model: str = "gemini-2.5-flash", thinking_budget: int = 0) -> Dict[str, Any]:
    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    client = genai.Client()  # uses GEMINI_API_KEY from env
    contents = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "user", "parts": [{"text": "Here is the structured data:\n" + json.dumps(context, ensure_ascii=False)}]},
        {"role": "user", "parts": [{"text": f"Question: {question}\nReturn ONLY the JSON object as described in the system prompt."}]},
    ]

    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
            response_mime_type="application/json",
        ),
    )
    try:
        return json.loads(resp.text)
    except Exception:
        return {"answer": resp.text, "supporting_stats": {}, "assumptions_or_limits": "Could not parse strict JSON", "confidence": "low"}
