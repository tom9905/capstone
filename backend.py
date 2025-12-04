from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import requests
import pandas as pd
import re
from datetime import datetime
import chess

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD DATA ---
try:
    model = joblib.load("playstyle_model.pkl")
    encoder = joblib.load("move_encoder.pkl")
    columns = joblib.load("model_columns.pkl")
    moves_cols = joblib.load("move_columns.pkl")
    print("✅ ML Models loaded.")
except Exception as e:
    print(f"❌ MODEL ERROR: {e}")

try:
    df_openings = pd.read_csv("processed_openings.csv")
    df_openings['Player Win %'] = pd.to_numeric(df_openings['Player Win %'], errors='coerce').fillna(0)
    # Ensure Colour is lowercase string
    df_openings['Colour'] = df_openings['Colour'].astype(str).str.lower()
    print(f"✅ Openings Database Loaded: {len(df_openings)} rows.")
except Exception as e:
    print(f"❌ CSV ERROR: Run fix_data.py! {e}")
    df_openings = pd.DataFrame()

headers = {"User-Agent": "Mozilla/5.0 (ChessStyleBot/1.0)"}

# --- HELPERS ---
def generate_fens_from_cols(row):
    board = chess.Board()
    fens = [board.fen()]
    move_cols = ['move1w', 'move1b', 'move2w', 'move2b', 'move3w', 'move3b', 'move4w', 'move4b']
    for col in move_cols:
        move_str = str(row.get(col, "")).strip()
        if not move_str or move_str.lower() == "nan": break
        try:
            clean_move = move_str.replace("!", "").replace("?", "").replace("#", "").replace("+", "")
            board.push_san(clean_move)
            fens.append(board.fen())
        except: break
    return fens

def extract_moves_for_model(pgn_text):
    body = "\n".join([line for line in pgn_text.split("\n") if not line.startswith("[")])
    body = re.sub(r"{.*?}", "", body)
    body = re.sub(r"\$\d+", "", body)
    body = re.sub(r"\b1-0\b|\b0-1\b|\b1/2-1/2\b", "", body)
    tokens = body.split()
    clean = []
    for t in tokens:
        if re.match(r"^\d+\.+$", t): continue
        if re.match(r"^\d+\.\.\.$", t): continue
        clean.append(t)
    return clean[:8] + [None] * (8 - len(clean))

def fetch_latest_games(username, limit=100):
    try:
        url = f"https://api.chess.com/pub/player/{username}/games/archives"
        r = requests.get(url, headers=headers)
        if r.status_code != 200: return []
        archives = r.json().get("archives", [])
        if not archives: return []
        
        all_games = []
        for archive_url in reversed(archives):
            if len(all_games) >= limit: break
            try:
                data = requests.get(archive_url, headers=headers).json()
                games = data.get("games", [])
                games.reverse()
                all_games.extend(games)
            except: continue
        return all_games[:limit]
    except: return []

def fetch_profile(username):
    try:
        r = requests.get(f"https://api.chess.com/pub/player/{username}", headers=headers)
        if r.status_code != 200: return {"username": username}
        p = r.json()
        return {
            "username": p.get("username"),
            "name": p.get("name"),
            "avatar": p.get("avatar"),
            "country": p.get("country"),
            "joined": datetime.utcfromtimestamp(p["joined"]).strftime("%Y") if "joined" in p else None,
        }
    except: return {"username": username}

def fetch_stats(username):
    try:
        r = requests.get(f"https://api.chess.com/pub/player/{username}/stats", headers=headers)
        if r.status_code != 200: return {}
        s = r.json()
        def extract(c):
            if c not in s: return None
            return {
                "rating": s[c].get("last", {}).get("rating"),
                "wins": s[c].get("record", {}).get("win", 0),
                "losses": s[c].get("record", {}).get("loss", 0),
                "draws": s[c].get("record", {}).get("draw", 0),
            }
        return {"bullet": extract("chess_bullet"), "blitz": extract("chess_blitz"), "rapid": extract("chess_rapid")}
    except: return {}

# --- MAIN ENDPOINT ---
@app.get("/analyze/{username}")
def analyze(username: str):
    profile = fetch_profile(username)
    stats = fetch_stats(username)
    games = fetch_latest_games(username)
    
    dominant_style = "Dynamic"
    style_counts = {}

    if games:
        rows = []
        user_lower = username.lower()
        for g in games:
            pgn = g.get("pgn", "")
            if not pgn: continue
            white = g["white"]["username"].lower()
            colour = 0 if user_lower == white else 1
            raw_moves = extract_moves_for_model(pgn)
            rows.append({
                "Colour": colour,
                "Perf Rating": g["white"]["rating"] if colour == 0 else g["black"]["rating"],
                "move1w": raw_moves[0], "move1b": raw_moves[1],
                "move2w": raw_moves[2], "move2b": raw_moves[3],
                "move3w": raw_moves[4], "move3b": raw_moves[5],
                "move4w": raw_moves[6], "move4b": raw_moves[7],
            })
        
        if rows:
            df_user = pd.DataFrame(rows)
            try:
                df_user[moves_cols] = encoder.transform(df_user[moves_cols])
                df_user = df_user.fillna(0)
                predictions = model.predict(df_user[columns + moves_cols])
                style_counts = pd.Series(predictions).value_counts().to_dict()
                dominant_style = max(style_counts, key=style_counts.get)
            except Exception as e: print(f"Prediction Error: {e}")

    # --- SEPARATE RECOMMENDATIONS ---
    top_white = []
    top_black = []
    
    if not df_openings.empty:
        matching_df = df_openings[df_openings['play_style'] == dominant_style]
        if matching_df.empty: matching_df = df_openings
        
        # 1. White Recommendations
        white_df = matching_df[matching_df['Colour'] == 'white'].sort_values('Player Win %', ascending=False).head(3)
        for _, row in white_df.iterrows():
            top_white.append({
                "name": row['Opening'],
                "win_rate": row['Player Win %'],
                "total": row['Num Games'],
                "fens": generate_fens_from_cols(row)
            })

        # 2. Black Recommendations
        black_df = matching_df[matching_df['Colour'] == 'black'].sort_values('Player Win %', ascending=False).head(3)
        for _, row in black_df.iterrows():
            top_black.append({
                "name": row['Opening'],
                "win_rate": row['Player Win %'],
                "total": row['Num Games'],
                "fens": generate_fens_from_cols(row)
            })

    return {
        "profile": profile,
        "stats": stats,
        "style_counts": style_counts,
        "dominant_style": dominant_style,
        "top_white_openings": top_white,
        "top_black_openings": top_black
    }