from pathlib import Path
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import alphacube

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AlphaCube 3D AI Solver")

MODEL_LOADED = False
MODEL_NAME = "large"


def ensure_model():
    global MODEL_LOADED
    if not MODEL_LOADED:
        alphacube.load()
        MODEL_LOADED = True


FACES = ["U", "D", "L", "R", "F", "B"]
AXIS = {"U": 0, "D": 0, "L": 1, "R": 1, "F": 2, "B": 2}
MODS = ["", "'", "2"]


def generate_scramble(length: int = 20) -> str:
    moves = []
    prev_face = None
    prev_axis = None
    for _ in range(length):
        candidates = [
            f for f in FACES
            if f != prev_face and not (prev_axis is not None and AXIS[f] == prev_axis and len(moves) >= 2 and AXIS[moves[-2][0]] == prev_axis)
        ]
        face = random.choice(candidates)
        moves.append(face + random.choice(MODS))
        prev_face = face
        prev_axis = AXIS[face]
    return " ".join(moves)


class SolveRequest(BaseModel):
    scramble: str = Field(..., min_length=1)
    beam_width: int = Field(256, ge=16, le=4096)


@app.on_event("startup")
def on_startup():
    ensure_model()


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/scramble")
def api_scramble(length: int = 20):
    length = max(4, min(30, length))
    return {"scramble": generate_scramble(length), "length": length}


@app.post("/api/solve")
def api_solve(req: SolveRequest):
    ensure_model()
    scramble = " ".join(req.scramble.strip().split())
    t0 = time.perf_counter()
    try:
        raw = alphacube.solve(scramble=scramble, beam_width=req.beam_width)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"求解失敗：{e}")
    elapsed = time.perf_counter() - t0

    solutions = raw.get("solutions", []) if isinstance(raw, dict) else []
    best = solutions[0] if solutions else ""
    moves = best.split() if best else []

    return {
        "scramble": scramble,
        "solution": best,
        "move_count": len(moves),
        "all_solutions": solutions[:5],
        "num_nodes": raw.get("num_nodes") if isinstance(raw, dict) else None,
        "solve_time_sec": round(raw.get("time", elapsed) if isinstance(raw, dict) else elapsed, 3),
        "wall_time_sec": round(elapsed, 3),
        "beam_width": req.beam_width,
        "model": MODEL_NAME,
    }
