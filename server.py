from collections import Counter
from pathlib import Path
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import numpy as np
import alphacube
from alphacube.env import Cube3
from alphacube.search import predict as dnn_predict

try:
    import kociemba as kociemba_lib
except ImportError:
    kociemba_lib = None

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

# Cube3 face order: 0=U, 1=D, 2=L, 3=R, 4=B, 5=F
# Kociemba expects faces in order U, R, F, D, L, B
KOCIEMBA_FACE_ORDER = [0, 3, 5, 1, 2, 4]
KOCIEMBA_STICKER_ORDER = [2, 5, 8, 1, 4, 7, 0, 3, 6]
COLOR_TO_FACE = {0: "U", 1: "D", 2: "L", 3: "R", 4: "B", 5: "F"}


def generate_scramble(length: int = 20) -> str:
    moves = []
    prev_face = None
    prev_axis = None
    for _ in range(length):
        candidates = [
            f for f in FACES
            if f != prev_face and not (
                prev_axis is not None
                and AXIS[f] == prev_axis
                and len(moves) >= 2
                and AXIS[moves[-2][0]] == prev_axis
            )
        ]
        face = random.choice(candidates)
        moves.append(face + random.choice(MODS))
        prev_face = face
        prev_axis = AXIS[face]
    return " ".join(moves)


def state_to_kociemba_str(state: np.ndarray) -> str:
    by_face = state.reshape(6, 9)
    chars = []
    for f_idx in KOCIEMBA_FACE_ORDER:
        face = by_face[f_idx]
        for s_idx in KOCIEMBA_STICKER_ORDER:
            chars.append(COLOR_TO_FACE[int(face[s_idx])])
    return "".join(chars)


def solve_with_kociemba(scramble: str):
    if kociemba_lib is None:
        return None
    env = Cube3(allow_wide=False)
    env.apply_scramble(scramble)
    facelets = state_to_kociemba_str(env.state)
    t0 = time.perf_counter()
    try:
        sol = kociemba_lib.solve(facelets)
    except Exception:
        return None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    moves = sol.split() if sol else []
    return {
        "solution": sol,
        "move_count": len(moves),
        "solve_time_ms": round(elapsed_ms, 2),
        "solve_time_sec": round(elapsed_ms / 1000.0, 4),
    }


def compute_step_probabilities(scramble: str, moves: list[str]):
    """Run a single batched forward pass on AlphaCube's DNN to get real Top-3 move probabilities per step."""
    if not moves:
        return []
    env = Cube3(allow_wide=False)
    env.apply_scramble(scramble)
    states = []
    for mv in moves:
        states.append(env.state.copy())
        env.finger(mv)
    batch_x = np.stack(states, axis=0)
    model = alphacube.solver.model
    model.eval()
    logprobs = dnn_predict(model, batch_x, None, env)
    probs = np.exp(logprobs)

    # Index j in model output maps to inference move env.moves[env.moves_ix_inference[j]]
    idx_to_move = [env.moves[ix] for ix in env.moves_ix_inference[:18]]
    move_to_j = {m: j for j, m in enumerate(idx_to_move)}

    results = []
    for step_idx, chosen in enumerate(moves):
        p_vec = probs[step_idx]
        top_indices = np.argsort(p_vec)[::-1][:3]
        top3 = [
            {"move": idx_to_move[int(j)], "prob": round(float(p_vec[int(j)]), 4)}
            for j in top_indices
        ]
        chosen_prob = float(p_vec[move_to_j[chosen]]) if chosen in move_to_j else 0.0
        results.append({
            "step": step_idx + 1,
            "chosen": chosen,
            "chosen_prob": round(chosen_prob, 4),
            "top3": top3,
        })
    return results


class SolveRequest(BaseModel):
    scramble: str = Field(..., min_length=1)
    beam_width: int = Field(256, ge=16, le=4096)


class BenchmarkRequest(BaseModel):
    runs: int = Field(20, ge=5, le=50)
    beam_width: int = Field(256, ge=32, le=1024)
    tps: float = Field(15.0, ge=5.0, le=25.0)
    scramble_length: int = Field(20, ge=10, le=30)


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

    step_probs = compute_step_probabilities(scramble, moves) if moves else []
    koc = solve_with_kociemba(scramble)

    return {
        "scramble": scramble,
        "solution": best,
        "moves": moves,
        "move_count": len(moves),
        "all_solutions": solutions[:5],
        "num_nodes": raw.get("num_nodes") if isinstance(raw, dict) else None,
        "solve_time_sec": round(raw.get("time", elapsed) if isinstance(raw, dict) else elapsed, 3),
        "wall_time_sec": round(elapsed, 3),
        "beam_width": req.beam_width,
        "model": MODEL_NAME,
        "step_probs": step_probs,
        "kociemba": koc,
    }


@app.post("/api/benchmark")
def api_benchmark(req: BenchmarkRequest):
    ensure_model()
    wr_sec = 2.51
    dnn_moves = []
    dnn_thinks = []
    dnn_execs = []
    koc_moves = []
    koc_ms = []
    wr_exec_wins = 0
    wr_total_wins = 0

    for _ in range(req.runs):
        scr = generate_scramble(req.scramble_length)
        t0 = time.perf_counter()
        raw = alphacube.solve(scramble=scr, beam_width=req.beam_width)
        think = raw.get("time", time.perf_counter() - t0) if isinstance(raw, dict) else (time.perf_counter() - t0)
        sols = raw.get("solutions", []) if isinstance(raw, dict) else []
        if not sols:
            continue
        mc = len(sols[0].split())
        exec_s = mc / req.tps
        dnn_moves.append(mc)
        dnn_thinks.append(think)
        dnn_execs.append(exec_s)
        if exec_s < wr_sec:
            wr_exec_wins += 1
        if (exec_s + think) < wr_sec:
            wr_total_wins += 1

        koc = solve_with_kociemba(scr)
        if koc:
            koc_moves.append(koc["move_count"])
            koc_ms.append(koc["solve_time_ms"])

    n = len(dnn_moves)
    if n == 0:
        raise HTTPException(status_code=500, detail="Benchmark 求解失敗")

    counts = Counter(dnn_moves)
    min_m, max_m = min(dnn_moves), max(dnn_moves)
    lo = min(min_m, 18)
    hi = max(max_m, 24)
    histogram = [{"moves": m, "count": counts.get(m, 0)} for m in range(lo, hi + 1)]

    return {
        "runs": n,
        "beam_width": req.beam_width,
        "tps": req.tps,
        "wr_target": wr_sec,
        "wr_exec_wins": wr_exec_wins,
        "wr_exec_win_rate": round(wr_exec_wins / n * 100.0, 1),
        "wr_total_wins": wr_total_wins,
        "wr_total_win_rate": round(wr_total_wins / n * 100.0, 1),
        "avg_moves": round(sum(dnn_moves) / n, 2),
        "min_moves": min_m,
        "max_moves": max_m,
        "within_gods_number": sum(1 for m in dnn_moves if m <= 20),
        "within_gods_rate": round(sum(1 for m in dnn_moves if m <= 20) / n * 100.0, 1),
        "avg_exec_sec": round(sum(dnn_execs) / n, 2),
        "avg_think_sec": round(sum(dnn_thinks) / n, 3),
        "kociemba_avg_moves": round(sum(koc_moves) / len(koc_moves), 2) if koc_moves else None,
        "kociemba_avg_ms": round(sum(koc_ms) / len(koc_ms), 2) if koc_ms else None,
        "histogram": histogram,
    }
