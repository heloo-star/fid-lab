"""SQLite-backed history of FID runs. Per image set: Inception features (float16) and CLIP embeddings (float32) as .npy."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DB = DATA / "history.db"
FEATS = DATA / "features"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    created   TEXT NOT NULL,
    name      TEXT,
    backbone  TEXT,
    resize    INTEGER,
    limit_n   INTEGER
);
CREATE TABLE IF NOT EXISTS sets (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,          -- 'real' or 'fake'
    path       TEXT NOT NULL,
    label      TEXT NOT NULL,
    n          INTEGER NOT NULL,
    fid        REAL,
    kid_mean   REAL,
    kid_std    REAL,
    cmmd       REAL,
    files_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bench_scores (
    set_id     INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
    bench      TEXT NOT NULL,          -- 'ffhq' / 'celebahq'
    fid        REAL,
    kid_mean   REAL,
    kid_std    REAL,
    cmmd       REAL,
    PRIMARY KEY (set_id, bench)
);
"""
MIGRATIONS = [("sets", "cmmd", "REAL"), ("bench_scores", "cmmd", "REAL")]


def _to_db(p) -> str:
    """Paths inside the project are stored relative to it, so the folder can move (e.g. to an external drive)."""
    p = Path(p)
    try:
        return str((p if p.is_absolute() else ROOT / p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _from_db(p: str) -> str:
    return p if Path(p).is_absolute() else str(ROOT / p)


def _connect():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init():
    FEATS.mkdir(parents=True, exist_ok=True)
    with closing(_connect()) as con, con:
        con.executescript(SCHEMA)
        for table, col, typ in MIGRATIONS:  # databases created before CMMD existed
            if col not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        for r in con.execute("SELECT id, path, files_json FROM sets").fetchall():  # absolute paths from older versions
            path, files = _to_db(r["path"]), json.dumps([_to_db(f) for f in json.loads(r["files_json"])])
            if (path, files) != (r["path"], r["files_json"]):
                con.execute("UPDATE sets SET path = ?, files_json = ? WHERE id = ?", (path, files, r["id"]))


def save_run(name, backbone, resize, limit, sets) -> int:
    """sets: list of dicts with role, path, feats, files, optional clip and (for fakes) fid / kid_mean / kid_std / cmmd."""
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as con, con:
        run_id = con.execute(
            "INSERT INTO runs(created, name, backbone, resize, limit_n) VALUES (?,?,?,?,?)",
            (created, name, backbone, resize, limit)).lastrowid
        for s in sets:
            set_id = con.execute(
                "INSERT INTO sets(run_id, role, path, label, n, fid, kid_mean, kid_std, cmmd, files_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, s["role"], _to_db(s["path"]), Path(s["path"]).name, len(s["feats"]), s.get("fid"),
                 s.get("kid_mean"), s.get("kid_std"), s.get("cmmd"), json.dumps([_to_db(f) for f in s["files"]]))).lastrowid
            np.save(FEATS / f"set_{set_id}.npy", np.asarray(s["feats"], dtype=np.float16))
            if s.get("clip") is not None:
                save_clip(set_id, s["clip"])
    return run_id


def _set_row(r) -> dict:
    row = {k: r[k] for k in ("id", "run_id", "role", "path", "label", "n", "fid", "kid_mean", "kid_std", "cmmd")}
    row["path"] = _from_db(row["path"])
    return row


def _attach_bench(con, sets: list[dict]):
    """Adds set['bench'] = {bench: {fid, kid_mean, kid_std, cmmd, mean_ratio}} from benchmark scoring."""
    by_id = {s["id"]: s for s in sets}
    for s in sets:
        s["bench"] = {}
    for r in con.execute("SELECT * FROM bench_scores"):
        if r["set_id"] in by_id:
            by_id[r["set_id"]]["bench"][r["bench"]] = {"fid": r["fid"], "kid_mean": r["kid_mean"],
                                                       "kid_std": r["kid_std"], "cmmd": r["cmmd"]}
    for s in sets:
        scores = load_image_scores(s["id"])
        for b, v in s["bench"].items():
            if f"{b}_ratio" in scores:
                v["mean_ratio"] = float(np.mean(scores[f"{b}_ratio"]))


def save_bench_score(set_id: int, bench: str, fid=None, kid_mean=None, kid_std=None, cmmd=None):
    with closing(_connect()) as con, con:
        con.execute("INSERT OR REPLACE INTO bench_scores(set_id, bench, fid, kid_mean, kid_std, cmmd) VALUES (?,?,?,?,?,?)",
                    (set_id, bench, fid, kid_mean, kid_std, cmmd))


def save_set_cmmd(set_id: int, value: float):
    with closing(_connect()) as con, con:
        con.execute("UPDATE sets SET cmmd = ? WHERE id = ?", (value, set_id))


def save_image_scores(set_id: int, arrays: dict):
    np.savez(FEATS / f"set_{set_id}_bench.npz", **arrays)


def load_image_scores(set_id: int) -> dict:
    p = FEATS / f"set_{set_id}_bench.npz"
    if not p.is_file():
        return {}
    with np.load(p) as d:
        return {k: d[k] for k in d.files}


def list_runs() -> list[dict]:
    with closing(_connect()) as con:
        runs = [dict(r) for r in con.execute("SELECT * FROM runs ORDER BY created, id")]
        all_sets = [_set_row(s) for s in con.execute("SELECT * FROM sets ORDER BY id")]
        _attach_bench(con, all_sets)
    by_run = {r["id"]: r for r in runs}
    for r in runs:
        r["sets"] = []
    for s in all_sets:
        by_run[s["run_id"]]["sets"].append(s)
    return runs


def get_run(run_id: int) -> dict | None:
    with closing(_connect()) as con:
        r = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if r is None:
            return None
        run = dict(r)
        run["sets"] = [_set_row(s) for s in con.execute("SELECT * FROM sets WHERE run_id = ? ORDER BY id", (run_id,))]
        _attach_bench(con, run["sets"])
    return run


def get_set_files(set_id: int) -> list[str] | None:
    with closing(_connect()) as con:
        r = con.execute("SELECT files_json FROM sets WHERE id = ?", (set_id,)).fetchone()
    return [_from_db(f) for f in json.loads(r["files_json"])] if r else None


def load_feats(set_id: int) -> np.ndarray:
    return np.load(FEATS / f"set_{set_id}.npy").astype(np.float32)


def save_clip(set_id: int, emb):
    np.save(FEATS / f"set_{set_id}_clip.npy", np.asarray(emb, dtype=np.float32))


def load_clip(set_id: int) -> np.ndarray | None:
    p = FEATS / f"set_{set_id}_clip.npy"
    return np.load(p).astype(np.float32) if p.is_file() else None


def delete_run(run_id: int) -> bool:
    with closing(_connect()) as con, con:
        ids = [r["id"] for r in con.execute("SELECT id FROM sets WHERE run_id = ?", (run_id,))]
        deleted = con.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount
    for i in ids:
        (FEATS / f"set_{i}.npy").unlink(missing_ok=True)
        (FEATS / f"set_{i}_bench.npz").unlink(missing_ok=True)
        (FEATS / f"set_{i}_clip.npy").unlink(missing_ok=True)
    return bool(deleted)
