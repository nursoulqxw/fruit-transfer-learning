"""Prediction history: every prediction made on the website is logged in SQLite.

The photo itself is stored only if the user ticks "save my photo" (consent). Saved photos are re-encoded
as JPEG without EXIF metadata (no location), max 1024 px. This is the data for the model-update loop:
low-confidence photos are the ones worth labelling and adding to training.
"""
import json
import sqlite3
import time
from pathlib import Path

from PIL import Image, ImageOps


class Storage:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.photos = self.folder / "photos"
        self.photos.mkdir(parents=True, exist_ok=True)
        self.db = self.folder / "history.db"
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created REAL NOT NULL,
                filename TEXT,
                model TEXT,
                answer TEXT,
                confident INTEGER,
                threshold REAL,
                top_k TEXT,
                photo_saved INTEGER,
                source TEXT)""")

    def _connect(self):
        return sqlite3.connect(self.db)

    def add(self, filename, model, result, image=None, source="upload"):
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO predictions (created, filename, model, answer, confident, threshold, top_k, photo_saved, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), filename, model, result["answer"], int(result["confident"]), result["threshold"],
                 json.dumps(result["top_k"]), int(image is not None), source))
            pid = cur.lastrowid
        if image is not None:
            photo = ImageOps.exif_transpose(image).convert("RGB")
            photo.thumbnail((1024, 1024))
            photo.save(self.photos / f"{pid}.jpg", quality=85)  # saved without EXIF: no location data
        return pid

    def list(self, limit=200):
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "top_k": json.loads(r["top_k"])} for r in rows]

    def stats(self):
        with self._connect() as con:
            total, unsure, saved = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(confident = 0), 0), COALESCE(SUM(photo_saved), 0) FROM predictions").fetchone()
        return {"total": total, "not_sure": unsure, "photos_saved": saved}

    def photo_path(self, pid):
        return self.photos / f"{int(pid)}.jpg"

    def delete(self, pid):
        with self._connect() as con:
            deleted = con.execute("DELETE FROM predictions WHERE id = ?", (pid,)).rowcount
        self.photo_path(pid).unlink(missing_ok=True)
        return deleted > 0
