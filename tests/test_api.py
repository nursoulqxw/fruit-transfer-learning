"""API tests. Need checkpoints/conf_sgd_strong_seed2.pt (see README, Weights). Run: pytest -q"""
import csv
import io
import os
import tempfile

os.environ["STORAGE_DIR"] = tempfile.mkdtemp()  # keep test predictions out of the real history

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

PHOTO = "data/test/apple/IMG_6429.jpg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def saved_prediction(path):
    with open("results/predictions/conf_sgd_strong_seed2.csv") as f:
        return next(row for row in csv.DictReader(f) if row["path"] == path)


def post_photo(client, query):
    with open(PHOTO, "rb") as f:
        return client.post("/predict" + query, files={"file": ("a.jpg", f, "image/jpeg")})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert len(r.json()["classes"]) == 7


def test_predict_matches_saved_test_prediction(client):
    # upright=false is the exact test-set pipeline, so the API must give the numbers in the predictions CSV
    row = saved_prediction(PHOTO)
    body = post_photo(client, "?threshold=0&upright=false").json()
    assert body["top_k"][0]["label"] == row["pred"]
    assert abs(body["top_k"][0]["prob"] - float(row["confidence"])) < 1e-3


def test_threshold_gives_not_sure(client):
    assert post_photo(client, "?threshold=0.99&upright=false").json()["answer"] == "not sure"


def test_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.txt", io.BytesIO(b"hello"), "text/plain")})
    assert r.status_code == 400


def test_summary_matches_readme(client):
    groups = {g["group"]: g for g in client.get("/api/summary").json()["groups"]}
    assert round(groups["conf_sgd_strong"]["macro_f1"], 3) == 0.425
    assert round(groups["v2_small_cnn_aug1"]["macro_f1"], 3) == 0.111


def test_run_detail(client):
    d = client.get("/api/run/conf_sgd_strong_seed2").json()
    assert d["all"]["n"] == 205 and d["single"]["n"] == 117 and d["multi"]["n"] == 88
    assert round(d["all"]["macro_f1"], 3) == 0.429
    assert client.get("/api/run/nope").status_code == 404


def test_photo_paths_are_checked(client):
    assert client.get("/img/test/apple/IMG_6429.jpg?size=64").status_code == 200
    assert client.get("/img/test/apple/..%2F..%2FREADME.md").status_code == 404
    assert client.get("/img/train/apple/IMG_6429.jpg").status_code == 404


def test_history_saves_and_deletes(client):
    pid = post_photo(client, "?save=true").json()["id"]
    items = client.get("/api/history").json()["items"]
    assert items[0]["id"] == pid and items[0]["photo_saved"] == 1
    assert client.get(f"/history/{pid}.jpg").status_code == 200
    assert client.delete(f"/api/history/{pid}").status_code == 200
    assert client.get(f"/history/{pid}.jpg").status_code == 404


def test_gate_rejects_a_screenshot(client):
    # a screenshot of this website is not a fruit: the gate answers "not a fruit", top_k is still returned
    with open("docs/site_results.png", "rb") as f:
        body = client.post("/predict", files={"file": ("s.png", f, "image/png")}).json()
    assert body["status"] == "not_a_fruit" and body["answer"] == "not a fruit"
    assert len(body["top_k"]) == 3


def test_gate_lets_a_fruit_through(client):
    with open("data/test/banana/IMG_6310.jpg", "rb") as f:
        body = client.post("/predict", files={"file": ("b.jpg", f, "image/jpeg")}).json()
    assert body["gate"]["is_fruit"] and body["status"] == "ok" and body["answer"] == "banana"
