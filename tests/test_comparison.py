from types import SimpleNamespace
from app.components.comparison import match, MODELS
from core.rescue.yolo_detector import verify_model_sha256
from core.resources import resource_path


def test_checkpoints_are_verified_and_distinct():
    reports = [verify_model_sha256(resource_path(f"models/{n}.pt"), resource_path(f"models/{n}.sha256")) for n in MODELS.values()]
    assert all(r.verified for r in reports)
    assert len({r.actual_digest for r in reports}) == len(MODELS)
    assert MODELS["Amir"] == "best_amir"


def test_matches_by_location_not_rank():
    a = SimpleNamespace(bbox=(10, 10, 20, 20))
    b = SimpleNamespace(bbox=(80, 80, 20, 20))
    c = SimpleNamespace(bbox=(11, 10, 20, 20))
    rows = match({"Original": [b, c], "V2": [a, b], "Cloud": [a, c], "Amir": [b]})
    assert rows[0]["Original"] is c
    assert rows[1]["Original"] is rows[1]["Amir"] is b
    assert len(rows) == 3 and "V2" not in rows[2]
    assert match({}) == []
