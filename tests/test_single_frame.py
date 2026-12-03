"""한 장면에서 선수 찾기와, 뒤에서 도는 전체 추적에 그 선수를 이어 붙이기."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
import pipeline

CORNERS = [[500, 800], [1400, 800], [1200, 500], [700, 500]]
BIG, SMALL = (800, 500, 1000, 900), (900, 400, 940, 500)


def tracks(rows):
    return pd.DataFrame([{"frame": f, "time": f / 30, "track_id": t, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
                         for f, t, b in rows])


def test_find_player_picks_largest_person_on_court(monkeypatch, make_video, tmp_path):
    path = pipeline.save_first_frame(make_video(), str(tmp_path / "out"))
    monkeypatch.setattr(pipeline, "_detect_people", lambda image: [SMALL, BIG])
    polygon = pipeline.court_polygon_pixels(pipeline.compute_homography(CORNERS))
    candidates, player1 = pipeline.find_player_in_frame(path, polygon)
    assert player1 == 1 and len(candidates) == 2


def test_find_player_returns_none_when_nobody_is_detected(monkeypatch, make_video, tmp_path):
    path = pipeline.save_first_frame(make_video(), str(tmp_path / "out"))
    monkeypatch.setattr(pipeline, "_detect_people", lambda image: [])
    assert pipeline.find_player_in_frame(path, CORNERS) == ([], None)


def test_match_uses_overlap_and_looks_at_nearby_frames():
    df = tracks([(60, 3, SMALL), (62, 7, (805, 505, 1005, 905))])
    assert pipeline.match_player_track(df, 30.0, BIG, 2.0) == 7


def test_match_ignores_far_frames_untracked_boxes_and_other_people():
    df = tracks([(60, -1, BIG), (60, 3, SMALL), (200, 7, BIG)])
    assert pipeline.match_player_track(df, 30.0, BIG, 2.0) is None


@pytest.fixture
def uploaded(db, make_video, tmp_path):
    main.sessions.clear()
    out = str(tmp_path / "res")
    video = make_video(frames=10)
    pipeline.save_first_frame(video, out)
    main.sessions["v"] = {"video_path": video, "output_dir": out}
    return TestClient(main.app)


def test_calibrate_without_player_is_422_and_does_not_start_tracking(uploaded, monkeypatch):
    monkeypatch.setattr(pipeline, "_detect_people", lambda image: [])
    r = uploaded.post("/api/calibrate", json={"video_id": "v", "corners": CORNERS})
    assert r.status_code == 422
    assert "tracking" not in main.sessions["v"]


def test_calibrate_answers_from_one_frame_and_analyze_uses_background_tracks(uploaded, monkeypatch):
    calls = []

    def fake_track(path):
        calls.append(path)
        return tracks([(f, 5, BIG) for f in range(10)]), 30.0

    monkeypatch.setattr(pipeline, "_detect_people", lambda image: [BIG])
    monkeypatch.setattr(pipeline, "track_full_video", fake_track)
    monkeypatch.setattr(pipeline, "run_ball_analysis", lambda v, o: None)
    for _ in range(2):                                    # 다시 보정해도 추적은 한 번만
        assert uploaded.post("/api/calibrate", json={"video_id": "v", "corners": CORNERS}).status_code == 200
    r = uploaded.post("/api/analyze", json={"video_id": "v"})
    assert r.status_code == 200 and "player1" in r.json()["stats"]
    assert len(calls) == 1


def test_save_result_stores_last_analysis_without_reanalyzing(uploaded):
    stats = {"player1": {"total_distance_m": 1.0, "avg_speed_mps": 1.0, "max_speed_mps": 1.0}}
    body = {"video_id": "v", "recorded_date": "2026-12-03", "title": "t"}
    assert uploaded.post("/api/save_result", json=body).status_code == 401      # 로그인 필요
    r = uploaded.post("/api/signup", json={"email": "s@example.com", "nickname": "닉", "password": "pw-for-test-1234"})
    assert r.status_code == 200, r.text
    assert uploaded.post("/api/save_result", json=body).status_code == 404      # 분석 결과가 아직 없음
    main.sessions["v"]["stats"] = stats
    assert uploaded.post("/api/save_result", json={**body, "recorded_date": "x"}).status_code == 400
    assert uploaded.post("/api/save_result", json=body).status_code == 200
    items = uploaded.get("/api/analyses").json()["items"]
    assert len(items) == 1 and items[0]["stats"] == stats
