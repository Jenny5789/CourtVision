import asyncio
import os
import re
import time
import uuid
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import accounts
import pipeline
from crawler import run_crawl, store

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(BASE_DIR, "results"))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def _next_random_time(now):
    """매일 같은 시각이 아니라, 하루 중 무작위 시각에 수집되도록(패턴을 예측하기 어렵게)"""
    import random
    return (now + timedelta(days=1)).replace(
        hour=random.randint(0, 23), minute=random.randint(0, 59), second=0, microsecond=0
    )


def _crawler_loop():
    """하루 1번, 매번 다른 무작위 시각에 수집. 서버가 꺼져 있다가 켜졌을 때 마지막 수집이 24시간 넘었으면 바로 1번 보충"""
    try:
        run_crawl.refresh_if_stale(max_age_hours=24)
    except Exception as e:
        print(f"[crawler] 수집 실패(다음 예약 시각에 재시도): {e}")
    while True:
        now = datetime.now()
        nxt = _next_random_time(now)
        print(f"[crawler] 다음 수집 예정 시각: {nxt.isoformat(timespec='minutes')}")
        time.sleep((nxt - now).total_seconds())
        try:
            run_crawl.refresh_if_stale(max_age_hours=20)   # 서버를 방금 켜서 이미 수집했다면 건너뜀
        except Exception as e:
            print(f"[crawler] 수집 실패(다음 예약 시각에 재시도): {e}")


@asynccontextmanager
async def lifespan(app):
    accounts.init()
    threading.Thread(target=_crawler_loop, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)

sessions = {}

# 영상 전체 추적은 뒤에서 한 번에 하나씩 돌린다(추적 모델을 동시에 쓰지 않도록)
tracking_pool = ThreadPoolExecutor(max_workers=1)

COOKIE_NAME = "cv_session"
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "0") == "1"  # HTTPS로 배포할 때 1


def current_user(request: Request):
    return accounts.user_from_token(request.cookies.get(COOKIE_NAME))


def require_user(request: Request):
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="로그인이 필요해요.")
    return user


def _video_path(video_id: str) -> str:
    return os.path.join(UPLOAD_DIR, f"{video_id}.mp4")


def _with_ball_url(item: dict) -> dict:
    """공 궤적 그림이 있는 기록에만 ball_url 을 붙인다(공 추적을 끈 상태로 분석했거나 옛 기록은 None)."""
    vid = item["video_id"]
    has_ball = os.path.exists(os.path.join(RESULTS_DIR, vid, "ball_trajectory.jpg"))
    item["ball_url"] = f"/results/{vid}/ball_trajectory.jpg" if has_ball else None
    item["video_url"] = f"/uploads/{vid}.mp4" if os.path.exists(_video_path(vid)) else None
    return item


def _seconds_left(expires_at: str) -> int:
    """만료까지 남은 초 (화면이 서버와 시간대가 달라도 쓰도록 시각 대신 초를 내려준다)."""
    return max(int((datetime.fromisoformat(expires_at) - datetime.now()).total_seconds()), 0)


def _set_login_cookie(response: Response, user_id: int):
    response.set_cookie(COOKIE_NAME, accounts.create_session(user_id),
                        max_age=accounts.SESSION_DAYS * 86400,
                        httponly=True, samesite="lax", secure=COOKIE_SECURE)


class SignupRequest(BaseModel):
    email: str
    nickname: str
    password: str
    security_question: str | None = None
    security_answer: str | None = None


class ResetPasswordRequest(BaseModel):
    email: str
    security_question: str
    security_answer: str
    new_password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/api/signup")
async def signup(req: SignupRequest, response: Response):
    try:
        user_id = accounts.create_user(req.email, req.nickname, req.password,
                                       req.security_question, req.security_answer)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _set_login_cookie(response, user_id)
    return {"email": req.email.strip().lower(), "nickname": req.nickname.strip()}


@app.post("/api/login")
async def login(req: LoginRequest, response: Response):
    user = accounts.authenticate(req.email, req.password)
    if user is None:
        raise HTTPException(status_code=401, detail="이메일 또는 비밀번호가 올바르지 않아요.")
    _set_login_cookie(response, user["id"])
    return {"email": user["email"], "nickname": user["nickname"]}


@app.post("/api/reset_password")
async def reset_password(req: ResetPasswordRequest):
    try:
        ok = accounts.reset_password(req.email, req.security_question, req.security_answer, req.new_password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not ok:
        raise HTTPException(status_code=400, detail=(
            f"정보가 맞지 않아 바꾸지 못했어요. {accounts.RESET_MAX_FAILS}번 틀리면 "
            f"{accounts.RESET_LOCK_MINUTES}분 동안 막혀요."))
    return {"ok": True}


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    accounts.delete_session(request.cookies.get(COOKIE_NAME))
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


@app.get("/api/me")
async def me(request: Request):
    user = current_user(request)
    return {"user": {"email": user["email"], "nickname": user["nickname"],
                     "expires_at": user["expires_at"],
                     "expires_in": _seconds_left(user["expires_at"])} if user else None}


@app.post("/api/session/extend")
async def extend_session(request: Request, response: Response):
    """로그인 만료를 3시간 연장한다. 만료됐거나 로그인 상태가 아니면 401."""
    token = request.cookies.get(COOKIE_NAME)
    new_expires = accounts.extend_session(token)
    if new_expires is None:
        raise HTTPException(status_code=401, detail="로그인이 만료됐어요. 다시 로그인해 주세요.")
    remaining = _seconds_left(new_expires)
    response.set_cookie(COOKIE_NAME, token, max_age=remaining,
                        httponly=True, samesite="lax", secure=COOKIE_SECURE)
    return {"expires_at": new_expires, "expires_in": remaining}


@app.get("/api/analyses")
async def list_my_analyses(request: Request):
    user = require_user(request)
    return {"items": [_with_ball_url(item) for item in accounts.list_analyses(user["id"])]}


class TitleRequest(BaseModel):
    title: str


@app.patch("/api/analyses/{analysis_id}")
async def rename_my_analysis(analysis_id: int, req: TitleRequest, request: Request):
    user = require_user(request)
    title = accounts.rename_analysis(user["id"], analysis_id, req.title)
    if title is None:
        raise HTTPException(status_code=404, detail="기록을 찾을 수 없어요.")
    return {"title": title}


@app.delete("/api/analyses/{analysis_id}")
async def delete_my_analysis(analysis_id: int, request: Request):
    user = require_user(request)
    item = accounts.get_analysis(user["id"], analysis_id)
    if item is None or not accounts.delete_analysis(user["id"], analysis_id):
        raise HTTPException(status_code=404, detail="기록을 찾을 수 없어요.")
    vid = item["video_id"]
    if not accounts.video_owners(vid):          # 같은 영상을 쓰는 다른 기록이 없을 때만 파일 삭제
        try:
            os.remove(_video_path(vid))
        except FileNotFoundError:
            pass
        except OSError as e:                    # 재생 중이라 잠긴 경우 등: 기록 삭제는 유지
            print(f"영상 파일 삭제 실패 {vid}: {e}")
    return {"ok": True}


@app.get("/api/tournaments")
async def get_tournaments(upcoming: bool = True, source: str | None = None,
                          division: str | None = None, limit: int = 100):
    items = store.query_tournaments(upcoming_only=upcoming, source=source,
                                    division=division, limit=min(limit, 300))
    return {"count": len(items), "last_crawled": store.latest_seen(), "items": items}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    video_path = os.path.join(UPLOAD_DIR, f"{video_id}.mp4")

    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    output_dir = os.path.join(RESULTS_DIR, video_id)
    frame_path = pipeline.save_first_frame(video_path, output_dir)

    sessions[video_id] = {
        "video_path": video_path,
        "output_dir": output_dir,
    }

    return {
        "video_id": video_id,
        "frame_url": f"/results/{video_id}/first_frame.jpg",
        "video_url": f"/uploads/{video_id}.mp4",
    }


class SetFrameRequest(BaseModel):
    video_id: str
    time_sec: float


@app.post("/api/set_frame")
async def set_frame(req: SetFrameRequest):
    session = sessions.get(req.video_id)
    if session is None:
        raise HTTPException(status_code=404, detail="영상을 찾을 수 없어요. 다시 업로드해 주세요.")

    pipeline.save_first_frame(session["video_path"], session["output_dir"], req.time_sec)
    session["frame_time"] = req.time_sec

    return {"frame_url": f"/results/{req.video_id}/first_frame.jpg?t={int(req.time_sec*1000)}"}


class CalibrateRequest(BaseModel):
    video_id: str
    corners: list[list[int]]  # [[x,y] x4] 순서: 가까운 서비스라인 왼쪽 끝, 오른쪽 끝, 네트 아래 오른쪽, 네트 아래 왼쪽


def _start_tracking(session):
    """아직 추적 결과도, 진행 중인 추적도 없을 때만 뒤에서 시작한다."""
    if "full_tracks" not in session and "tracking" not in session:
        session["tracking"] = tracking_pool.submit(pipeline.track_full_video, session["video_path"])


async def _wait_for_tracks(session):
    if "full_tracks" in session:
        return
    _start_tracking(session)
    future = session["tracking"]
    try:
        full_tracks, fps = await asyncio.wrap_future(future)
    except Exception as e:
        session.pop("tracking", None)       # 다음 시도에서 다시 추적
        print(f"[선수 추적 실패] {type(e).__name__}: {e}", flush=True)
        raise HTTPException(status_code=500, detail="선수를 추적하지 못했어요. 다시 시도해 주세요.")
    session["full_tracks"] = full_tracks
    session["fps"] = fps


@app.post("/api/calibrate")
async def calibrate(req: CalibrateRequest):
    session = sessions.get(req.video_id)
    if session is None:
        raise HTTPException(status_code=404, detail="영상을 찾을 수 없어요. 다시 업로드해 주세요.")

    if len(req.corners) != 4:
        raise HTTPException(status_code=400, detail="코트 모서리 4개를 모두 지정해 주세요.")

    H = pipeline.compute_homography(req.corners)

    # 선수는 사용자가 보고 있는 한 장면에서만 찾는다
    frame_path = os.path.join(session["output_dir"], "first_frame.jpg")
    court_polygon = pipeline.court_polygon_pixels(H)
    candidates, player1_id = await asyncio.to_thread(pipeline.find_player_in_frame, frame_path, court_polygon)

    overlay = pipeline.court_overlay_segments(H)

    if player1_id is None:
        raise HTTPException(status_code=422, detail="이 장면의 코트 안에서 선수를 찾지 못했어요.")

    p1 = next(c for c in candidates if c["track_id"] == player1_id)
    session["H"] = H
    session["player_box"] = (p1["x1"], p1["y1"], p1["x2"], p1["y2"])
    session["player_time"] = session.get("frame_time", 0.0)
    _start_tracking(session)      # 전체 추적은 기다리지 않고 뒤에서 시작

    return {"candidates": candidates, "player1_id": player1_id, "overlay": overlay}


class AnalyzeRequest(BaseModel):
    video_id: str
    click_x: int | None = None
    click_y: int | None = None
    recorded_date: str | None = None   # 촬영일(YYYY-MM-DD). 로그인 상태에서 값이 있으면 기록으로 저장
    title: str = ""


@app.post("/api/analyze")
async def analyze_video(req: AnalyzeRequest, request: Request):
    session = sessions.get(req.video_id)
    if session is None or "H" not in session:
        raise HTTPException(status_code=404, detail="먼저 코트 보정을 완료해 주세요.")

    # 분석 대상은 카메라에서 가까운 선수 한 명(player1). 먼 쪽 선수는 화면에서 작게 찍혀 추적 번호가 쪼개지기 쉬워 제외
    # (click_x, click_y 는 예전 화면과의 호환을 위해 받기만 하고 쓰지 않는다)
    await _wait_for_tracks(session)
    player1_id = pipeline.match_player_track(
        session["full_tracks"], session["fps"], session["player_box"], session["player_time"])
    if player1_id is None:
        raise HTTPException(status_code=400, detail=(
            "고른 장면의 선수를 영상에서 이어서 추적하지 못했어요. 코트 보정 단계에서 다른 장면을 골라 주세요."))
    target_ids = {player1_id: "player1"}

    result = pipeline.run_full_analysis(
        session["full_tracks"], session["fps"], target_ids, session["H"],
        session["video_path"], session["output_dir"]
    )

    # 공 추적(실험 기능): 실패하거나 꺼져 있어도 선수 분석 결과는 그대로 돌려준다
    ball = None
    try:
        ball_result = pipeline.run_ball_analysis(session["video_path"], session["output_dir"])
        if ball_result is not None:
            ball = {"image_url": f"/results/{req.video_id}/ball_trajectory.jpg",
                    "tracked_frames": ball_result["tracked_frames"], "total_frames": ball_result["total_frames"]}
    except Exception as e:
        print(f"[공 추적 실패 - 선수 분석 결과만 반환] {type(e).__name__}: {e}", flush=True)

    session["stats"] = result["stats"]     # 로그인 전에 분석했다면 나중에 /api/save_result 로 저장

    saved_id = None
    user = current_user(request)
    if user is not None and req.recorded_date:
        try:
            saved_id = accounts.save_analysis(user["id"], req.video_id, req.recorded_date,
                                              req.title, result["stats"])
        except ValueError:
            raise HTTPException(status_code=400, detail="촬영일 형식이 올바르지 않아요.")

    return {
        "stats": result["stats"],
        "trajectory_url": f"/results/{req.video_id}/trajectory.jpg",
        "heatmap_url": f"/results/{req.video_id}/heatmap.png",
        "ball": ball,
        "saved_id": saved_id,
    }


class SaveResultRequest(BaseModel):
    video_id: str
    recorded_date: str
    title: str = ""


@app.post("/api/save_result")
async def save_result(req: SaveResultRequest, request: Request):
    """방금 분석한 결과를 다시 분석하지 않고 마이페이지에 저장한다."""
    user = require_user(request)
    session = sessions.get(req.video_id)
    if session is None or "stats" not in session:
        raise HTTPException(status_code=404, detail="저장할 분석 결과가 없어요. 다시 분석해 주세요.")
    try:
        saved_id = accounts.save_analysis(user["id"], req.video_id, req.recorded_date, req.title, session["stats"])
    except ValueError:
        raise HTTPException(status_code=400, detail="촬영일 형식이 올바르지 않아요.")
    return {"saved_id": saved_id}


@app.get("/uploads/{name}")
async def get_upload(name: str, request: Request):
    """올린 영상. 분석 기록으로 저장된 영상은 그 기록의 주인만 볼 수 있다."""
    m = re.fullmatch(r"([0-9a-f-]{36})\.mp4", name)
    if m is None or not os.path.isfile(_video_path(m.group(1))):
        raise HTTPException(status_code=404, detail="영상을 찾을 수 없어요.")
    owners = accounts.video_owners(m.group(1))
    if owners:
        user = current_user(request)
        if user is None or user["id"] not in owners:
            raise HTTPException(status_code=404, detail="영상을 찾을 수 없어요.")
    return FileResponse(_video_path(m.group(1)), media_type="video/mp4",
                        headers={"Cache-Control": "private, no-store"})


app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")