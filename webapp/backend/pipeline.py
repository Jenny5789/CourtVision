import cv2
import numpy as np
import pandas as pd
import os
import threading
from ultralytics import YOLO

from ball_tracker import TrackerConfig, track_ball

MODEL = YOLO("yolo26n.pt")   # 2026-11: yolo11n 에서 교체. 선수 적중률·이동거리 지표 동급, GPU/ONNX 에서 더 빠름(results/model_selection_experiment.md)
IMGSZ = int(os.environ.get("YOLO_IMGSZ", "960"))   # CPU 컨테이너에서는 값을 낮추면 빨라짐(정확도는 약간 하락)

# 사용자가 클릭하는 4점의 실제 좌표(m): 가까운 서비스라인 왼쪽 끝 -> 오른쪽 끝 -> 네트 아래 오른쪽 -> 네트 아래 왼쪽
# 좌표계: 가까운 쪽 베이스라인 y=0, 네트 y=11.885, 먼 쪽 베이스라인 y=23.77, 싱글 코트 폭 x=0~8.23
REAL_COURT_POINTS = np.array([
    [0, 5.485],
    [8.23, 5.485],
    [8.23, 11.885],
    [0, 11.885],
], dtype=np.float32)

COURT_W = 8.23
COURT_L = 23.77
FULL_COURT_POINTS = np.array([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]], dtype=np.float32)

# 보정 검증용 오버레이: 실제 코트 선(m) 선분들
COURT_LINES_M = [
    ((0, 0), (COURT_W, 0)), ((COURT_W, 0), (COURT_W, COURT_L)),
    ((COURT_W, COURT_L), (0, COURT_L)), ((0, COURT_L), (0, 0)),
    ((0, 5.485), (COURT_W, 5.485)), ((0, 18.285), (COURT_W, 18.285)),
    ((COURT_W / 2, 5.485), (COURT_W / 2, 18.285)),
    ((0, 11.885), (COURT_W, 11.885)),
]


def _project_to_pixels(H, pts_m):
    Hinv = np.linalg.inv(H)
    arr = np.array(pts_m, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(arr, Hinv).reshape(-1, 2)


def court_polygon_pixels(H):
    """전체 코트(싱글) 외곽을 픽셀 좌표로 투영 (선수 후보 필터용)"""
    return _project_to_pixels(H, FULL_COURT_POINTS).astype(int).tolist()


def court_overlay_segments(H):
    """코트 선들을 픽셀 좌표 선분 [[x1,y1,x2,y2], ...]로 투영 (화면에 겹쳐 그려 보정 확인용)"""
    segs = []
    for (a, b) in COURT_LINES_M:
        p = _project_to_pixels(H, [a, b])
        segs.append([float(p[0][0]), float(p[0][1]), float(p[1][0]), float(p[1][1])])
    return segs


def save_first_frame(video_path, output_dir, time_sec=0.0):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError("영상을 읽을 수 없어요.")

    os.makedirs(output_dir, exist_ok=True)
    frame_path = os.path.join(output_dir, "first_frame.jpg")
    cv2.imwrite(frame_path, frame)
    return frame_path


def order_court_points(points):
    """클릭 순서와 무관하게 화면 위치로 정렬: 가까운-왼쪽, 가까운-오른쪽, 먼-오른쪽, 먼-왼쪽
    (카메라에 가까운 점일수록 화면 아래쪽 = y가 큼)"""
    by_y = sorted(points, key=lambda p: p[1])
    far = sorted(by_y[:2], key=lambda p: p[0])
    near = sorted(by_y[2:], key=lambda p: p[0])
    return [near[0], near[1], far[1], far[0]]


def compute_homography(court_corners):
    ordered = order_court_points([list(p) for p in court_corners])
    pixel_points = np.array(ordered, dtype=np.float32)
    H, _ = cv2.findHomography(pixel_points, REAL_COURT_POINTS)
    return H


def track_full_video(video_path):
    """영상 전체를 한 번만 추적해서 모든 사람의 프레임별 위치를 반환 (한 번만 실행, 재사용됨)"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    rows = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = MODEL.track(frame, classes=[0], conf=0.3, imgsz=IMGSZ,
                               tracker="botsort.yaml", persist=True, verbose=False)

        for box in results[0].boxes:
            tid = int(box.id[0]) if box.id is not None else -1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            rows.append({
                "frame": frame_idx,
                "time": round(frame_idx / fps, 3),
                "track_id": tid,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

        frame_idx += 1

    cap.release()
    return pd.DataFrame(rows), fps


_detect_model = None
_detect_lock = threading.Lock()   # 동시에 두 요청이 들어와도 모델은 한 번에 하나씩 쓴다


def _get_detect_model():
    """한 장면 검출용 모델. 전체 추적(MODEL)이 뒤에서 도는 중에도 쓸 수 있도록 따로 둔다."""
    global _detect_model
    if _detect_model is None:
        _detect_model = YOLO("yolo26n.pt")
    return _detect_model


def _detect_people(image):
    with _detect_lock:
        boxes = _get_detect_model().predict(image, classes=[0], conf=0.3, imgsz=IMGSZ, verbose=False)[0].boxes
    return [tuple(map(int, box.xyxy[0])) for box in boxes]


def find_player_in_frame(frame_path, court_corners):
    """화면에 보여 준 한 장면에서만 사람을 찾는다. (후보 목록, 가장 큰 후보의 번호) 를 돌려주고, 없으면 ([], None)"""
    image = cv2.imread(frame_path)
    if image is None:
        raise ValueError("장면 이미지를 읽을 수 없어요.")
    boxes = pd.DataFrame(
        [{"frame": 0, "track_id": i, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
         for i, b in enumerate(_detect_people(image))],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
    if boxes.empty:
        return [], None
    return get_candidates_at_time(boxes, 1.0, court_corners, 0.0)


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_player_track(full_tracks, fps, box, time_sec, min_iou=0.3):
    """한 장면에서 고른 선수 박스와 같은 사람의 추적 번호를 찾는다. 고른 시각에서 가까운 장면부터(앞뒤 0.5초) 본다."""
    if full_tracks.empty:
        return None
    target = round(time_sec * fps)
    near = full_tracks[((full_tracks["frame"] - target).abs() <= fps / 2) & (full_tracks["track_id"] >= 0)]
    for frame in sorted(near["frame"].unique(), key=lambda f: abs(f - target)):
        scored = [(_iou(box, (r["x1"], r["y1"], r["x2"], r["y2"])), int(r["track_id"]))
                  for _, r in near[near["frame"] == frame].iterrows()]
        best_iou, best_id = max(scored)
        if best_iou >= min_iou:
            return best_id
    return None


def get_candidates_at_time(full_tracks, fps, court_corners, time_sec):
    court_polygon = np.array(court_corners, dtype=np.int32)
    target_frame = round(time_sec * fps)

    # 가장 가까운 프레임 찾기
    available_frames = full_tracks["frame"].unique()
    nearest_frame = min(available_frames, key=lambda f: abs(f - target_frame))
    frame_rows = full_tracks[full_tracks["frame"] == nearest_frame]

    candidates = []
    for _, row in frame_rows.iterrows():
        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        bottom_center = (int((x1 + x2) / 2), int(y2))
        if cv2.pointPolygonTest(court_polygon, bottom_center, True) < -150:
            continue
        candidates.append({"track_id": int(row["track_id"]), "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})

    player1_id = None
    if candidates:
        areas = [(c["track_id"], (c["x2"] - c["x1"]) * (c["y2"] - c["y1"])) for c in candidates]
        player1_id = max(areas, key=lambda a: a[1])[0]

    return candidates, player1_id


def run_full_analysis(full_tracks, fps, target_ids, H, video_path, output_dir):
    """target_ids: {track_id: "player1" 또는 "player2"}"""
    os.makedirs(output_dir, exist_ok=True)

    df = full_tracks[full_tracks["track_id"].isin(target_ids.keys())].copy()
    if df.empty:
        raise ValueError("선택한 선수를 추적하지 못했어요.")

    df["player"] = df["track_id"].map(target_ids)
    df["pixel_x"] = ((df["x1"] + df["x2"]) / 2).astype(int)
    df["pixel_y"] = df["y2"]

    smoothed = []
    for player, group in df.groupby("player"):
        group = group.sort_values("frame").reset_index(drop=True)
        group["pixel_x_smooth"] = group["pixel_x"].rolling(window=9, center=True, min_periods=1).mean()
        group["pixel_y_smooth"] = group["pixel_y"].rolling(window=9, center=True, min_periods=1).mean()
        smoothed.append(group)
    df = pd.concat(smoothed, ignore_index=True)

    pixel_coords = df[["pixel_x_smooth", "pixel_y_smooth"]].values.astype(np.float32).reshape(-1, 1, 2)
    court_coords = cv2.perspectiveTransform(pixel_coords, H).reshape(-1, 2)
    df["court_x"] = court_coords[:, 0]
    df["court_y"] = court_coords[:, 1]

    results_list = []
    stats = {}
    for player, group in df.groupby("player"):
        group = group.sort_values("frame").reset_index(drop=True)
        group["court_x_smooth"] = group["court_x"].rolling(window=9, center=True, min_periods=1).mean()
        group["court_y_smooth"] = group["court_y"].rolling(window=9, center=True, min_periods=1).mean()

        dx = group["court_x_smooth"].diff()
        dy = group["court_y_smooth"].diff()
        dt = group["time"].diff()
        group["distance"] = np.sqrt(dx**2 + dy**2)
        group["speed"] = group["distance"] / dt

        stats[player] = {
            "total_distance_m": round(float(group["distance"].sum()), 2),
            "avg_speed_mps": round(float(group["speed"].mean()), 2),
            "max_speed_mps": round(float(group["speed"].max()), 2),
        }
        results_list.append(group)

    final_df = pd.concat(results_list, ignore_index=True)
    csv_path = os.path.join(output_dir, "player_tracking_analysis.csv")
    final_df.to_csv(csv_path, index=False)

    trajectory_path = _draw_trajectory(video_path, final_df, output_dir)
    heatmap_path = _draw_heatmap(final_df, output_dir)

    return {
        "csv_path": csv_path,
        "trajectory_image": trajectory_path,
        "heatmap_image": heatmap_path,
        "stats": stats,
    }


def _draw_trajectory(video_path, df, output_dir):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    player_colors = {
        "player1": ((255, 0, 0), (0, 0, 255)),
        "player2": ((0, 255, 255), (255, 0, 255)),
    }

    for player in sorted(df["player"].unique()):
        sub = df[df["player"] == player].reset_index(drop=True)
        points = sub[["pixel_x", "pixel_y"]].values.astype(int)
        n = len(points)
        start_color, end_color = player_colors.get(player, ((255, 255, 255), (255, 255, 255)))
        for i in range(1, n):
            t = i / (n - 1)
            color = tuple(int(start_color[c] * (1 - t) + end_color[c] * t) for c in range(3))
            cv2.line(frame, tuple(points[i - 1]), tuple(points[i]), color, 2)

    path = os.path.join(output_dir, "trajectory.jpg")
    cv2.imwrite(path, frame)
    return path


def _draw_heatmap(df, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, PowerNorm

    BG, FG, GRID = "#141c19", "#eef2ec", "#8a9891"
    # 한 자리에 오래 서 있으면 나머지 칸이 검게 묻히므로, 적게 머문 칸을 끌어올려 칠한다(순서는 그대로)
    GAMMA = 0.35
    CMAP = ListedColormap(matplotlib.colormaps["hot"](np.linspace(0.12, 1.0, 256)))
    BIN = 0.25                              # 한 칸 = 25cm x 25cm (가로세로 같은 크기)
    X_LO, X_HI = -1.0, COURT_W + 1.0        # 가로축은 코트 폭 전체 + 여백으로 고정

    players = sorted(df["player"].unique())
    fig, axes = plt.subplots(len(players), 1, figsize=(9, 4.2 * len(players)), squeeze=False)
    fig.patch.set_facecolor(BG)

    for ax, player in zip(axes[:, 0], players):
        sub = df[df["player"] == player].dropna(subset=["court_x_smooth", "court_y_smooth"])
        y_lo = sub["court_y_smooth"].min() - 1.0
        y_hi = sub["court_y_smooth"].max() + 1.0
        if y_hi - y_lo < 5.0:               # 너무 납작해지지 않게 최소 세로 범위 확보
            y_hi = y_lo + 5.0

        xs = np.arange(X_LO, X_HI + BIN, BIN)
        ys = np.arange(y_lo, y_hi + BIN, BIN)
        heat, _, _ = np.histogram2d(sub["court_x_smooth"], sub["court_y_smooth"], bins=[xs, ys])
        norm = PowerNorm(gamma=GAMMA, vmin=0, vmax=max(heat.max(), 1))
        heat = np.ma.masked_where(heat == 0, heat)

        ax.set_facecolor("black")
        ax.imshow(heat.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]],
                  cmap=CMAP, norm=norm, aspect="equal", interpolation="nearest")   # aspect equal: 1m = 1m

        # 코트 선 (범위 안에 있는 것만): 베이스라인, 서비스라인, 네트, 사이드라인
        for y, name, lw in [(0, "baseline", 2.5), (5.485, "service line", 1.5), (11.885, "net", 2.0),
                            (18.285, "service line", 1.5), (COURT_L, "baseline", 2.5)]:
            if y_lo <= y <= y_hi:
                ax.plot([0, COURT_W], [y, y], color="white", lw=lw, alpha=0.85)
                ax.text(COURT_W + 0.1, y, name, color=GRID, fontsize=8, va="center")
        for x in (0, COURT_W):
            ax.plot([x, x], [max(y_lo, 0), min(y_hi, COURT_L)], color="white", lw=1.5, alpha=0.85)

        ax.set_xlim(X_LO, X_HI)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(f"{player} Heatmap", color=FG)
        ax.set_xlabel("Court width (m)", color=FG)
        ax.set_ylabel("Distance from baseline (m)", color=FG)
        ax.tick_params(colors=FG)
        for spine in ax.spines.values():
            spine.set_color(GRID)

    plt.tight_layout()
    path = os.path.join(output_dir, "heatmap.png")
    plt.savefig(path, facecolor=BG, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 공 추적 (실험 기능): 공 검출 모델(v4)로 프레임별 후보를 뽑고 공 추적기로 이어 하나의 궤적으로 만든다.
# - 가중치(models/*.pt)는 저장소에 없으므로 파일이 없으면 기능이 꺼지고 선수 분석만 동작한다.
# - 설정은 4개 그룹(video9·TrackNet game5·game6-10·video10)에서 모두 무너지지 않는 값을 골랐다
#   (video10 결과를 보고 골라 video10 은 더 이상 깨끗한 시험 데이터가 아님, results/model_selection_experiment.md).
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BALL_MODEL_PATH = os.environ.get("COURTVISION_BALL_MODEL", os.path.join(_ROOT, "models", "tennis_ball_v4_yolo26n.pt"))
BALL_ENABLED = os.environ.get("COURTVISION_BALL", "1") != "0"    # 0 이면 공 추적을 끈다(분석 시간 단축)
BALL_CONF, BALL_IMGSZ, BALL_TOPK = 0.1, 960, 8                   # 후보는 낮은 기준으로 넉넉히 뽑고 추적기가 거른다
BALL_DRAW_LINK = 0.06                                            # 그림에서 점끼리 선으로 잇는 최대 거리(영상 너비 대비, 프레임당)
BALL_CFG = TrackerConfig(max_gap=3, start_cost=5.0, dist_weight=1.0, conf_bias=2.2, min_peak_conf=0.30, trim_conf=0.2)
_ball_model = None


def _get_ball_model():
    """공 검출 모델을 처음 필요할 때 한 번만 불러온다. 꺼져 있거나 가중치가 없으면 None."""
    global _ball_model
    if not BALL_ENABLED or not os.path.exists(BALL_MODEL_PATH):
        return None
    if _ball_model is None:
        _ball_model = YOLO(BALL_MODEL_PATH)
    return _ball_model


def _ball_detect_frames(video_path, model):
    """프레임마다 공 후보 [x, y, conf] 배열을 모은다(확신도 높은 순 상위 BALL_TOPK 개). (후보 목록, 영상 너비) 반환."""
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    dets = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        boxes = model.predict(frame, conf=BALL_CONF, imgsz=BALL_IMGSZ, verbose=False)[0].boxes
        if boxes is None or len(boxes) == 0:
            dets.append(np.zeros((0, 3), np.float32))
            continue
        xy = boxes.xywh[:, :2].cpu().numpy()
        conf = boxes.conf.cpu().numpy()[:, None]
        cand = np.hstack([xy, conf]).astype(np.float32)
        dets.append(cand[np.argsort(-cand[:, 2])[:BALL_TOPK]])
    cap.release()
    return dets, width


def run_ball_analysis(video_path, output_dir):
    """공 추적을 실행해 결과 그림·CSV 를 저장한다. 기능이 꺼져 있거나 가중치가 없으면 None."""
    model = _get_ball_model()
    if model is None:
        return None
    dets, width = _ball_detect_frames(video_path, model)
    if not dets:
        return None
    out = track_ball(dets, width, BALL_CFG)

    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame({"frame": np.arange(len(out)), "x": out[:, 0], "y": out[:, 1], "conf": out[:, 2],
                  "state": out[:, 3].astype(int)}).to_csv(os.path.join(output_dir, "ball_tracking.csv"), index=False)
    image = _draw_ball_trajectory(video_path, out, output_dir)
    return {"image": image, "tracked_frames": int((out[:, 3] > 0).sum()), "total_frames": len(out)}


def _draw_ball_trajectory(video_path, out, output_dir):
    """첫 프레임 위에 공 궤적(시간 순서대로 노란색 -> 주황색)을 그린다. 끊긴 구간은 이어 그리지 않는다."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    tracked = [i for i in range(len(out)) if out[i, 3] > 0]
    n = max(len(tracked), 1)
    link_limit = BALL_DRAW_LINK * frame.shape[1]                  # 이보다 멀리 떨어진 점은 서로 다른 구간으로 보고 잇지 않음
    for k, i in enumerate(tracked):
        t = k / max(n - 1, 1)
        color = (0, int(255 - 120 * t), 255)                      # BGR: 노란색(0,255,255) -> 주황색(0,135,255)
        p = (int(out[i, 0]), int(out[i, 1]))
        if i > 0 and out[i - 1, 3] > 0 and np.hypot(out[i, 0] - out[i - 1, 0], out[i, 1] - out[i - 1, 1]) <= link_limit:
            cv2.line(frame, (int(out[i - 1, 0]), int(out[i - 1, 1])), p, color, 2)
        if out[i, 3] == 1:                                        # 검출된 점만 원으로 표시(보간한 점은 선만)
            cv2.circle(frame, p, 4, color, -1)

    path = os.path.join(output_dir, "ball_trajectory.jpg")
    cv2.imwrite(path, frame)
    return path