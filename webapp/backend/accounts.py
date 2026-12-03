"""회원/로그인 세션/분석 기록 저장 (SQLite). 크롤러와 같은 DB 파일을 쓴다."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta

from crawler.store import DB_PATH

SESSION_DAYS = 1
EXTEND_HOURS = 3        # '연장' 버튼을 한 번 누를 때 늘어나는 시간
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RESET_MAX_FAILS = 5      # 보안질문을 이만큼 틀리면
RESET_LOCK_MINUTES = 10  # 이 시간 동안 재설정을 막는다
# 화면(index.html)의 선택 목록과 같아야 한다
SECURITY_QUESTIONS = [
    "처음 다닌 학교 이름은?",
    "어릴 때 살던 동네 이름은?",
    "기억에 남는 선생님 성함은?",
    "처음 키운 반려동물 이름은?",
    "가장 좋아하는 책 제목은?",
]
# 보안질문 기능 전에 만들어진 DB 에는 없는 칸
USER_EXTRA_COLUMNS = {
    "security_question": "TEXT",
    "security_answer_hash": "TEXT",
    "reset_fail_count": "INTEGER NOT NULL DEFAULT 0",
    "reset_locked_until": "TEXT",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    nickname TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS login_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    video_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    recorded_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    UNIQUE(user_id, video_id)
);
CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id, recorded_date);
"""


def _conn():
    os.makedirs(os.path.dirname(str(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with _conn() as c:
        c.executescript(SCHEMA)
        have = {r["name"] for r in c.execute("PRAGMA table_info(users)")}
        for name, kind in USER_EXTRA_COLUMNS.items():
            if name not in have:
                c.execute(f"ALTER TABLE users ADD COLUMN {name} {kind}")


# ---- 비밀번호 (scrypt + 사용자별 salt) ----
def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return salt.hex() + "$" + dk.hex()


def _verify_password(password: str, stored: str) -> bool:
    salt_hex, dk_hex = stored.split("$")
    dk = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1)
    return hmac.compare_digest(dk.hex(), dk_hex)


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _check_password(password: str):
    if len(password) < 8:
        raise ValueError("비밀번호는 8자 이상이어야 해요.")


def _normalize_answer(answer: str) -> str:
    """띄어쓰기·대소문자 차이는 같은 답으로 본다."""
    return "".join(answer.split()).lower()


def _security_values(question: str | None, answer: str | None):
    if question not in SECURITY_QUESTIONS:
        raise ValueError("보안질문을 선택해 주세요.")
    normalized = _normalize_answer(answer or "")
    if len(normalized) < 2:
        raise ValueError("보안질문의 답은 2자 이상 입력해 주세요.")
    return question, _hash_password(normalized)


def create_user(email: str, nickname: str, password: str,
                question: str | None = None, answer: str | None = None) -> int:
    email = email.strip().lower()
    nickname = nickname.strip()
    if not EMAIL_RE.match(email):
        raise ValueError("이메일 형식이 올바르지 않아요.")
    if not (1 <= len(nickname) <= 20):
        raise ValueError("닉네임은 1~20자로 입력해 주세요.")
    _check_password(password)
    security = (None, None) if question is None and answer is None else _security_values(question, answer)
    try:
        with _conn() as c:
            cur = c.execute(
                "INSERT INTO users(email, nickname, password_hash, created_at, security_question, security_answer_hash)"
                " VALUES(?,?,?,?,?,?)",
                (email, nickname, _hash_password(password), _now(), *security))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("이미 가입된 이메일이에요.")


def authenticate(email: str, password: str):
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    if row is None:
        _hash_password(password)  # 존재 여부와 상관없이 비슷한 시간이 걸리도록
        return None
    return dict(row) if _verify_password(password, row["password_hash"]) else None


# ---- 비밀번호 재설정 (보안질문) ----
def set_password_and_security(email: str, password: str, question: str, answer: str) -> bool:
    """본인 PC 에서 직접 실행하는 reset_password.py 용. 확인 절차가 없으므로 API 에 연결하지 않는다."""
    _check_password(password)
    security = _security_values(question, answer)
    with _conn() as c:
        row = c.execute("SELECT id FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
        if row is None:
            return False
        c.execute("UPDATE users SET password_hash=?, security_question=?, security_answer_hash=?,"
                  " reset_fail_count=0, reset_locked_until=NULL WHERE id=?",
                  (_hash_password(password), *security, row["id"]))
        c.execute("DELETE FROM login_sessions WHERE user_id=?", (row["id"],))
    return True


def reset_password(email: str, question: str, answer: str, new_password: str) -> bool:
    """보안질문과 답이 맞으면 비밀번호를 바꾸고 기존 로그인을 모두 해제한다.
    실패 이유(없는 계정, 틀린 답, 잠김)는 구분해서 알려주지 않는다."""
    _check_password(new_password)
    normalized = _normalize_answer(answer)
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
        if row is None or row["security_answer_hash"] is None:
            _hash_password(normalized)
            return False
        if row["reset_locked_until"] and row["reset_locked_until"] > _now():
            return False
        if question != row["security_question"] or not _verify_password(normalized, row["security_answer_hash"]):
            fails, locked = row["reset_fail_count"] + 1, None
            if fails >= RESET_MAX_FAILS:
                fails = 0
                locked = (datetime.now() + timedelta(minutes=RESET_LOCK_MINUTES)).isoformat(timespec="seconds")
            c.execute("UPDATE users SET reset_fail_count=?, reset_locked_until=? WHERE id=?",
                      (fails, locked, row["id"]))
            return False
        c.execute("UPDATE users SET password_hash=?, reset_fail_count=0, reset_locked_until=NULL WHERE id=?",
                  (_hash_password(new_password), row["id"]))
        c.execute("DELETE FROM login_sessions WHERE user_id=?", (row["id"],))
    return True


# ---- 로그인 세션 (쿠키에는 무작위 토큰, DB에는 그 해시만 저장) ----
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires = (datetime.now() + timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")
    with _conn() as c:
        c.execute("DELETE FROM login_sessions WHERE expires_at < ?", (_now(),))
        c.execute("INSERT INTO login_sessions VALUES(?,?,?)", (_token_hash(token), user_id, expires))
    return token


def user_from_token(token: str | None):
    if not token:
        return None
    with _conn() as c:
        row = c.execute(
            """SELECT u.id, u.email, u.nickname, s.expires_at FROM login_sessions s
               JOIN users u ON u.id = s.user_id
               WHERE s.token_hash=? AND s.expires_at > ?""",
            (_token_hash(token), _now())).fetchone()
    return dict(row) if row else None


def extend_session(token: str | None) -> str | None:
    """유효한 세션의 만료 시각을 EXTEND_HOURS 시간 뒤로 미룬다. 새 만료 시각을 돌려주고, 무효면 None."""
    if not token:
        return None
    with _conn() as c:
        row = c.execute("SELECT expires_at FROM login_sessions WHERE token_hash=? AND expires_at > ?",
                        (_token_hash(token), _now())).fetchone()
        if row is None:
            return None
        new = (datetime.fromisoformat(row["expires_at"]) + timedelta(hours=EXTEND_HOURS)
               ).isoformat(timespec="seconds")
        c.execute("UPDATE login_sessions SET expires_at=? WHERE token_hash=?", (new, _token_hash(token)))
        return new


def delete_session(token: str | None):
    if token:
        with _conn() as c:
            c.execute("DELETE FROM login_sessions WHERE token_hash=?", (_token_hash(token),))


# ---- 분석 기록 ----
def save_analysis(user_id: int, video_id: str, recorded_date: str, title: str, stats: dict) -> int:
    datetime.strptime(recorded_date, "%Y-%m-%d")  # 형식 검증
    with _conn() as c:
        c.execute(
            """INSERT INTO analyses(user_id, video_id, title, recorded_date, created_at, stats_json)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(user_id, video_id) DO UPDATE SET
                 title=excluded.title, recorded_date=excluded.recorded_date,
                 created_at=excluded.created_at, stats_json=excluded.stats_json""",
            (user_id, video_id, title.strip()[:60], recorded_date, _now(), json.dumps(stats)))
        return c.execute("SELECT id FROM analyses WHERE user_id=? AND video_id=?",
                         (user_id, video_id)).fetchone()["id"]


def _row_to_analysis(r):
    d = dict(r)
    d["stats"] = json.loads(d.pop("stats_json"))
    vid = d["video_id"]
    d["trajectory_url"] = f"/results/{vid}/trajectory.jpg"
    d["heatmap_url"] = f"/results/{vid}/heatmap.png"
    return d


def list_analyses(user_id: int, limit: int = 200):
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY recorded_date DESC, id DESC LIMIT ?",
            (user_id, limit)).fetchall()
    return [_row_to_analysis(r) for r in rows]


def get_analysis(user_id: int, analysis_id: int):
    with _conn() as c:
        r = c.execute("SELECT * FROM analyses WHERE id=? AND user_id=?",
                      (analysis_id, user_id)).fetchone()
    return _row_to_analysis(r) if r else None


def rename_analysis(user_id: int, analysis_id: int, title: str) -> str | None:
    """본인 기록의 제목만 바꾼다. 저장된 제목을 돌려주고, 대상이 없으면 None."""
    title = title.strip()[:60]
    with _conn() as c:
        changed = c.execute("UPDATE analyses SET title=? WHERE id=? AND user_id=?",
                            (title, analysis_id, user_id)).rowcount > 0
    return title if changed else None


def video_owners(video_id: str) -> set[int]:
    """이 영상으로 분석 기록을 저장한 사용자들. 비어 있으면 저장된 기록이 없는 영상."""
    with _conn() as c:
        return {r["user_id"] for r in c.execute("SELECT user_id FROM analyses WHERE video_id=?", (video_id,))}


def delete_analysis(user_id: int, analysis_id: int) -> bool:
    with _conn() as c:
        return c.execute("DELETE FROM analyses WHERE id=? AND user_id=?",
                         (analysis_id, user_id)).rowcount > 0
