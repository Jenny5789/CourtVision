"""보안질문으로 비밀번호 재설정."""
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import accounts
import main
from crawler import store

EMAIL, OLD, NEW = "reset@example.com", "password123", "newpassword456"
Q, A = accounts.SECURITY_QUESTIONS[0], "Han River School"


@pytest.fixture
def user(db):
    return accounts.create_user(EMAIL, "닉", OLD, Q, A)


def test_correct_answer_changes_password_and_logs_out(user):
    token = accounts.create_session(user)
    assert accounts.reset_password(EMAIL, Q, "  hanriver school ", NEW)   # 띄어쓰기·대소문자 무시
    assert accounts.authenticate(EMAIL, NEW) and not accounts.authenticate(EMAIL, OLD)
    assert accounts.user_from_token(token) is None


def test_wrong_answer_question_or_email_changes_nothing(user):
    assert not accounts.reset_password(EMAIL, Q, "wrong", NEW)
    assert not accounts.reset_password(EMAIL, accounts.SECURITY_QUESTIONS[1], A, NEW)
    assert not accounts.reset_password("none@example.com", Q, A, NEW)
    assert accounts.authenticate(EMAIL, OLD)


def test_locks_after_repeated_failures(user):
    for _ in range(accounts.RESET_MAX_FAILS):
        assert not accounts.reset_password(EMAIL, Q, "wrong", NEW)
    assert not accounts.reset_password(EMAIL, Q, A, NEW)       # 잠긴 동안에는 맞는 답도 거절
    with sqlite3.connect(store.DB_PATH) as c:
        c.execute("UPDATE users SET reset_locked_until='2000-01-01T00:00:00'")
    assert accounts.reset_password(EMAIL, Q, A, NEW)


def test_answer_is_not_stored_as_plain_text(user):
    with sqlite3.connect(store.DB_PATH) as c:
        stored = c.execute("SELECT security_answer_hash FROM users").fetchone()[0]
    assert "han" not in stored.lower()


@pytest.mark.parametrize("question,answer", [("아무 질문", "답이야"), (Q, " a "), (Q, None)])
def test_signup_rejects_bad_security_input(db, question, answer):
    with pytest.raises(ValueError):
        accounts.create_user(EMAIL, "닉", OLD, question, answer)


def test_old_database_gets_new_columns_and_local_reset_works(db):
    with sqlite3.connect(store.DB_PATH) as c:
        c.execute("DROP TABLE users")
        c.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE,"
                  " nickname TEXT NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)")
        c.execute("INSERT INTO users(email, nickname, password_hash, created_at) VALUES(?,?,?,?)",
                  (EMAIL, "옛계정", accounts._hash_password(OLD), "2026-01-01T00:00:00"))
    accounts.init()
    accounts.init()                                            # 두 번 실행해도 문제없어야 함
    assert accounts.authenticate(EMAIL, OLD)
    assert not accounts.reset_password(EMAIL, Q, A, NEW)       # 보안질문이 없는 예전 계정
    assert accounts.set_password_and_security(EMAIL, NEW, Q, A)
    assert accounts.authenticate(EMAIL, NEW)


def test_api_signup_then_reset(db):
    client = TestClient(main.app)
    body = {"email": EMAIL, "nickname": "닉", "password": OLD, "security_question": Q, "security_answer": A}
    assert client.post("/api/signup", json=body).status_code == 200
    req = {"email": EMAIL, "security_question": Q, "security_answer": "wrong", "new_password": NEW}
    assert client.post("/api/reset_password", json=req).status_code == 400
    assert client.post("/api/reset_password", json={**req, "security_answer": A, "new_password": "short"}).status_code == 400
    assert client.post("/api/reset_password", json={**req, "security_answer": A}).status_code == 200
    assert client.get("/api/me").json()["user"] is None
    assert client.post("/api/login", json={"email": EMAIL, "password": NEW}).status_code == 200


def test_frontend_lists_the_same_questions():
    html = (Path(main.FRONTEND_DIR) / "index.html").read_text(encoding="utf-8")
    for q in accounts.SECURITY_QUESTIONS:
        assert f"<option>{q}</option>" in html
