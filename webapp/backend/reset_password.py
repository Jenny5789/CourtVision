"""비밀번호와 보안질문을 이 PC 에서 직접 다시 정한다(보안질문이 없는 예전 계정용). 분석 기록은 그대로 남는다.
실행: python reset_password.py
"""
import getpass

import accounts


def main():
    accounts.init()
    email = input("이메일: ")
    for i, q in enumerate(accounts.SECURITY_QUESTIONS, 1):
        print(f"{i}. {q}")
    choice = input("보안질문 번호: ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(accounts.SECURITY_QUESTIONS):
        raise SystemExit("번호를 다시 확인해 주세요.")
    answer = input("답: ")
    password = getpass.getpass("새 비밀번호(입력해도 화면에 안 보여요): ")
    if password != getpass.getpass("새 비밀번호 한 번 더: "):
        raise SystemExit("두 비밀번호가 달라요.")
    try:
        ok = accounts.set_password_and_security(email, password, accounts.SECURITY_QUESTIONS[int(choice) - 1], answer)
    except ValueError as e:
        raise SystemExit(str(e))
    print("바꿨어요." if ok else "그 이메일의 계정이 없어요.")


if __name__ == "__main__":
    main()
