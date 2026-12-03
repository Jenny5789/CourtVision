"""KTA 대회별 상세 링크."""
from crawler import kta, run_crawl, store

HEAD = "<tr><th>번호</th><th>대회기간</th><th>기간</th><th>대회명칭</th><th>장소</th></tr>"


def table(name, onclick):
    attr = f' onclick="{onclick}"' if onclick else ""
    return (f"<table>{HEAD}<tr><td>1</td><td>2099.03.01 ~ 2099.03.02</td><td>2일</td>"
            f"<td{attr}>{name}</td><td>서울</td></tr></table>")


HTML = (table("가", "getCmptDetail('209900001','20036');") + table("나", "") +
        table("다", "somethingElse('1');"))


def test_detail_link_is_built_from_onclick():
    rows = kta.parse_html(HTML, 2099)
    assert rows[0]["url"] == ("https://www.kortennis.or.kr/cmpt/cmptDetail.do"
                              "?_code=20036&cmptCd=92&cmptSeq=209900001")
    assert rows[1]["url"] == "" and rows[2]["url"] == ""


def test_collect_falls_back_to_list_page_and_updates_old_links(db, monkeypatch):
    monkeypatch.setattr(run_crawl.kta, "fetch_year_html", lambda year, use_cache=True: HTML)
    monkeypatch.setattr(run_crawl.kato, "fetch_year_html", lambda year, use_cache=True: None)
    rows = run_crawl.collect(refresh=True)
    assert rows[1]["url"] == run_crawl.KTA_LIST_URL

    old = [{**r, "url": run_crawl.KTA_LIST_URL} for r in rows]   # 예전에 목록 주소로 저장된 상태
    first = store.upsert(old)["new"]
    assert store.upsert(rows)["new"] == 0                        # 중복으로 새로 생기지 않음
    items = store.query_tournaments(source="KTA")
    assert len(items) == first
    assert {t["name"]: t["url"] for t in items}["가"].endswith("cmptSeq=209900001")
