#!/usr/bin/env python3
"""n차 폴더의 업무 공유 문서를 모아 `[n차] 업무 종합` 페이지 하나로 만든다.

스킬(.claude/commands/confluence-summary.md)이 쓰는 도구다. 연결·md 변환은
confluence_doc.py 의 것을 그대로 쓴다.

  python .claude/confluence/confluence_summary.py --collect 8 --out <폴더>
  python .claude/confluence/confluence_summary.py --fetch 45219845 --out <폴더>
  python .claude/confluence/confluence_summary.py --json summary.json --dry-run
  python .claude/confluence/confluence_summary.py --json summary.json
"""

import argparse
import html
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import confluence_doc as cd  # noqa: E402

CONFIG = cd.CONFIG
KIND = "종합"
# 본문에서 원 문서로 거는 링크. `[보이는 글](page:45219845)`.
PAGE_LINK_RE = re.compile(r"\]\(page:(\d+)\)")
ROUND_RE = re.compile(r"^\s*\[(\d+)차\]")


def summary_title(n: str, part: str | None = None) -> str:
    """`[n차] 업무 종합`. 앞 종합 뒤에 나온 문서만 따로 묶은 페이지는 `[n차] 업무 종합 (2)` 처럼 번호를 붙인다."""
    return f"[{n}차] 업무 {KIND}" + (f" ({part})" if part else "")


def store_key(d: dict) -> str:
    """디스코드 저장본·custom_id 에 쓰는 이름. 번호 붙은 종합은 `9-2` 처럼."""
    return f"{d['round']}-{d['part']}" if d.get("part") else str(d["round"])


def page_url(pid: str) -> str:
    return f"{CONFIG['base_url']}/spaces/{CONFIG['space_key']}/pages/{pid}"


# ---------------------------------------------------------------- 수집


def search(cf: cd.Confluence, cql: str, expand: str = "") -> list[dict]:
    """CQL 검색 결과의 content 를 전부.

    다음 쪽은 응답의 `_links.next` 커서로 받는다. `start` 를 올려 보내면 검색 API 가
    무시하고 첫 쪽을 다시 돌려줘서 끝없이 돈다.
    """
    out = []
    r = cf.client.get(
        f"{cf.base}/rest/api/search", params={"cql": cql, "limit": 100, "expand": expand}
    )
    while True:
        j = cf._check(r)
        out += [it["content"] for it in j.get("results", []) if "content" in it]
        nxt = j.get("_links", {}).get("next")
        if not nxt:
            return out
        r = cf.client.get(cf.base + nxt)


def storage_to_md(xhtml: str) -> str:
    """storage XHTML 을 읽기용 md 로 바꾼다. 모델이 읽을 사본이라 모양보다 내용을 살린다.

    소제목·문단·목록·표·코드·링크를 살리고, 앵커 매크로는 버린다. 다른 페이지로 가는
    링크는 `⟦제목⟧` 으로 남긴다 — 문서 사이 연결을 찾는 근거다. 제목에 `[8차]` 처럼
    대괄호가 들어 있어 `[[ ]]` 로는 경계를 못 가린다.
    """
    root = cd.parse_storage(xhtml)
    AC = "{http://atlassian.com/content}"
    RI = "{http://atlassian.com/resource/identifier}"

    def inl(el: ET.Element) -> str:
        parts = [el.text or ""]
        for ch in el:
            tag = ch.tag
            if tag == f"{AC}link":
                page = ch.find(f"{RI}page")
                body = "".join(ch.itertext()).strip()
                if page is not None:
                    parts.append(f"⟦{page.get(f'{RI}content-title')}⟧")
                else:
                    parts.append(body)
            elif tag == f"{AC}structured-macro":
                name = ch.get(f"{AC}name")
                if name not in ("anchor",):
                    parts.append("".join(ch.itertext()))
            elif tag == f"{AC}image":
                parts.append("[이미지]")
            elif tag == "a":
                parts.append(f"[{''.join(ch.itertext()).strip()}]({ch.get('href')})")
            elif tag == "code":
                parts.append(f"`{''.join(ch.itertext())}`")
            elif tag in ("strong", "b"):
                parts.append(f"**{inl(ch).strip()}**")
            elif tag == "br":
                parts.append(" / ")
            else:
                parts.append(inl(ch))
            parts.append(ch.tail or "")
        return re.sub(r"[ \t]+", " ", "".join(parts))

    out: list[str] = []

    def block(el: ET.Element, depth: int = 0) -> None:
        tag = el.tag
        if tag in cd.HEADINGS:
            out.append("\n" + "#" * int(tag[1]) + " " + inl(el).strip())
        elif tag == "p":
            t = inl(el).strip()
            if t:
                out.append(t)
        elif tag in ("ul", "ol"):
            for i, li in enumerate(el.findall("li"), 1):
                mark = f"{i}." if tag == "ol" else "-"
                head = [c for c in li if c.tag not in ("ul", "ol")]
                text = " ".join(inl(c).strip() for c in head) if head else inl(li).strip()
                out.append("  " * depth + f"{mark} {(li.text or '').strip()} {text}".rstrip())
                for sub in li:
                    if sub.tag in ("ul", "ol"):
                        block(sub, depth + 1)
        elif tag == "table":
            rows = list(el.iter("tr"))
            for i, tr in enumerate(rows):
                cells = [inl(c).strip().replace("|", "\\|") for c in tr if c.tag in ("td", "th")]
                out.append("| " + " | ".join(cells) + " |")
                if i == 0:
                    out.append("|" + "---|" * len(cells))
        elif tag == f"{AC}structured-macro":
            name = el.get(f"{AC}name")
            if name == "code":
                out.append("```\n" + "".join(el.itertext()) + "\n```")
            elif name != "anchor":
                for ch in el:
                    block(ch, depth)
        elif tag == f"{AC}image":
            out.append("[이미지]")
        else:
            if el.text and el.text.strip():
                out.append(el.text.strip())
            for ch in el:
                block(ch, depth)

    for el in root:
        block(el)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def page_meta(cf: cd.Confluence, ct: dict, round_id: str) -> dict:
    """페이지 하나의 목록용 정보. 팀 폴더는 차수 폴더 바로 아래의 조상이다."""
    ancestors = ct.get("ancestors", [])
    ids = [a["id"] for a in ancestors]
    team = ""
    if round_id in ids:
        rest = ancestors[ids.index(round_id) + 1 :]
        team = " > ".join(a["title"] for a in rest)
    hist = ct.get("history", {})
    labels = [x["name"] for x in ct.get("metadata", {}).get("labels", {}).get("results", [])]
    return {
        "id": ct["id"],
        "title": ct["title"],
        "team": team,
        "author": hist.get("createdBy", {}).get("displayName", ""),
        "created": hist.get("createdDate", "")[:10],
        "labels": labels,
    }


def row_value(md: str, name: str) -> str:
    """가이드 표의 칸 값. 표가 세로로 놓여 `| **업무 완료 일자** | 2026-11-10 |` 로 나온다."""
    m = re.search(rf"^\|\s*(?:\*\*)?{re.escape(name)}(?:\*\*)?\s*\|\s*([^|]*?)\s*\|", md, re.M)
    return m.group(1).strip() if m else ""


def format_issues(meta: dict, md: str) -> list[str]:
    """종합에는 쓰지 않고 채팅으로만 알릴 형식 문제."""
    issues = []
    if not ROUND_RE.match(meta["title"]) or not meta["title"].endswith("공유 문서"):
        issues.append("제목 형식 밖")
    if "공유" not in meta["labels"] or f"{meta['round']}차" not in meta["labels"]:
        issues.append("라벨 빠짐")
    if not meta["done"]:
        issues.append("완료 일자 빈칸")
    if "## 결론" not in md:
        issues.append("결론 절 없음")
    return issues


def collect(cf: cd.Confluence, n: str, out: Path) -> None:
    """n차 폴더 아래 페이지를 전부 md 로 받고, 이전 차수 문서 목록을 함께 낸다.

    라벨이 아니라 폴더로 모은다. 손으로 올린 문서는 라벨이 빠진 것이 많아서다.
    """
    found = cf.round_folder(n)
    if not found:
        sys.exit(f"{n}차 폴더가 없다. confluence_doc.py --list-folders {n} 로 확인할 것.")
    round_title, round_id = found
    out.mkdir(parents=True, exist_ok=True)
    expand = "content.ancestors,content.metadata.labels,content.history"
    pages = search(cf, f"ancestor={round_id} and type=page order by created", expand)

    summary = summary_title(n)
    docs, existing = [], []
    for ct in pages:
        if ct["title"] == summary or re.fullmatch(re.escape(summary) + r" \(\d+\)", ct["title"]):
            existing.append(f"{ct['id']} {ct['title']}")
            continue
        meta = page_meta(cf, ct, round_id)
        md = storage_to_md(cf.get_storage(ct["id"]))
        meta["round"] = n
        meta["done"] = row_value(md, "업무 완료 일자")
        # 스크립트로 올린 문서는 만든 사람이 관리 계정이라, 표의 작성자 칸을 먼저 본다.
        meta["author"] = row_value(md, "작성자") or meta["author"]
        meta["links_to"] = sorted(set(re.findall(r"⟦([^⟧]+)⟧", md)))
        meta["issues"] = format_issues(meta, md)
        meta["file"] = f"{ct['id']}.md"
        head = f"# {meta['title']}\n\n폴더: {round_title} > {meta['team']}  \n"
        head += f"작성: {meta['author']} · 만든 날 {meta['created']} · 완료 {meta['done'] or '-'}\n\n"
        (out / meta["file"]).write_text(head + md, encoding="utf-8")
        docs.append(meta)

    # 이전 차수 문서 목록. 제목의 [k차] 로 차수를 가린다. 작업별 background 에서 이전 차수와의
    # 연관을 찾는 재료이고, 본문은 필요한 것만 --fetch 로 따로 받는다.
    prev = []
    for ct in search(
        cf, f"ancestor={CONFIG['docs_folder_id']} and type=page order by created", expand
    ):
        m = ROUND_RE.match(ct["title"])
        if m and int(m.group(1)) < int(n):
            meta = page_meta(cf, ct, CONFIG["docs_folder_id"])
            prev.append({k: meta[k] for k in ("id", "title", "team", "author", "created")})

    # 이 차수 문서가 이전 차수 문서를 직접 링크했는지 — 연관의 가장 확실한 근거.
    by_title = {p["title"]: p["id"] for p in prev}
    for d in docs:
        d["links_prev"] = [{"title": t, "id": by_title[t]} for t in d["links_to"] if t in by_title]

    index = {
        "round": n,
        "round_folder": {"title": round_title, "id": round_id},
        "summary_page": existing,
        "docs": docs,
        "prev_rounds": prev,
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), "utf-8")

    print(f"{round_title}  ({round_id})  문서 {len(docs)}개")
    print(f"종합 페이지: {'있음 ' + ', '.join(existing) + ' — 같은 제목으로 올리면 갱신된다' if existing else '없음 — 새로 만든다'}")
    for d in docs:
        print(f"  {d['id']}  [{d['team']}] {d['title']}  ({d['author']}, {d['created']})")
        if d["links_to"]:
            print(f"      링크: {'; '.join(d['links_to'])}")
        if d["issues"]:
            print(f"      형식: {', '.join(d['issues'])}")
    print(f"이전 차수 문서 {len(prev)}개 (제목만) — index.json 의 prev_rounds")
    print(f"저장: {out}")


def fetch(cf: cd.Confluence, ids: list[str], out: Path) -> None:
    """이전 차수 문서처럼 따로 읽을 페이지의 본문을 받는다."""
    out.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        r = cf.client.get(f"{cf.base}/rest/api/content/{pid}", params={"expand": "body.storage"})
        ct = cf._check(r)
        md = f"# {ct['title']}\n\n" + storage_to_md(ct["body"]["storage"]["value"])
        path = out / f"prev_{pid}.md"
        path.write_text(md, encoding="utf-8")
        print(f"{path}  {ct['title']}")


# ---------------------------------------------------------------- 올리기


def resolve_page_links(cf: cd.Confluence, md: str, seen: dict[str, str]) -> str:
    """`(page:ID)` 를 페이지 주소로 바꾼다. 없는 id 면 멈춘다 — 끊긴 출처 링크를 막는다."""

    def sub(m):
        pid = m.group(1)
        if pid not in seen:
            r = cf.client.get(f"{cf.base}/rest/api/content/{pid}")
            if r.status_code == 404:
                sys.exit(f"page:{pid} 가 없다. index.json 의 id 를 확인할 것.")
            seen[pid] = cf._check(r)["title"]
        return f"]({page_url(pid)})"

    return PAGE_LINK_RE.sub(sub, md)


# 상태 딱지. 본문 md 안의 `{{채택}}` 을 색깔 있는 status 매크로로 바꾼다.
STATUS_COLOUR = {
    "채택": "Green",
    "유지": "Blue",
    "보류": "Yellow",
    "폐기": "Red",
}
STATUS_RE = re.compile(r"\{\{([^{}]+)\}\}")
# decisions 는 비어도 된다 — 결과만 있고 정한 것이 없는 작업이 있다.
TASK_KEYS = ("name", "team", "stage", "people", "oneline", "background", "summary", "docs")
DECISION_KINDS = ("채택", "유지", "보류", "폐기")


def status_macro(title: str) -> str:
    return (
        '<ac:structured-macro ac:name="status" ac:schema-version="1">'
        f'<ac:parameter ac:name="colour">{STATUS_COLOUR[title]}</ac:parameter>'
        f'<ac:parameter ac:name="title">{cd.esc(title)}</ac:parameter></ac:structured-macro>'
    )


def check_statuses(md: str) -> None:
    bad = sorted({t for t in STATUS_RE.findall(md) if t not in STATUS_COLOUR})
    if bad:
        sys.exit(f"없는 상태 딱지: {', '.join(bad)}  (쓸 수 있는 것: {', '.join(STATUS_COLOUR)})")


def macro(name: str, inner: str, title: str = "") -> str:
    """본문을 품는 매크로 — info(파란 상자), expand(접기)."""
    param = f'<ac:parameter ac:name="title">{cd.esc(title)}</ac:parameter>' if title else ""
    return (
        f'<ac:structured-macro ac:name="{name}" ac:schema-version="1">{param}'
        f"<ac:rich-text-body>{inner}</ac:rich-text-body></ac:structured-macro>"
    )


def short_title(title: str) -> str:
    """`[8차][prefix14 라벨 개편] 공유 문서` → `prefix14 라벨 개편`."""
    m = re.match(r"^\s*\[\d+차\]\[(.*)\]\s*\S*\s*문서\s*$", title)
    return m.group(1) if m else title


def check_task(i: int, t: dict) -> None:
    missing = [k for k in TASK_KEYS if not t.get(k)]
    if missing:
        sys.exit(f"작업 {i} ({t.get('name', '?')}): 빈 항목 {', '.join(missing)}")
    for dec in t.get("decisions") or []:
        if dec.get("kind") not in DECISION_KINDS:
            sys.exit(f"작업 {i}: 결정 종류 '{dec.get('kind')}' 는 없다 ({', '.join(DECISION_KINDS)})")
        if not dec.get("text") or not dec.get("page"):
            sys.exit(f"작업 {i}: 결정마다 text 와 page 가 필요하다")


def task_md(i: int, t: dict, titles: dict[str, str]) -> dict[str, str]:
    """작업 블록 하나를 부분별 md 로. 본문과 미리보기가 같은 글을 쓴다."""
    docs = " · ".join(f"[{short_title(titles[p])}](page:{p})" for p in t["docs"])
    decisions = "\n".join(
        f"- {{{{{dec['kind']}}}}} [{dec['text']}](page:{dec['page']})"
        + (f"\n    {dec['why']}" if dec.get("why") else "")
        for dec in t.get("decisions") or []
    )
    return {
        "head": f"# {i}. {t['name']} · {t['team']}",
        "background": t["background"],
        "meta": f"담당 {t['people']} · 문서 {len(t['docs'])}개",
        "summary": t["summary"],
        "notice": t.get("notice") or "",
        "decisions": decisions,
        "numbers": t.get("numbers") or "",
        "docs": f"문서: {docs}",
    }


def build(cf: cd.Confluence, d: dict) -> tuple[str, str, dict[str, str]]:
    """(storage 본문, 미리보기 md, 링크한 페이지 {id: 제목}).

    페이지는 작업 표와 작업마다 블록 하나로 된다. 블록 안 순서:
    지금까지(이전 차수까지의 사정, 접기) → 이번 차수(알아낸 것) → 다른 팀이 알아둘 것(파란 상자)
    → 결정(상태 딱지) → 핵심 수치(접기) → 문서 링크.
    """
    tasks = d.get("tasks") or []
    if not tasks:
        sys.exit("tasks 가 비어 있다.")
    for i, t in enumerate(tasks, 1):
        check_task(i, t)

    seen: dict[str, str] = {}
    # 문서 링크 글에 제목이 필요해서, 블록 md 를 만들기 전에 id 를 먼저 확인해 둔다.
    resolve_page_links(cf, "".join(f"](page:{p})" for t in tasks for p in t["docs"]), seen)

    n = str(d["round"])
    scope = f"{n}차 폴더의 공유 문서 {d.get('doc_count')}개를"
    if d.get("part"):
        scope = f"{n}차 폴더의 공유 문서 중 앞 종합({summary_title(n, d.get('prev_part'))})에 없던 {d.get('doc_count')}개를"
    stamp = f"{scope} 작업별로 종합했다. {date.today().isoformat()} 갱신."
    table = "| 작업 | 팀 | 파이프라인 위치 | 알아낸 것 |\n|---|---|---|---|\n" + "\n".join(
        f"| [{t['name']}](#{i}) | {t['team']} | {t['stage']} | {t['oneline']} |"
        for i, t in enumerate(tasks, 1)
    )

    def render(md: str, base: int = 1) -> str:
        check_statuses(md)
        out = cd.markdown(resolve_page_links(cf, md, seen), base)
        return STATUS_RE.sub(lambda m: status_macro(m.group(1)), out)

    def pv(md: str) -> str:
        """미리보기용 md. 상태 딱지는 `[채택]`, 문서 링크는 주소로."""
        md = re.sub(r"\]\(page:(\d+)\)", lambda m: f"]({page_url(m.group(1))})", md)
        md = re.sub(r"\]\(#(\d+)\)", lambda m: f"](#{m.group(1)})", md)
        md = STATUS_RE.sub(lambda m: f"`[{m.group(1)}]`", md)
        return re.sub(r"(?m)^(\s*(?:[-*+]|\d+[.)])\s.*\S)\n(\s+\S)", r"\1  \n\2", md)

    body = [f"<p>{cd.esc(stamp)}</p>", "<h2>작업 한눈에</h2>", render(table)]
    preview = [f"# {summary_title(n, d.get('part'))}", "", stamp, "", "## 작업 한눈에", "", pv(table)]
    for i, t in enumerate(tasks, 1):
        p = task_md(i, t, seen)
        body += [render(p["head"]), render(p["meta"])]
        body += [macro("expand", render(p["background"]), "지금까지"), "<h3>이번 차수</h3>", render(p["summary"])]
        preview += ["", f'<a id="{i}"></a>', "", "#" + p["head"], "", pv(p["meta"])]
        preview += ["", "<details><summary>지금까지</summary>", "", pv(p["background"]), "", "</details>"]
        preview += ["", "### 이번 차수", "", pv(p["summary"])]
        if p["notice"]:
            body.append(macro("info", "<p><strong>다른 팀이 알아둘 것</strong></p>" + render(p["notice"])))
            preview += ["", "> **다른 팀이 알아둘 것**  ", "> " + pv(p["notice"]).replace("\n", "\n> ")]
        if p["decisions"]:
            body += ["<h3>결정</h3>", render(p["decisions"])]
            preview += ["", "### 결정", "", pv(p["decisions"])]
        for key, label in (("numbers", "핵심 수치"),):
            if p[key]:
                body.append(macro("expand", render(p[key]), label))
                preview += ["", f"<details><summary>{label}</summary>", "", pv(p[key]), "", "</details>"]
        body.append(render(p["docs"]))
        preview += ["", pv(p["docs"])]
    cd.check_links()
    xhtml = cd.restore_code_bodies("".join(body))
    # 렌더가 끝난 본문을 한 번 파싱해 본다. 깨진 XHTML 을 올려 페이지가 망가지는 것을 막는다.
    cd.parse_storage(re.sub(r"<!\[CDATA\[.*?\]\]>", "", xhtml, flags=re.S))
    return xhtml, "\n".join(preview) + "\n", seen


# ---------------------------------------------------------------- 디스코드


# 디스코드에는 종합 카드 한 장만 채널에 올리고, 작업 카드는 버튼으로 본다. 카드 아래 메뉴에서
# 작업을 고르면 누른 사람에게만 보이는 답장으로 그 작업 카드가 뜨고, 그 안의 이전·다음 버튼으로
# 넘겨 본다. 버튼 누름은 discord_bot.py 가 받는다(systemd 사용자 서비스로 상시 실행).
#
# 올릴 때 종합 JSON 을 SUMMARY_STORE 에 저장해 두고, 봇은 그 파일로 카드를 만든다. 봇이
# Confluence 를 부르지 않아도 되고, 페이지를 다시 올리면 저장본도 바뀌어 예전 메시지의
# 버튼도 새 내용을 보여 준다.
DISCORD_API = "https://discord.com/api/v10"
DISCORD_UA = "DiscordBot (https://github.com/STiTy-team, 1)"
SUMMARY_STORE = Path.home() / ".local/share/stity-confluence/summaries"
DISCORD_MARK = {
    "채택": "🟢",
    "유지": "🔵",
    "보류": "🟡",
    "폐기": "🔴",
}
HEAD_COLOUR = 0x0052CC  # 종합 카드 색. Confluence 파란색.


def env_value(name: str) -> str:
    """.env 의 값 하나. 환경변수가 있으면 그쪽을 쓴다. 값은 출력하지 않는다."""
    if os.environ.get(name):
        return os.environ[name]
    envfile = cd.ROOT / ".env"
    if envfile.exists():
        for line in envfile.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def discord_text(md: str) -> str:
    """종합 md 를 디스코드 글로. 문서 링크는 주소로, 상태 딱지는 표시 + 이름으로."""
    md = PAGE_LINK_RE.sub(lambda m: f"]({page_url(m.group(1))})", md)
    return STATUS_RE.sub(lambda m: f"{DISCORD_MARK[m.group(1)]} {m.group(1)}", md)


def field(name: str, value: str, inline: bool = False) -> dict:
    if len(value) > 1024:
        sys.exit(f"카드 칸 '{name}' 이 1,024자를 넘는다 ({len(value)}자). 글을 줄일 것.")
    return {"name": name, "value": value, "inline": inline}


DIVIDER = "━━━━━━━━━━━━━━━━"


def divider() -> dict:
    """칸 사이 구분선. 이름이 빈 칸(폭 없는 공백)에 선 하나만 둔다."""
    return {"name": "\u200b", "value": DIVIDER, "inline": False}


def head_embed(s: dict) -> dict:
    """채널에 올라가는 종합 카드. 작업 목록만 담는다."""
    n = s["round"]
    index = "\n".join(
        # `1.` 로 시작하면 디스코드가 번호 목록으로 그리면서 괄호 안의 팀을 다음 줄로 떨어뜨린다.
        # 마침표를 이스케이프해 보통 글 한 줄로 둔다.
        f"{i}\\. **{t['name']}** ({t['team']})"
        for i, t in enumerate(s["tasks"], 1)
    )
    return {
        "title": f"📋 {summary_title(n, s.get('part'))}",
        "url": page_url(s["page_id"]),
        "description": f"{n}차 공유 문서 {'중 앞 종합에 없던 ' if s.get('part') else ''}{s.get('doc_count')}개를 작업 {len(s['tasks'])}개로 묶었다. "
        "아래 메뉴에서 작업을 고르면 상세 카드가 나에게만 보인다.\n\n" + index,
        "color": HEAD_COLOUR,
        "footer": {"text": f"{s['updated']} 갱신"},
    }


def task_embed(s: dict, i: int) -> dict:
    """작업 i(1부터) 의 상세 카드.

    위 작은 줄(author)에 팀·파이프라인 위치, 제목은 작업 이름(페이지 링크), 본문은 알아낸 것을
    인용문으로, 그 아래 칸으로 결정·다른 팀이 알아둘 것·문서. 항목 사이에는 구분선을 둔다.
    """
    t = s["tasks"][i - 1]
    fields = []
    if t.get("decisions"):
        fields.append(
            field(
                "결정",
                "\n".join(f"{DISCORD_MARK[x['kind']]} **{x['kind']}** · {x['text']}" for x in t["decisions"]),
            )
        )
    if t.get("notice"):
        fields.append(field("⚠️ 다른 팀이 알아둘 것", discord_text(t["notice"])))
    docs = "\n".join(f"· [{short_title(s['titles'][p])}]({page_url(p)})" for p in t["docs"])
    fields.append(field("📄 문서", docs))
    fields = [part for f in fields for part in (divider(), f)]
    return {
        "author": {"name": f"{t['team']} · {t['stage']}"},
        "title": f"{i}. {t['name']}",
        "url": f"{page_url(s['page_id'])}#{cd.anchor_id(str(i))}",
        "description": "> " + discord_text(t["oneline"]).replace("\n", "\n> "),
        "color": HEAD_COLOUR,
        "fields": fields,
        "footer": {"text": f"{summary_title(s['round'], s.get('part'))} · {i}/{len(s['tasks'])}"},
    }


def pick_menu(s: dict, current: int = 0) -> dict:
    """작업 고르기 메뉴. custom_id 의 차수로 봇이 어느 저장본을 읽을지 안다."""
    return {
        "type": 1,
        "components": [
            {
                "type": 3,
                "custom_id": f"sum:{store_key(s)}:pick",
                "placeholder": "작업 고르기",
                "options": [
                    {
                        "label": f"{i}. {t['name']}"[:100],
                        "description": f"{t['team']} · {t['stage']}"[:100],
                        "value": str(i),
                        "default": i == current,
                    }
                    for i, t in enumerate(s["tasks"], 1)
                ],
            }
        ],
    }


def head_components(s: dict) -> list[dict]:
    """종합 카드 아래 — 고르기 메뉴. 페이지 링크는 카드 제목에 걸려 있다."""
    return [pick_menu(s)]


def task_components(s: dict, i: int) -> list[dict]:
    """상세 카드 아래 — 이전·다음 버튼과 고르기 메뉴. 처음·끝에서는 버튼을 끈다."""
    n, last = store_key(s), len(s["tasks"])
    nav = [
        {"type": 2, "style": 2, "label": "이전", "emoji": {"name": "◀️"},
         "custom_id": f"sum:{n}:go:{max(i - 1, 1)}", "disabled": i == 1},
        {"type": 2, "style": 2, "label": f"{i} / {last}", "custom_id": f"sum:{n}:noop", "disabled": True},
        {"type": 2, "style": 2, "label": "다음", "emoji": {"name": "▶️"},
         "custom_id": f"sum:{n}:go:{min(i + 1, last)}", "disabled": i == last},
    ]
    return [{"type": 1, "components": nav}, pick_menu(s, i)]


def store_path(n: str) -> Path:
    return SUMMARY_STORE / f"{n}.json"


def load_store(n: str) -> dict | None:
    p = store_path(n)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def discord_store(cf: cd.Confluence, d: dict, page_id: str) -> dict:
    """봇이 읽을 저장본을 만든다. 문서 제목을 미리 받아 둔다."""
    titles: dict[str, str] = {}
    resolve_page_links(cf, "".join(f"](page:{p})" for t in d["tasks"] for p in t["docs"]), titles)
    s = {**d, "round": str(d["round"]), "page_id": page_id, "titles": titles,
         "updated": date.today().isoformat()}
    for i in range(1, len(s["tasks"]) + 1):
        task_embed(s, i)  # 칸 길이 한도를 올리기 전에 미리 확인한다
    return s


class Discord:
    """봇 토큰으로 부르는 디스코드 REST. 메시지를 올리는 데는 상시 연결이 필요 없다."""

    def __init__(self):
        token = env_value("DISCORD_BOT_TOKEN")
        if not token:
            sys.exit("DISCORD_BOT_TOKEN 이 .env 에 없다.")
        self.client = httpx.Client(
            base_url=DISCORD_API,
            headers={"Authorization": f"Bot {token}", "User-Agent": DISCORD_UA},
            timeout=15,
        )

    def call(self, method: str, path: str, **kw) -> dict:
        r = self.client.request(method, path, **kw)
        if r.status_code >= 400:
            sys.exit(f"디스코드 API 실패 {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else {}

    def named_channel(self, name: str) -> tuple[str, str]:
        """이름에 `name` 이 들어간 글 채널 하나. 차수 채널 말고 다른 곳(잡담 등)에 보낼 때."""
        guild = env_value("DISCORD_GUILD_ID")
        if not guild:
            sys.exit("DISCORD_GUILD_ID 가 .env 에 없다.")
        hits = [(c["id"], c["name"]) for c in self.call("GET", f"/guilds/{guild}/channels")
                if c["type"] == 0 and name in c["name"]]
        if len(hits) != 1:
            sys.exit(f"'{name}' 채널이 하나가 아니다: {hits or '없음'}")
        return hits[0]

    def round_channel(self, n: str) -> tuple[str, str]:
        """서버에서 이름이 `<n>차` 로 시작하는 글 채널. '3차-4차업무' 처럼 묶인 채널도 찾는다."""
        guild = env_value("DISCORD_GUILD_ID")
        if not guild:
            sys.exit("DISCORD_GUILD_ID 가 .env 에 없다.")
        hits = []
        for c in self.call("GET", f"/guilds/{guild}/channels"):
            if c["type"] != 0:
                continue
            nums = re.findall(r"(\d+)차", c["name"])
            if n in nums:
                hits.append((c["id"], c["name"]))
        if len(hits) != 1:
            sys.exit(f"{n}차 채널이 하나가 아니다: {hits or '없음'}")
        return hits[0]


def discord_post(s: dict, dry_run: bool, channel: str | None = None) -> None:
    dc = Discord()
    cid, cname = dc.named_channel(channel) if channel else dc.round_channel(s["round"])
    print(f"채널  : #{cname} ({cid})")
    head = head_embed(s)
    print(f"종합 카드: {head['title']}")
    for line in head["description"].split("\n"):
        print(f"  {line}")
    for i in range(1, len(s["tasks"]) + 1):
        e = task_embed(s, i)
        print(f"상세 카드 {i}: {e['title']}  ({sum(len(f['value']) for f in e['fields']) + len(e['description'])}자)")
    if dry_run:
        print("(미리보기만. 보내지 않았다)")
        return
    SUMMARY_STORE.mkdir(parents=True, exist_ok=True)
    store_path(store_key(s)).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    msg = dc.call(
        "POST",
        f"/channels/{cid}/messages",
        json={"embeds": [head], "components": head_components(s), "allowed_mentions": {"parse": []}},
    )
    print(f"디스코드: 보냄  https://discord.com/channels/{env_value('DISCORD_GUILD_ID')}/{cid}/{msg['id']}")
    print(f"저장본  : {store_path(store_key(s))}")


def main() -> None:
    ap = argparse.ArgumentParser(description="n차 업무 공유 문서를 종합 페이지 하나로 만든다.")
    ap.add_argument("--collect", metavar="N", help="N차 폴더의 문서를 --out 에 md 로 받는다")
    ap.add_argument("--fetch", nargs="+", metavar="ID", help="이 페이지들의 본문을 --out 에 받는다")
    ap.add_argument("--out", help="--collect/--fetch 결과를 둘 폴더")
    ap.add_argument("--json", help="종합 내용을 담은 JSON")
    ap.add_argument("--dry-run", action="store_true", help="올리지 않고 미리보기만 쓴다")
    ap.add_argument(
        "--discord",
        action="store_true",
        help="올라가 있는 종합 페이지를 차수 채널에 종합 카드로 보낸다(작업 카드는 버튼으로). --dry-run 이면 미리보기만",
    )
    ap.add_argument("--channel", help="--discord 를 차수 채널 대신 이름에 이 말이 든 채널로 보낸다 (예: 잡담)")
    args = ap.parse_args()

    cf = cd.Confluence(*cd.load_env())

    if args.collect or args.fetch:
        if not args.out:
            sys.exit("--out 이 필요하다.")
        if args.collect:
            collect(cf, args.collect.strip(), Path(args.out))
        else:
            fetch(cf, args.fetch, Path(args.out))
        return

    if not args.json:
        sys.exit("--collect, --fetch, --json 중 하나가 필요하다.")

    d = json.loads(Path(args.json).read_text(encoding="utf-8"))
    if not d.get("round"):
        sys.exit("필수 항목 누락: round")
    n = str(d["round"])
    found = cf.round_folder(n)
    if not found:
        sys.exit(f"{n}차 폴더가 없다.")
    round_title, round_id = found
    title = summary_title(n, d.get("part"))
    labels = [KIND, f"{n}차"]

    existing = cf.find_page(title)
    if args.discord:
        # 페이지를 올린 뒤에 보낸다. 링크가 가리킬 페이지가 먼저 있어야 한다.
        if not existing:
            sys.exit(f"'{title}' 이 아직 없다. 먼저 --json 으로 올릴 것.")
        discord_post(discord_store(cf, d, existing), args.dry_run, args.channel)
        return

    body, preview, seen = build(cf, d)

    if args.dry_run:
        md_path = Path(args.json).with_suffix(".preview.md")
        md_path.write_text(html.unescape(preview), encoding="utf-8")
        print(f"제목  : {title}")
        print(f"위치  : {round_title} ({round_id}) 바로 아래")
        print(f"동작  : {'갱신 ' + existing if existing else '새로 만든다'}")
        print(f"라벨  : {', '.join(labels)}")
        print(f"본문  : {len(body)}자, 출처 링크 {len(seen)}개 모두 있음")
        for pid, t in sorted(seen.items()):
            print(f"         {pid}  {t}")
        print(f"미리보기: {md_path}")
        return

    if existing:
        page = cf.update_page(existing, title, body)
        cf.add_labels(existing, labels)
        print(f"갱신됨: {title}  (버전 {page['version']['number']})")
        print(f"주소  : {page_url(existing)}")
        return
    page = cf.create_page(round_id, title, body)
    cf.add_labels(page["id"], labels)
    print(f"만들어짐: {title}")
    print(f"주소    : {CONFIG['base_url'] + page['_links']['webui']}")


if __name__ == "__main__":
    main()
