"""최신 논문 리뷰용 원문을 받아 정리한다.

사용자가 지정한 논문(arXiv 주소·ID, OpenReview 주소, PDF 주소, 로컬 PDF 파일)을 받아서
블로그 저장소 밖 ../papers/<key>/ 폴더에 아래 파일을 만든다.

    paper.pdf   원문 PDF
    paper.txt   pdftotext로 뽑은 본문 텍스트 (수치는 반드시 PDF와 대조해서 쓴다)
    src/        arXiv LaTeX 소스 (arXiv 논문이고 소스가 공개된 경우만)
    meta.json   제목·저자·공개일·버전·추천 slug 등 메타데이터

사용법:
    .venv/bin/python tools/fetch_paper.py https://arxiv.org/abs/2401.12345
    .venv/bin/python tools/fetch_paper.py 2401.12345v2
    .venv/bin/python tools/fetch_paper.py https://openreview.net/forum?id=XXXX
    .venv/bin/python tools/fetch_paper.py https://example.org/paper.pdf
    .venv/bin/python tools/fetch_paper.py ~/Downloads/paper.pdf
옵션:
    --out-root DIR   저장 위치를 바꾼다 (기본: 저장소 상위 폴더의 papers/)
    --force          이미 받은 폴더가 있어도 다시 받는다

표준 라이브러리와 poppler(pdftotext, pdfinfo)만 쓴다. 받은 파일은 읽기만 하고 실행하지 않는다.
"""

import argparse
import datetime as dt
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO.parent / "papers"
UA = {"User-Agent": "paper-fetch/1.0 (personal blog tooling)"}
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

ARXIV_NEW = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(v\d+)?(?![\d])")
ARXIV_OLD = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?")
STOP = set("a an the of for and or to in on with via from by is are towards toward using at as".split())


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def is_pdf(data):
    return data[:5] == b"%PDF-"


def slugify(title):
    """제목에서 글 주소(slug) 후보를 만든다. "Mamba: Linear-Time ..."처럼 콜론 앞이 짧은 이름이면 그것을 쓴다."""
    head = title.split(":")[0].strip()
    if ":" in title and 1 <= len(head.split()) <= 3:
        words = re.findall(r"[a-z0-9]+", head.lower())
    else:
        words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in STOP][:4]
    return "-".join(words) or "paper"


def classify(src):
    p = Path(src).expanduser()
    if p.exists():
        return "local", str(p.resolve())
    m = re.search(r"openreview\.net/(?:forum|pdf)\?(?:.*&)?id=([\w\-]+)", src)
    if m:
        return "openreview", m.group(1)
    if "arxiv.org" in src or not src.startswith("http"):
        m = ARXIV_NEW.search(src) or ARXIV_OLD.search(src)
        if m:
            return "arxiv", (m.group(1), m.group(2) or "")
    if src.startswith("http"):
        return "url", src
    sys.exit(f"입력을 해석하지 못했어요: {src}\n  arXiv 주소·ID, OpenReview 주소, PDF 주소, 로컬 PDF 경로 중 하나를 주세요.")


def arxiv_meta(aid, ver):
    data, _ = get(f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(aid + ver)}")
    e = ET.fromstring(data).find("a:entry", ATOM)
    if e is None or e.find("a:title", ATOM) is None:
        sys.exit(f"arXiv에서 {aid}{ver}를 찾지 못했어요. ID를 다시 확인해 주세요.")
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
    full = e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]  # 예: 2401.12345v2 (지정 안 하면 최신 버전)
    m = re.search(r"(v\d+)$", full)
    prim = e.find("arxiv:primary_category", ATOM)
    return {
        "title": norm(e.findtext("a:title", "", ATOM)),
        "authors": [norm(a.findtext("a:name", "", ATOM)) for a in e.findall("a:author", ATOM)],
        "abstract": norm(e.findtext("a:summary", "", ATOM)),
        "published": e.findtext("a:published", "", ATOM)[:10],
        "updated": e.findtext("a:updated", "", ATOM)[:10],
        "arxiv_id": aid,
        "version": m.group(1) if m else ver,
        "primary_category": prim.get("term") if prim is not None else "",
        "comment": norm(e.findtext("arxiv:comment", "", ATOM)),
        "journal_ref": norm(e.findtext("arxiv:journal_ref", "", ATOM)),
        "abs_url": f"https://arxiv.org/abs/{aid}{m.group(1) if m else ver}",
    }


def save_latex(raw, dest):
    """arXiv e-print는 tar.gz, 단일 .tex의 gzip, 또는 PDF(소스 비공개) 중 하나다."""
    if is_pdf(raw):
        return False
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            dest.mkdir(parents=True, exist_ok=True)
            tf.extractall(dest, filter="data")  # 경로 탈출·링크·장치 파일을 막는 안전 모드
        return True
    except tarfile.ReadError:
        pass
    try:
        text = gzip.decompress(raw)
    except OSError:
        text = raw
    if b"\\documentclass" in text or b"\\begin{document}" in text:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "main.tex").write_bytes(text)
        return True
    return False


def main_tex(src):
    for f in sorted(src.rglob("*.tex")):
        if "\\documentclass" in f.read_text(errors="ignore"):
            return str(f.relative_to(src))
    return ""


def pdf_info(pdf):
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    info = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in info.items()}


def first_lines(txt, n=6):
    lines = [ln.strip() for ln in txt.read_text(errors="ignore").splitlines() if ln.strip()]
    return lines[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="arXiv 주소·ID, OpenReview 주소, PDF 주소, 또는 로컬 PDF 경로")
    ap.add_argument("--out-root", default=str(DEFAULT_ROOT))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    kind, ref = classify(args.source)
    meta = {"source_input": args.source, "kind": kind}

    if kind == "arxiv":
        aid, ver = ref
        meta.update(arxiv_meta(aid, ver))
        key = aid.replace("/", "_")
    elif kind == "openreview":
        key = f"openreview-{ref}"
        meta.update({"openreview_id": ref, "abs_url": f"https://openreview.net/forum?id={ref}"})
    elif kind == "url":
        key = None  # 폴더 이름은 PDF에서 제목을 읽은 뒤 정한다
        meta["abs_url"] = ref
    else:
        key = None

    root = Path(args.out_root).expanduser().resolve()
    out = root / (key or f"_incoming-{int(time.time())}")
    if key and (out / "meta.json").exists() and not args.force:
        print(f"이미 받은 논문이에요: {out}  (다시 받으려면 --force)")
        print(json.dumps(json.loads((out / "meta.json").read_text()), ensure_ascii=False, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / "paper.pdf"

    if kind == "local":
        shutil.copyfile(ref, pdf)
    else:
        if kind == "arxiv":
            pdf_url = f"https://arxiv.org/pdf/{meta['arxiv_id']}{meta['version']}"
        elif kind == "openreview":
            pdf_url = f"https://openreview.net/pdf?id={ref}"
        else:
            pdf_url = ref
        try:
            data, ctype = get(pdf_url, timeout=120)
        except urllib.error.URLError as e:
            if not any(out.iterdir()):
                out.rmdir()
            hint = ("OpenReview는 자동 다운로드를 막아 두는 경우가 많아요. " if kind == "openreview" else "")
            sys.exit(f"PDF를 받지 못했어요 ({e}): {pdf_url}\n  {hint}브라우저로 PDF를 저장한 뒤 그 파일 경로를 주세요.")
        if not is_pdf(data):
            if not any(out.iterdir()):
                out.rmdir()  # 빈 폴더를 남기지 않는다
            sys.exit(f"PDF가 아닌 응답을 받았어요 ({ctype}): {pdf_url}\n  논문 PDF로 바로 이어지는 주소를 주세요.")
        pdf.write_bytes(data)
        meta["pdf_url"] = pdf_url
    if not is_pdf(pdf.read_bytes()[:5]):
        sys.exit(f"PDF 파일이 아니에요: {ref}")

    meta["has_latex"] = False
    if kind == "arxiv":
        time.sleep(3)  # arXiv 이용 규칙: 연속 요청 사이에 3초 쉰다
        try:
            raw, _ = get(f"https://arxiv.org/e-print/{meta['arxiv_id']}{meta['version']}", timeout=120)
            if save_latex(raw, out / "src"):
                meta["has_latex"] = True
                meta["main_tex"] = main_tex(out / "src")
        except Exception as e:  # 소스가 없거나 받기 실패해도 PDF만으로 진행할 수 있다
            meta["latex_error"] = str(e)

    txt = out / "paper.txt"
    subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), str(txt)], check=True)
    info = pdf_info(pdf)
    meta["pages"] = int(info.get("Pages", "0") or 0)
    if "title" not in meta:  # arXiv가 아니면 PDF 정보나 첫 줄에서 제목 후보를 뽑는다 (반드시 사람이 확인)
        meta["title"] = info.get("Title", "") or " ".join(first_lines(txt, 2))
        meta["title_needs_check"] = True
        meta["first_lines"] = first_lines(txt)
    meta["suggested_slug"] = slugify(meta["title"])
    meta["fetched_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if key is None:  # arXiv가 아닌 논문은 제목에서 만든 slug를 폴더 이름으로 쓴다
        final = root / meta["suggested_slug"]
        if final.exists():
            if not args.force:
                shutil.rmtree(out)
                print(f"이미 받은 논문이에요: {final}  (다시 받으려면 --force)")
                return
            shutil.rmtree(final)
        out = out.rename(final)
        pdf, txt = out / "paper.pdf", out / "paper.txt"
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    print(f"저장 위치: {out}")
    print(f"제목: {meta['title']}{'  (확인 필요)' if meta.get('title_needs_check') else ''}")
    if meta.get("authors"):
        a = meta["authors"]
        print(f"저자: {', '.join(a[:3])}{' 외 %d명' % (len(a) - 3) if len(a) > 3 else ''}")
    if meta.get("published"):
        print(f"공개일: {meta['published']} (최종 수정 {meta['updated']}, 버전 {meta['version']})")
    print(f"쪽수: {meta['pages']}   LaTeX 소스: {'있음 (' + meta.get('main_tex', '') + ')' if meta['has_latex'] else '없음'}")
    print(f"추천 slug: {meta['suggested_slug']}")


if __name__ == "__main__":
    main()
