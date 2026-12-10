# Generated with Claude (Opus 5.5), Dec 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Check every \\bibitem of a LaTeX paper against public bibliographic records.

For each reference it parses "Authors. Year. Title. Venue ..." and
  * searches OpenAlex by title and keeps the best-matching published record (DBLP blocks scripts),
  * if the entry gives an arXiv ID, fetches that ID from the arXiv API,
then compares title, year, author surnames, venue and page range. It also checks that every
\\cite key has a \\bibitem and every \\bibitem is cited.

Usage: python paper/check_citations.py [paper/paper_part3.tex]
"""
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = {"User-Agent": "citation-check/1.0 (course project script)"}
ACCENTS = {r"\'": "\u0301", r"\`": "\u0300", r'\"': "\u0308", r"\^": "\u0302", r"\~": "\u0303"}


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except Exception as e:  # rate limits / transient errors
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def detex(s: str) -> str:
    for k, v in ACCENTS.items():
        s = re.sub(re.escape(k) + r"\{?([A-Za-z])\}?", lambda m: m.group(1) + v, s)
    s = re.sub(r"\\(emph|textit|textbf)\{([^}]*)\}", r"\2", s)
    s = s.replace("~", " ").replace("\\ ", " ").replace("--", "-").replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    return unicodedata.normalize("NFC", s)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).strip()


def surnames(authors: str) -> list:
    authors = re.sub(r"\bet al\b\.?", "", authors)
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", authors)
    return [norm(p).split()[-1] for p in parts if norm(p)]


def parse_bib(tex: str):
    items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex, re.S)
    out = []
    for key, body in items:
        body = detex(" ".join(body.split()))
        m = re.match(r"^(.*?)\.\s+((?:19|20)\d{2})\.\s+(.*?\.)\s+(.*)$", body)
        if not m:
            out.append({"key": key, "raw": body, "error": "could not parse"})
            continue
        title = m.group(3).rstrip(".")
        rest = m.group(4)
        arxiv = re.search(r"arXiv:(\d{4}\.\d{4,5})", rest)
        pages = re.search(r"(\d+)\s*-+\s*(\d+)", rest)
        out.append({"key": key, "authors": m.group(1), "year": int(m.group(2)), "title": title, "venue": rest,
                    "arxiv": arxiv.group(1) if arxiv else None,
                    "pages": f"{pages.group(1)}-{pages.group(2)}" if pages else None})
    return out


VENUE_ALIASES = {
    "emnlp": "empirical methods in natural language processing",
    "acl": "association for computational linguistics",
    "sigir": "research and development in information retrieval",
    "cikm": "information and knowledge management",
    "findings": "findings",
    "foundations and trends": "foundations and trends",
}


def openalex(title: str):
    q = urllib.parse.quote(title.replace(":", " ").replace("?", " "))
    data = json.loads(get(f"https://api.openalex.org/works?search={q}&per-page=10"))
    recs = []
    for w in data.get("results", []):
        venues = [((loc.get("source") or {}).get("display_name") or "") for loc in w.get("locations") or []]
        b = w.get("biblio") or {}
        pages = f"{b['first_page']}-{b['last_page']}" if b.get("first_page") and b.get("last_page") else None
        recs.append({"title": (w.get("title") or "").rstrip("."), "year": w.get("publication_year") or 0,
                     "venues": [v for v in venues if v], "pages": pages, "doi": w.get("doi"),
                     "authors": [a["author"]["display_name"] for a in w.get("authorships") or []]})
    return recs


def venue_match(cited_venue: str, rec_venues: list) -> bool:
    cv = norm(cited_venue)
    names = " | ".join(norm(v) for v in rec_venues)
    for abbr, full in VENUE_ALIASES.items():
        if re.search(r"\b" + abbr + r"\b", cv) and (full in names or abbr in names):
            return True
    return any(norm(v) and (norm(v) in cv or cv[:30] in norm(v)) for v in rec_venues)


def arxiv(aid: str):
    root = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={aid}"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = root.find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return None
    return {"title": " ".join(e.find("a:title", ns).text.split()),
            "year": int(e.find("a:published", ns).text[:4]),
            "authors": [x.find("a:name", ns).text for x in e.findall("a:author", ns)]}


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def check(ref) -> list:
    problems, notes = [], []
    warnings = notes  # page disagreements between databases are reported, not counted as failures
    cited = surnames(ref["authors"])
    group_author = "team" in norm(ref["authors"])

    def author_ok(rec_authors):
        rec = [norm(a).replace(" ", "") for a in rec_authors if norm(a)]  # "Al-Rfou" vs "Al‐Rfou"
        missing = [s for s in cited if not any(r.endswith(s) for r in rec)]
        return missing

    if ref["arxiv"]:
        ax = arxiv(ref["arxiv"])
        if ax is None:
            problems.append(f"arXiv:{ref['arxiv']} not found")
        else:
            s = sim(ref["title"], ax["title"])
            notes.append(f"arXiv:{ref['arxiv']} = \"{ax['title']}\" ({ax['year']}, {len(ax['authors'])} authors, "
                         f"first: {ax['authors'][0]})")
            if s < 0.9:
                problems.append(f"title differs from arXiv record (similarity {s:.2f})")
            if ax["year"] != ref["year"]:
                problems.append(f"year {ref['year']} but arXiv record is {ax['year']}")
            if not group_author:
                missing = author_ok(ax["authors"])
                if missing:
                    problems.append(f"authors not on the arXiv record: {missing}")
                elif not norm(ax["authors"][0]).replace(" ", "").endswith(cited[0]):
                    problems.append("first author differs from the arXiv record")

    recs = [r for r in openalex(ref["title"]) if sim(ref["title"], r["title"]) >= 0.9]
    if not recs:
        (notes if ref["arxiv"] else problems).append("no OpenAlex record with this title")
        return problems, notes
    published = [r for r in recs if any("arxiv" not in norm(v) for v in r["venues"])]
    vm = [r for r in published if venue_match(ref["venue"], r["venues"])]
    best = (vm or published or recs)[0]
    shown = [v for v in best["venues"] if "arxiv" not in norm(v)][:1] or best["venues"][:1] or ["?"]
    notes.append(f"OpenAlex: \"{best['title']}\", {shown[0]} {best['year']}"
                 + (f", pp. {best['pages']}" if best["pages"] else "") + (f", {best['doi']}" if best["doi"] else ""))
    if best["year"] != ref["year"] and not ref["arxiv"]:
        problems.append(f"year {ref['year']} but OpenAlex says {best['year']}")
    if not group_author and best["authors"]:
        missing = author_ok(best["authors"])
        if missing:
            problems.append(f"authors not on the OpenAlex record: {missing}")
        elif "et al" not in ref["authors"] and len(cited) != len(best["authors"]):
            problems.append(f"cites {len(cited)} authors, OpenAlex lists {len(best['authors'])}")
    if not ref["arxiv"] or not ref["venue"].lower().startswith("arxiv"):
        if not ref["venue"].lower().startswith("arxiv") and not vm:
            problems.append(f"venue \"{ref['venue']}\" not among OpenAlex venues {[v for v in best['venues']][:3]}")
    if ref["pages"] and best["pages"] and ref["pages"] != best["pages"]:
        warnings.append("WARNING: " + f"pages {ref['pages']} but OpenAlex/Crossref say {best['pages']}: check the publisher's record")
    return problems, notes


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("paper_part3.tex"))
    tex = path.read_text(encoding="utf-8")
    refs = parse_bib(tex)
    cited = {k.strip() for g in re.findall(r"\\cite[tp]?\{([^}]*)\}", tex) for k in g.split(",")}
    keys = {r["key"] for r in refs}
    bad = 0
    for k in sorted(cited - keys):
        print(f"MISSING BIBITEM: \\cite{{{k}}}"); bad += 1
    for k in sorted(keys - cited):
        print(f"UNCITED BIBITEM: {k}"); bad += 1
    for ref in refs:
        if "error" in ref:
            print(f"[??] {ref['key']}: {ref['error']}: {ref['raw'][:80]}"); bad += 1
            continue
        try:
            problems, notes = check(ref)
        except Exception as e:
            problems, notes = [f"lookup failed: {e}"], []
        tag = "OK" if not problems else "!!"
        bad += bool(problems)
        print(f"[{tag}] {ref['key']}: {ref['title']} ({ref['year']})")
        for n in notes:
            print(f"      {n}")
        for p in problems:
            print(f"      PROBLEM: {p}")
        time.sleep(1.0)  # be polite to OpenAlex / arXiv
    print(f"\n{len(refs)} references, {len(cited)} cited keys, {bad} with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
