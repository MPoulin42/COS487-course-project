# Generated with Claude (Opus 5.5), Dec 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Build the Part 3 Brightspace deliverables into submission_part3/ (run from the repo root).

  submission_part3/Retrieval Results/      the 12 Poulin_{paper,paragraph}_Model{1,2,3}_{study,test}.tsv files (checked)
  submission_part3/Poulin_code.zip         tracked + new non-ignored files of the working tree (no logs, caches, personal notes)
  submission_part3/Poulin_paper.pdf        paper/paper_part3.pdf
  submission_part3/Poulin_paper_latex.zip  LaTeX sources of the paper and the slides
  submission_part3/Poulin_slides.pdf       slides/slides_part3.pdf
"""
import fnmatch
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission_part3"
EXCLUDE = ["School AI Policy*", "*.log", "app_log.txt", "llm_cache/*", "submission*/*", "*.pdf", "*.png",
           "paper/*.aux", "paper/*.out", "slides/*.aux", "slides/*.nav", "slides/*.out", "slides/*.snm", "slides/*.toc",
           "Retrieval Results/*", "data/*", "*.zip"]


def check_run(path: Path) -> None:
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    qids = {r[0] for r in rows}
    bad = sum(len(r) != 6 for r in rows)
    print(f"{path.name}: {len(rows)} rows, {len(qids)} queries, {bad} bad rows")
    if bad or len(rows) != 100 * len(qids) or len(qids) != 250:
        sys.exit(f"CHECK FAILED: {path}")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "Retrieval Results").mkdir(parents=True)
    n = 0
    for level in ("paper", "paragraph"):
        for m in (1, 2, 3):
            for split in ("study", "test"):
                f = ROOT / "Retrieval Results" / f"Poulin_{level}_Model{m}_{split}.tsv"
                check_run(f)
                shutil.copy2(f, OUT / "Retrieval Results" / f.name)
                n += 1
    print(f"{n} result files copied")

    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.splitlines()
    files = [f for f in files if not any(fnmatch.fnmatch(f, pat) for pat in EXCLUDE) and (ROOT / f).is_file()]
    with zipfile.ZipFile(OUT / "Poulin_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, "code/" + f)
    print(f"Poulin_code.zip: {len(files)} files")

    with zipfile.ZipFile(OUT / "Poulin_paper_latex.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("paper/paper_part3.tex", "paper/results_part3.tex", "paper/make_tables_part3.py",
                  "slides/slides_part3.tex"):
            z.write(ROOT / f, f)
    shutil.copy2(ROOT / "paper" / "paper_part3.pdf", OUT / "Poulin_paper.pdf")
    shutil.copy2(ROOT / "slides" / "slides_part3.pdf", OUT / "Poulin_slides.pdf")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"{p.stat().st_size:>10}  {p.relative_to(OUT)}")


if __name__ == "__main__":
    main()
