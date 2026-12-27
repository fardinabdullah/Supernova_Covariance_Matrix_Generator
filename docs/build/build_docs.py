"""Rebuild the documents:  python docs/build/build_docs.py [names]     (needs:  pip install -e ".[all]")

name             files in docs/                                          made by
documentation    sncov_documentation.pdf (from DOCUMENTATION.md)         doc_pdf.py
guide            sncov_visual_guide.pdf                                  guide.py
steps            sncov_step_by_step.pdf, sncov_flow_chart.png            walkthrough.py
cells            sncov_cell_by_cell.pdf, sncov_method_map.png            cell_by_cell.py
slides           sncov_presentation.pdf, sncov_presentation_notes.pdf    slides.py

Without names, all of them.  The numbers are not typed in: sncov is run again for every document, and a number
worked out by hand that differs from the one of sncov stops the build.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NAMES = ("documentation", "guide", "steps", "cells", "slides")


def main(names: list[str]) -> None:
    wrong = [n for n in names if n not in NAMES]
    if wrong:
        raise SystemExit(f"unknown: {', '.join(wrong)}; choose from {', '.join(NAMES)}")
    names, docs = names or list(NAMES), HERE.parent
    t0 = time.perf_counter()
    if "documentation" in names:
        import doc_pdf

        doc_pdf.build(docs / "DOCUMENTATION.md", docs / "sncov_documentation.pdf")
    if "guide" in names:
        import guide

        guide.build(docs / "sncov_visual_guide.pdf")
    if "steps" in names:
        subprocess.run([sys.executable, "-X", "utf8", str(HERE / "walkthrough.py")], check=True)
    if "cells" in names or "slides" in names:  # both show the same calculations, made once
        import cell_by_cell
        import cellcalc

        data = cellcalc.collect(print)
        cell_by_cell.salt_model(data)
        if "cells" in names:
            cell_by_cell.build(data, docs / "sncov_cell_by_cell.pdf")
        if "slides" in names:
            import slides

            slides.build(data, docs / "sncov_presentation.pdf")
    print(f"built: {', '.join(names)} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
