"""Rebuild both PDF documents:  python docs/build/build_docs.py   (needs:  pip install -e ".[docs,lightcurves]")

  docs/sncov_documentation.pdf   the reference documentation (from docs/DOCUMENTATION.md)
  docs/sncov_visual_guide.pdf    the illustrated step-by-step guide (numbers computed by running sncov)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import doc_pdf  # noqa: E402
import guide  # noqa: E402

if __name__ == "__main__":
    doc_pdf.build(HERE.parent / "DOCUMENTATION.md", HERE.parent / "sncov_documentation.pdf")
    guide.build(HERE.parent / "sncov_visual_guide.pdf")
