"""The notebook draws a PDF page exactly as segment_chemical_structures_from_file does."""

import json

import numpy as np

from decimer_segmentation import decimer_segmentation as ds
from tests.golden import REPO_ROOT
from tests.helpers import make_pdf

NOTEBOOK = REPO_ROOT / "DECIMER_Segmentation_notebook.ipynb"


def test_notebook_renders_pages_like_the_package(tmp_path):
    """A US Letter page (792 pt high) is where a plain 300/72 scale gives one row too many."""
    pdf = tmp_path / "letter.pdf"
    make_pdf(pdf, pages=1, size=(612, 792))
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    imports, render = "".join(cells[0]["source"]), "".join(cells[1]["source"])
    render_lines = render.splitlines()
    path_line = next(i for i, line in enumerate(render_lines) if line.startswith("path = "))
    render_lines[path_line] = f"path = {str(pdf)!r}"
    namespace = {}

    exec(imports, namespace)
    exec("\n".join(render_lines), namespace)

    expected, _ = ds._load_pdf_pages(str(pdf))[0]
    assert namespace["page_image"].shape == expected.shape
    assert np.array_equal(namespace["page_image"], expected)
