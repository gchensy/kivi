"""Every public function and class of kivi on the index of the API reference.

The ``api-summary`` directive follows the toctree above it on the same page. For each
module page in that toctree, in its order, it repeats the page's title as a section
heading and the page's ``autosummary`` table, so the index lists every public name with
the first line of its docstring and never needs editing: a new module page or function
appears there as soon as its own page has it. The headings and summaries are the same
strings as on the module pages, so the Chinese edition needs no translations of its own.
"""

from pathlib import Path

from docutils.statemachine import StringList
from sphinx import addnodes
from sphinx.util.docutils import SphinxDirective

docs = Path(__file__).resolve().parent


def module_page(path: Path) -> tuple[str, str, list[str]] | None:
    """The title, module and autosummary names of an API page, or None without a module."""
    lines = path.read_text(encoding="utf-8").splitlines()
    modules = [line.split("::", 1)[1].strip() for line in lines if line.startswith(".. module::")]
    if not modules:
        return None
    start = lines.index(".. autosummary::") + 1
    names = []
    for line in lines[start:]:
        if line and not line.startswith(" "):
            break
        if line.strip():
            names.append(line.strip())
    return lines[0], modules[0], names


class ApiSummary(SphinxDirective):
    """Render a heading and an autosummary table for each module page of the toctree."""

    def run(self):
        toctrees = list(self.state.document.findall(addnodes.toctree))
        if not toctrees:
            raise self.error("api-summary needs a toctree above it on the same page")
        source, line = self.get_source_info()
        content = StringList()
        for _, docname in toctrees[0]["entries"]:
            path = docs / f"{docname}.rst"
            page = module_page(path)
            if page is None:
                continue
            self.env.note_dependency(str(path))
            title, module, names = page
            block = [title, "-" * len(title), "", f".. currentmodule:: {module}", ""]
            block += [".. autosummary::", ""] + [f"   {name}" for name in names] + [""]
            for value in block:
                content.append(value, source, line)
        return self.parse_text_to_nodes(content, allow_section_headings=True)


def setup(app):
    app.add_directive("api-summary", ApiSummary)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
