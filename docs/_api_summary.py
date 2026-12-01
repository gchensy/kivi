"""Every public function and class of kivi on the index of the API reference.

The ``api-summary`` directive follows the toctree above it on the same page. For each
module page in that toctree, in its order, it repeats the page's title as a section
heading, links the module, and repeats the page's ``autosummary`` table, so the index lists
every public name with the first line of its docstring and never needs editing: a new
module page or function appears there as soon as its own page has it, and
``python docs/build.py`` checks that every page's table holds every name of the module's
``__all__``. The headings and summaries are the same strings as on the module pages, so the
Chinese edition needs no translations of its own; the line that links the module is code
and is left out of the catalog.
"""

from pathlib import Path

from docutils import nodes
from docutils.statemachine import StringList
from sphinx import addnodes
from sphinx.util.docutils import SphinxDirective

docs = Path(__file__).resolve().parent


def module_page(path: Path) -> tuple[str, str, list[str]] | None:
    """The title, module and autosummary names of an API page, or None without a module.

    A module page starts with its title and has one ``autosummary`` table, as
    docs/development/documentation.rst requires.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    modules = [line.split("::", 1)[1].strip() for line in lines if line.startswith(".. module::")]
    if not modules:
        return None
    if ".. autosummary::" not in lines:
        raise ValueError(f"{path.relative_to(docs)} has a module directive but no autosummary")
    names = []
    for line in lines[lines.index(".. autosummary::") + 1 :]:
        if line and not line.startswith(" "):
            break
        if line.strip() and not line.strip().startswith(":"):
            names.append(line.strip())
    return lines[0], modules[0], names


class ApiSummary(SphinxDirective):
    """Render a heading, a module link and an autosummary table for each module page."""

    def run(self):
        toctrees = list(self.state.document.findall(addnodes.toctree))
        if not toctrees:
            raise self.error("api-summary needs a toctree above it on the same page")
        source, line = self.get_source_info()
        result = []
        for _, docname in toctrees[0]["entries"]:
            path = docs / f"{docname}.rst"
            # Every page counts, so a page that gains a module directive re-reads this one.
            self.env.note_dependency(str(path))
            try:
                page = module_page(path)
            except ValueError as error:
                raise self.error(str(error)) from None
            if page is None:
                continue
            title, module, names = page
            block = [title, "-" * len(title), "", f":mod:`{module}`", ""]
            block += [f".. currentmodule:: {module}", "", ".. autosummary::", ""]
            block += [f"   {name}" for name in names] + [""]
            content = StringList()
            for value in block:
                content.append(value, source, line)
            parsed = self.parse_text_to_nodes(content, allow_section_headings=True)
            for section in parsed:
                # The module link is the same in both editions.
                next(section.findall(nodes.paragraph))["translatable"] = False
            result += parsed
        return result


def setup(app):
    app.add_directive("api-summary", ApiSummary)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
