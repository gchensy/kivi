"""``python docs/build.py --merge-po`` merges the zh_CN catalog against the merge base.

Each test builds a small git repository whose merge stops on a conflict in the catalog and calls
``merge_catalog`` there, with ``extract_template`` replaced so that no Sphinx build runs.
"""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("sphinx")  # docs/build.py imports docs/_fragments, which needs Sphinx
babel_catalog = pytest.importorskip("babel.messages.catalog")
babel_pofile = pytest.importorskip("babel.messages.pofile")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

DOCS = Path(__file__).resolve().parents[1] / "docs"
CATALOG = Path("docs", "locale", "zh_CN", "LC_MESSAGES", "kivi.po")


@pytest.fixture
def build(monkeypatch):
    """docs/build.py as a module, with git isolated from the user's configuration."""
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "kivi")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "kivi@example.invalid")
    monkeypatch.syspath_prepend(str(DOCS))
    spec = importlib.util.spec_from_file_location("kivi_docs_build", DOCS / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(repo, *args, check=True):
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True).returncode


def commit(repo, entries, message):
    """Commit a catalog with the entries ``{msgid: (msgstr, fuzzy)}``."""
    lines = ['msgid ""', 'msgstr ""', '"Content-Type: text/plain; charset=utf-8\\n"', ""]
    for text, (string, fuzzy) in entries.items():
        lines += ["#, fuzzy"] * fuzzy + [f'msgid "{text}"', f'msgstr "{string}"', ""]
    path = repo / CATALOG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


def conflicted(tmp_path, base, ours, theirs):
    """A repository on ``ours`` whose merge of ``theirs`` stops on the catalog.

    Without ``base`` both sides add the catalog, an add/add conflict without a merge base.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    if base is not None:
        commit(repo, base, "base")
    git(repo, "checkout", "-q", "-b", "theirs")
    commit(repo, theirs, "theirs")
    git(repo, "checkout", "-q", "master")
    commit(repo, ours, "ours")
    assert git(repo, "merge", "theirs", check=False)  # stopped on the conflict
    return repo


def merge(build, monkeypatch, repo, *sides):
    """Run ``merge_catalog`` in ``repo`` and read the catalog it writes."""
    template = babel_catalog.Catalog()
    for text in {text: None for side in sides for text in side}:
        template.add(text)
    monkeypatch.setattr(build, "docs", repo / "docs")
    monkeypatch.setattr(build, "catalog_path", repo / CATALOG)
    monkeypatch.setattr(build, "extract_template", lambda: template)
    build.merge_catalog()
    with open(repo / CATALOG, "rb") as source:
        catalog = babel_pofile.read_po(source, locale="zh_CN")
    return {message.id: (message.string, message.fuzzy) for message in catalog if message.id}


def clashes(output):
    marker = "kept the checked-out one: "
    return [line.split(marker)[1] for line in output.splitlines() if marker in line]


def test_merge_catalog_takes_the_side_that_changed_an_entry(build, monkeypatch, tmp_path, capsys):
    base = {
        "Only ours changed": ("base", False),
        "Only theirs changed": ("base", False),
        "Both changed alike": ("base", False),
        "Both changed differently": ("base", False),
        "Only theirs settled": ("base", True),
        "Only theirs made fuzzy": ("base", False),
    }
    ours = {
        "Only ours changed": ("ours", False),
        "Only theirs changed": ("base", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("ours", False),
        "Only theirs settled": ("base", True),
        "Only theirs made fuzzy": ("base", False),
        "New in ours": ("ours", False),
        "New in both, translated in theirs": ("", False),
    }
    theirs = {
        "Only ours changed": ("base", False),
        "Only theirs changed": ("theirs", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("theirs", False),
        "Only theirs settled": ("base", False),
        "Only theirs made fuzzy": ("base", True),
        "New in theirs": ("theirs", False),
        "New in both, translated in theirs": ("theirs", False),
    }
    repo = conflicted(tmp_path, base, ours, theirs)

    merged = merge(build, monkeypatch, repo, ours, theirs)

    assert merged == {
        "Only ours changed": ("ours", False),
        "Only theirs changed": ("theirs", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("ours", False),
        "Only theirs settled": ("base", False),
        "Only theirs made fuzzy": ("base", True),
        "New in ours": ("ours", False),
        "New in both, translated in theirs": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    assert clashes(capsys.readouterr().out) == ["'Both changed differently'"]


def test_merge_catalog_without_a_merge_base(build, monkeypatch, tmp_path, capsys):
    # Both sides added the catalog, so git has no stage 1 and every difference is a clash.
    ours = {"Shared": ("ours", False), "Same": ("same", False), "Untranslated": ("", False)}
    theirs = {
        "Shared": ("theirs", False),
        "Same": ("same", False),
        "Untranslated": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    repo = conflicted(tmp_path, None, ours, theirs)
    assert git(repo, "show", f":1:{CATALOG.as_posix()}", check=False)

    merged = merge(build, monkeypatch, repo, ours, theirs)

    assert merged == {
        "Shared": ("ours", False),
        "Same": ("same", False),
        "Untranslated": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    assert clashes(capsys.readouterr().out) == ["'Shared'"]


def test_merge_catalog_ignores_a_conflicted_virtual_base(build, monkeypatch, tmp_path, capsys):
    # A criss-cross merge: each branch merged the other's first commit and kept its own entry.
    # git then compares with a virtual merge base that holds the conflict of those two commits.
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    commit(repo, {"Entry": ("base", False)}, "base")
    for side in ("a", "b"):
        git(repo, "checkout", "-q", "-b", side, "master")
        commit(repo, {"Entry": (side, False)}, side)
    for side, other in (("a", "b"), ("b", "a~1")):
        git(repo, "checkout", "-q", side)
        assert git(repo, "merge", other, check=False)
        commit(repo, {"Entry": (side, False)}, f"merge into {side}")
    assert git(repo, "merge", "a", check=False)
    shown = subprocess.run(
        ["git", "show", f":1:{CATALOG.as_posix()}"], cwd=repo, capture_output=True, check=True
    )
    assert b"<<<<<<<" in shown.stdout

    merged = merge(build, monkeypatch, repo, {"Entry": None})

    assert merged == {"Entry": ("b", False)}
    output = capsys.readouterr().out
    assert clashes(output) == ["'Entry'"]
    assert "the merge base has conflicts of its own" in output


def test_merge_catalog_needs_a_conflict(build, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    commit(repo, {"Entry": ("base", False)}, "base")
    with pytest.raises(SystemExit, match="has no merge conflict to resolve"):
        merge(build, monkeypatch, repo, {"Entry": None})
