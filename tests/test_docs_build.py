"""``python docs/build.py --merge-po`` merges the zh_CN catalog against the merge base.

The tests build small git repositories whose merge, rebase or cherry-pick stops on a conflict in
the catalog and call ``merge_catalog`` there. ``extract_template`` is replaced by a template of the
texts that the merged sources would have, so that no Sphinx build runs.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sphinx")  # docs/build.py imports docs/_fragments, which needs Sphinx
babel_catalog = pytest.importorskip("babel.messages.catalog")
babel_pofile = pytest.importorskip("babel.messages.pofile")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

DOCS = Path(__file__).resolve().parents[1] / "docs"
CATALOG = Path("docs", "locale", "zh_CN", "LC_MESSAGES", "kivi.po")
CLASH = "kept HEAD's (in a rebase, the upstream's): "
ORPHAN = "apply the change to any reworded text: "


def load_build(monkeypatch):
    """Import docs/build.py with git isolated from the caller's environment and configuration."""
    # Hooks, `git -c ... rebase -x pytest` and users set variables such as GIT_CONFIG_PARAMETERS
    # or GIT_OBJECT_DIRECTORY, which would reach the repositories of the tests.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "kivi")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "kivi@example.invalid")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # no docs/__pycache__
    monkeypatch.syspath_prepend(str(DOCS))
    if "_fragments" not in sys.modules:
        # Record its absence, so that the docs/_fragments that build.py imports is removed again.
        monkeypatch.setitem(sys.modules, "_fragments", None)
        del sys.modules["_fragments"]
    spec = importlib.util.spec_from_file_location("kivi_docs_build", DOCS / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build(monkeypatch):
    return load_build(monkeypatch)


def git(repo, *args, check=True):
    """Run git in ``repo`` and return its exit status."""
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True).returncode


def split(key):
    """The context and the text of a key ``msgid`` or ``(msgctxt, msgid)``."""
    return key if isinstance(key, tuple) else (None, key)


def commit(repo, entries, message):
    """Commit a catalog with the entries ``{msgid or (msgctxt, msgid): (msgstr, fuzzy)}``."""
    lines = ['msgid ""', 'msgstr ""', '"Content-Type: text/plain; charset=utf-8\\n"', ""]
    for key, (string, fuzzy) in entries.items():
        context, text = split(key)
        lines += ["#, fuzzy"] * fuzzy + [f'msgctxt "{context}"'] * (context is not None)
        lines += [f'msgid "{text}"', f'msgstr "{string}"', ""]
    path = repo / CATALOG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


def conflicted(tmp_path, base, ours, theirs, command="merge"):
    """A repository whose ``command`` stops on the catalog, with ``ours`` as HEAD.

    A merge or cherry-pick brings ``theirs`` onto ``ours``; a rebase replays ``theirs`` onto
    ``ours``, which is then the upstream. Without ``base`` both sides add the catalog, an add/add
    conflict without a merge base.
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
    if command == "rebase":
        git(repo, "checkout", "-q", "theirs")
        assert git(repo, "rebase", "master", check=False)
    else:
        assert git(repo, command, "theirs", check=False)
    return repo


def merge(build, monkeypatch, repo, texts):
    """Run ``merge_catalog`` in ``repo`` with a template of ``texts`` and read the result."""
    template = babel_catalog.Catalog()
    for key in texts:
        context, text = split(key)
        template.add(text, context=context)
    monkeypatch.setattr(build, "docs", repo / "docs")
    monkeypatch.setattr(build, "catalog_path", repo / CATALOG)
    monkeypatch.setattr(build, "extract_template", lambda: template)
    build.merge_catalog()
    with open(repo / CATALOG, "rb") as source:
        catalog = babel_pofile.read_po(source, locale="zh_CN")
    return {(m.context, m.id) if m.context else m.id: (m.string, m.fuzzy) for m in catalog if m.id}


def listed(output, marker):
    """The texts that ``merge_catalog`` printed after ``marker``."""
    return [line.split(marker)[1] for line in output.splitlines() if marker in line]


@pytest.mark.parametrize("command", ["merge", "rebase", "cherry-pick"])
def test_merge_catalog_takes_the_side_that_changed_an_entry(
    build, monkeypatch, tmp_path, capsys, command
):
    base = {
        "Only ours changed": ("base", False),
        "Only theirs changed": ("base", False),
        "Both changed alike": ("base", False),
        "Both changed differently": ("base", False),
        "Both changed, only theirs settled": ("base", False),
        "Both changed, only ours settled": ("base", False),
        "Only ours settled": ("base", True),
        "Only theirs settled": ("base", True),
        "Only ours made fuzzy": ("base", False),
        "Only theirs made fuzzy": ("base", False),
        "Ours rewrote a fuzzy one, theirs settled it": ("base", True),
        "In two contexts": ("base", False),
        ("context", "In two contexts"): ("base in context", False),
    }
    ours = {
        "Only ours changed": ("ours", False),
        "Only theirs changed": ("base", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("ours", False),
        "Both changed, only theirs settled": ("ours", True),
        "Both changed, only ours settled": ("ours", False),
        "Only ours settled": ("base", False),
        "Only theirs settled": ("base", True),
        "Only ours made fuzzy": ("base", True),
        "Only theirs made fuzzy": ("base", False),
        "Ours rewrote a fuzzy one, theirs settled it": ("ours", True),
        "In two contexts": ("ours", False),
        ("context", "In two contexts"): ("base in context", False),
        "New in ours": ("ours", False),
        "New in both, translated in theirs": ("", False),
    }
    theirs = {
        "Only ours changed": ("base", False),
        "Only theirs changed": ("theirs", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("theirs", False),
        "Both changed, only theirs settled": ("theirs", False),
        "Both changed, only ours settled": ("theirs", True),
        "Only ours settled": ("base", True),
        "Only theirs settled": ("base", False),
        "Only ours made fuzzy": ("base", False),
        "Only theirs made fuzzy": ("base", True),
        "Ours rewrote a fuzzy one, theirs settled it": ("base", False),
        "In two contexts": ("base", False),
        ("context", "In two contexts"): ("theirs", False),
        "New in theirs": ("theirs", False),
        "New in both, translated in theirs": ("theirs", False),
    }
    expected = {
        "Only ours changed": ("ours", False),
        "Only theirs changed": ("theirs", False),
        "Both changed alike": ("both", False),
        "Both changed differently": ("ours", False),
        "Both changed, only theirs settled": ("theirs", False),
        "Both changed, only ours settled": ("ours", False),
        "Only ours settled": ("base", False),
        "Only theirs settled": ("base", False),
        "Only ours made fuzzy": ("base", True),
        "Only theirs made fuzzy": ("base", True),
        "Ours rewrote a fuzzy one, theirs settled it": ("base", False),
        "In two contexts": ("ours", False),
        ("context", "In two contexts"): ("theirs", False),
        "New in ours": ("ours", False),
        "New in both, translated in theirs": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    repo = conflicted(tmp_path, base, ours, theirs, command)

    assert merge(build, monkeypatch, repo, expected) == expected
    output = capsys.readouterr().out
    assert listed(output, CLASH) == ["'Both changed differently'"]
    assert listed(output, ORPHAN) == []


def test_merge_catalog_lists_changes_to_text_the_other_side_removed(
    build, monkeypatch, tmp_path, capsys
):
    # Ours reworded "Old text", and --update-po carried its translation over to "New text".
    base = {
        "Old text": ("old", False),
        "Fixed in ours, removed by theirs": ("base", False),
        "Removed by ours": ("base", False),
        "Removed by theirs": ("base", False),
    }
    ours = {
        "New text": ("old", False),
        "Fixed in ours, removed by theirs": ("fixed", False),
        "Removed by theirs": ("base", False),
    }
    theirs = {"Old text": ("fixed", False), "Removed by ours": ("base", False)}
    repo = conflicted(tmp_path, base, ours, theirs)

    # The merged sources have only the reworded text, so the template drops the others.
    assert merge(build, monkeypatch, repo, ["New text"]) == {"New text": ("old", False)}
    output = capsys.readouterr().out
    assert listed(output, ORPHAN) == ["'Old text'", "'Fixed in ours, removed by theirs'"]
    assert listed(output, CLASH) == []


def test_merge_catalog_without_a_merge_base(build, monkeypatch, tmp_path, capsys):
    # Both sides added the catalog, so git has no stage 1 and every difference is a clash.
    ours = {"Shared": ("ours", False), "Same": ("same", False), "Untranslated": ("", False)}
    theirs = {
        "Shared": ("theirs", False),
        "Same": ("same", False),
        "Untranslated": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    expected = {
        "Shared": ("ours", False),
        "Same": ("same", False),
        "Untranslated": ("theirs", False),
        "New in theirs": ("theirs", False),
    }
    repo = conflicted(tmp_path, None, ours, theirs)
    assert git(repo, "show", f":1:{CATALOG.as_posix()}", check=False)

    assert merge(build, monkeypatch, repo, expected) == expected
    assert listed(capsys.readouterr().out, CLASH) == ["'Shared'"]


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

    assert merge(build, monkeypatch, repo, ["Entry"]) == {"Entry": ("b", False)}
    output = capsys.readouterr().out
    assert listed(output, CLASH) == ["'Entry'"]
    assert "the merge base has conflicts of its own" in output


def test_merge_catalog_tests_ignore_the_callers_git_variables(monkeypatch, tmp_path, capsys):
    # git sets GIT_CONFIG_PARAMETERS itself under `git -c ... rebase -x pytest`.
    elsewhere = tmp_path / "objects"
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'commit.gpgsign'='true'")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "commit.gpgsign")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(elsewhere))
    build = load_build(monkeypatch)
    entries = [{"Entry": (string, False)} for string in ("base", "ours", "theirs")]
    repo = conflicted(tmp_path, *entries)

    assert merge(build, monkeypatch, repo, ["Entry"]) == {"Entry": ("ours", False)}
    assert listed(capsys.readouterr().out, CLASH) == ["'Entry'"]
    assert not elsewhere.exists()


def test_merge_catalog_needs_a_conflict(build, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "master")
    commit(repo, {"Entry": ("base", False)}, "base")
    with pytest.raises(SystemExit, match="has no merge conflict to resolve"):
        merge(build, monkeypatch, repo, ["Entry"])
