"""Check the kivi skill against the installed kivi.

Runs every ```python block of each Markdown file of the skill, the blocks of a file in order in
one fresh interpreter with warnings as errors, and checks that every ``module.name`` that the
files mention exists in that module's ``__all__`` (or is a method of a public class).

Usage: python plugins/kivi/check_skill.py [python executable]
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile

SKILL = pathlib.Path(__file__).parent / "skills" / "kivi"
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
NON_API_SUFFIXES = frozenset({"md", "html", "rst", "xlsx", "csv", "json", "png", "svg"})


def public_names(python: str) -> dict[str, set[str]]:
    """Return the public names of each public kivi module and its classes."""
    code = (
        "import dataclasses, importlib, inspect, json, pkgutil, kivi\n"
        "names = {}\n"
        "for info in sorted(pkgutil.iter_modules(kivi.__path__), key=lambda item: item.name):\n"
        "    if info.name.startswith('_'):\n"
        "        continue\n"
        "    mod = importlib.import_module('kivi.' + info.name)\n"
        "    found = set(mod.__all__)\n"
        "    for n in mod.__all__:\n"
        "        o = getattr(mod, n)\n"
        "        if inspect.isclass(o):\n"
        "            found |= {a for a in dir(o) if not a.startswith('_')}\n"
        "            if dataclasses.is_dataclass(o):\n"
        "                found |= {\n"
        "                    f.name for f in dataclasses.fields(o) if not f.name.startswith('_')\n"
        "                }\n"
        "    names[info.name] = sorted(found)\n"
        "print(json.dumps(names))\n"
    )
    result = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, check=True)
    return {k: set(v) for k, v in json.loads(result.stdout).items()}


def main() -> int:
    """Run the checks and return the number of failures."""
    python = str(pathlib.Path(sys.argv[1]).absolute()) if len(sys.argv) > 1 else sys.executable
    names = public_names(python)
    reference = re.compile(r"\b(" + "|".join(sorted(names)) + r")\.([A-Za-z_]\w*)")
    failures = 0
    for path in sorted(SKILL.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for module, name in sorted(set(reference.findall(text))):
            if name in NON_API_SUFFIXES:
                continue
            if name not in names[module]:
                print(f"{path.name}: {module}.{name} is not public in kivi.{module}")
                failures += 1
        blocks = BLOCK.findall(text)
        if not blocks:
            continue
        with tempfile.TemporaryDirectory() as work:
            script = pathlib.Path(work) / "blocks.py"
            script.write_text("\n".join(blocks), encoding="utf-8")
            run = subprocess.run(
                [python, "-I", "-W", "error", str(script)],
                capture_output=True,
                text=True,
                cwd=work,
                env={"MPLBACKEND": "Agg"},
            )
        status = "ok" if run.returncode == 0 else "FAILED"
        print(f"{path.relative_to(SKILL)}: {len(blocks)} blocks {status}")
        if run.returncode:
            print(run.stderr[-3000:])
            failures += 1
    return failures


if __name__ == "__main__":
    sys.exit(main())
