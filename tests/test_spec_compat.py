"""Specifications saved by earlier releases load, compare and encode as they did.

The files in ``tests/data`` were written by the code of the release tags, not
by the current code. For each release, extract the tag and give it the
version metadata that an installed release reports, so that the file records
that ``kivi_version``, then run this module as a script with the tag's code on
the path::

    git archive v0.6.0 | tar -x -C "$TMP/kivi-0.6.0"
    mkdir -p "$TMP/meta-0.6.0/kivi-0.6.0.dist-info"
    printf 'Metadata-Version: 2.1\\nName: kivi\\nVersion: 0.6.0\\n' \\
        > "$TMP/meta-0.6.0/kivi-0.6.0.dist-info/METADATA"
    PYTHONPATH="$TMP/meta-0.6.0:$TMP/kivi-0.6.0/src" python tests/test_spec_compat.py 0.6.0

and the same with 0.8.0. The script fits the specification of `fit` and
writes ``binning_spec_<release>.json`` with ``to_json(indent=2)`` and
``binning_spec_<release>.woe.json`` with the release's ``woe_transform`` of
`encoded_frame`. The 0.6.0 file has format version 1 and the 0.8.0 file
format version 2, with a column grouped by ``"rare"``, one grouped by
``"chimerge"`` and an ``unseen`` of ``{"group": ...}``. Both were fitted with
weights, a special code, an ``unseen`` number and every numeric method.

The 1.12.0 file has format version 3. It adds to the columns of 0.8.0 the
special code ``"unknown"`` of ``job``, which ``"rare"`` groups, and of
``contact``, which keeps its labels, and puts the missing values of
``balance`` in the group of 0 and those of ``education`` in the group of
``"unknown"``; `with_gaps` gives both columns missing values. It was written
by the code of the pull request that added format 3, before the tag existed,
with the version metadata of 1.12.0 and the source tree on the path::

    mkdir -p "$TMP/meta-1.12.0/kivi-1.12.0.dist-info"
    printf 'Metadata-Version: 2.1\\nName: kivi\\nVersion: 1.12.0\\n' \\
        > "$TMP/meta-1.12.0/kivi-1.12.0.dist-info/METADATA"
    PYTHONPATH="$TMP/meta-1.12.0:src" python tests/test_spec_compat.py 1.12.0

The commands of 0.6.0 run on the tag v1.12.0 must write the same two files.

A saved file is read and applied exactly. A fresh fit recomputes logarithms
and sums, whose last digit NumPy can round differently on another processor,
because it picks its vectorized routines by the instructions a CPU has. The
fresh fit is therefore compared with the file to a relative ``RTOL``, while
its structure, keys and labels must match exactly.
"""

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from kivi.datasets import load_bank
from kivi.spec import BinningSpec, fit_spec

DATA = pathlib.Path(__file__).parent / "data"
# The release that wrote each file and the format version it wrote.
RELEASES = {"0.6.0": 1, "0.8.0": 2, "1.12.0": 3}
NUMERIC = ["balance", "age", "pdays", "duration", "campaign"]
# The last digits of a fresh fit's floats may differ from the file's on another CPU.
RTOL = 1e-12


def columns(release):
    """The columns of the specification of ``release``."""
    grouped = ["job", "education"] if release != "0.6.0" else []
    return [*NUMERIC, "housing", "contact", *grouped]


def with_gaps(frame):
    """Give ``balance`` and ``education`` missing values in some rows."""
    return frame.assign(
        balance=frame["balance"].mask(frame.index % 37 == 0),
        education=frame["education"].mask(frame.index % 41 == 3),
    )


def fit(release):
    """Fit the specification that the file of ``release`` was written from.

    It uses only arguments that ``release`` accepts, so the same call runs on
    the code of the tag and on the current code.
    """
    data = load_bank().iloc[:3000]
    method = {"age": "chimerge", "pdays": "tree", "duration": "monotonic", "campaign": "uniform"}
    options = {"age": {"initial_bins": 10}}
    unseen = {"contact": 0.0}
    special = {"pdays": [-1]}
    newer = {}
    if release != "0.6.0":
        method.update(job="rare", education="chimerge")
        options["job"] = {"min_share": 0.05}
        unseen["job"] = {"group": "other"}
    if release == "1.12.0":
        data = with_gaps(data)
        special.update(job=["unknown"], contact=["unknown"])
        newer["missing"] = {"balance": 0, "education": "unknown"}
    return fit_spec(
        data[columns(release)],
        data["target"],
        method=method,
        bins={"balance": 4},
        special=special,
        options=options,
        unseen=unseen,
        weights=1.0 + np.arange(len(data)) % 3,
        **newer,
    )


def encoded_frame(release):
    """Later rows to encode, with a contact and a job that the fit never saw."""
    frame = load_bank().iloc[3000:3200][columns(release)].copy()
    if release == "1.12.0":
        frame = with_gaps(frame)
    frame.iloc[0, frame.columns.get_loc("contact")] = "satellite"
    if "job" in frame:
        frame.iloc[1, frame.columns.get_loc("job")] = "astronaut"
    return frame


def write(release):
    """Write the two files of ``release`` with the kivi on the path."""
    import kivi

    if kivi.__version__ != release:
        raise SystemExit(f"kivi on the path is {kivi.__version__}, not {release}")
    spec = fit(release)
    text = spec.to_json(indent=2) + "\n"
    (DATA / f"binning_spec_{release}.json").write_text(text, encoding="utf-8")
    encoded = spec.woe_transform(encoded_frame(release))
    # One row per line; json writes each float exactly, as the shortest repr that reads back.
    rows = ",\n  ".join(json.dumps(row) for row in encoded.to_numpy().tolist())
    text = (
        f'{{"columns": {json.dumps(list(encoded.columns))},\n'
        f' "index": {json.dumps(encoded.index.tolist())},\n'
        f' "woe": [\n  {rows}\n ]}}\n'
    )
    (DATA / f"binning_spec_{release}.woe.json").write_text(text, encoding="utf-8")


def assert_close(fresh, saved, path="spec"):
    """Compare two parsed JSON specifications: floats to ``RTOL``, all else exactly."""
    if isinstance(saved, dict):
        assert isinstance(fresh, dict), path
        assert list(fresh) == list(saved), path
        for key, value in saved.items():
            assert_close(fresh[key], value, f"{path}[{key!r}]")
    elif isinstance(saved, list):
        assert isinstance(fresh, list), path
        assert len(fresh) == len(saved), path
        for position, (left, right) in enumerate(zip(fresh, saved, strict=True)):
            assert_close(left, right, f"{path}[{position}]")
    elif isinstance(saved, float):
        assert isinstance(fresh, float), path
        assert math.isclose(fresh, saved, rel_tol=RTOL, abs_tol=RTOL), (path, fresh, saved)
    else:
        assert type(fresh) is type(saved), path
        assert fresh == saved, (path, fresh, saved)


def golden(release):
    return (DATA / f"binning_spec_{release}.json").read_text(encoding="utf-8")


def golden_encoding(release):
    content = json.loads((DATA / f"binning_spec_{release}.woe.json").read_text(encoding="utf-8"))
    return pd.DataFrame(content["woe"], index=content["index"], columns=content["columns"])


@pytest.mark.parametrize("release", RELEASES)
def test_a_saved_file_loads_with_its_release_and_format(release):
    loaded = BinningSpec.from_json(golden(release))
    assert loaded.kivi_version == release
    assert loaded.format_version == RELEASES[release]
    assert list(loaded.columns) == columns(release)
    assert bool(loaded.groups) == (RELEASES[release] >= 2)
    if RELEASES[release] == 3:
        assert dict(loaded.special) == {
            **dict.fromkeys(NUMERIC, ()),
            "pdays": (-1,),
            "contact": ("unknown",),
            "job": ("unknown",),
        }
        assert dict(loaded.missing) == {"balance": 0, "education": "unknown"}
    else:
        assert dict(loaded.missing) == {}
        assert all(loaded.kinds[name] == "numeric" for name in loaded.special)


@pytest.mark.parametrize("release", RELEASES)
def test_a_saved_file_matches_a_fresh_fit_apart_from_the_kivi_version(release):
    loaded = BinningSpec.from_json(golden(release))
    fresh = fit(release)
    # Equality includes the version of kivi that fitted a specification.
    if fresh.kivi_version != release:
        assert loaded != fresh
    # A fit that needs no newer feature still writes the release's format and content.
    assert fresh.format_version == RELEASES[release]
    saved = json.loads(golden(release))
    saved["kivi_version"] = fresh.kivi_version
    assert_close(json.loads(fresh.to_json()), saved)


@pytest.mark.parametrize("release", RELEASES)
def test_a_saved_file_encodes_as_the_release_did(release):
    frame = encoded_frame(release)
    encoded = BinningSpec.from_json(golden(release)).woe_transform(frame)
    expected = golden_encoding(release).set_axis(frame.index)
    pd.testing.assert_frame_equal(encoded, expected, check_exact=True)
    # A fresh fit recomputes the WOE, so it gives the same encoding up to rounding.
    pd.testing.assert_frame_equal(
        fit(release).woe_transform(frame), expected, check_exact=False, rtol=RTOL, atol=RTOL
    )
    # The unseen contact gets the number of the file; the unseen job the WOE of its group.
    assert encoded["contact"].iloc[0] == 0.0
    loaded = BinningSpec.from_json(golden(release))
    if "job" in frame:
        other = loaded.tables["job"].loc["other", "woe"]
        assert encoded["job"].iloc[1] == other
    if release == "1.12.0":
        # Missing values get the WOE of the groups of 0 and of "unknown".
        gaps = frame["balance"].isna() & frame["education"].notna()
        assert gaps.any() and frame["education"].isna().any()
        filled = frame.assign(
            balance=frame["balance"].fillna(0), education=frame["education"].fillna("unknown")
        )
        pd.testing.assert_frame_equal(encoded, loaded.woe_transform(filled), check_exact=True)


def test_a_newer_format_version_is_rejected_with_its_number():
    content = json.loads(golden("0.8.0"))
    newer = BinningSpec.FORMAT_VERSION + 1
    content["format_version"] = newer
    message = (
        f"^format_version {newer} is newer than {BinningSpec.FORMAT_VERSION}, the newest that "
        r"kivi \S+ reads; upgrade kivi to load this specification$"
    )
    with pytest.raises(ValueError, match=message):
        BinningSpec.from_json(json.dumps(content))


if __name__ == "__main__":
    write(sys.argv[1])
