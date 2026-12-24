"""Instrument a local copy of Henry's flat_slice.m for MATLAB reference export.

The generated script contains portions of the supplied MATLAB source. Keep it
local unless you have permission to redistribute that source.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def matlab_string(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"Expected one {old!r} marker, found {count}")
    return source.replace(old, new, 1)


def replace_between(source: str, start: str, end: str, replacement: str) -> str:
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f"Cannot identify unique section {start!r} to {end!r}")
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + replacement + source[right:]


def instrument(source: str, data_dir: Path, output: Path, stages_only: bool) -> str:
    """Preserve the original computation while replacing I/O and adding saves."""
    out = matlab_string(output)
    projections = matlab_string(data_dir / "projections.mat")
    intervals = matlab_string(data_dir / "pi_intervals_z_minus_0p25.mat")
    source = replace_once(source, "clear all; close all; tic", "tic;")
    source = replace_between(
        source, "if usefile,", "disp('computing derivatives')",
        f"""% Load the bundled projections for this reference case.
assert(Z == -0.25 && M == 16 && R == 3 && D == 6 && P == 0.274 ...
    && height == 0.5 && r == 1 && delta == 0 && Q == 2 ...
    && SourcesPerTurn == 256 && L == 64 && N == 138 ...
    && MX == 256 && MY == 256 && isequal(ROI, [-1 1 -1 1]), ...
    'Reference exporter requires the bundled 2013 geometry');
assert(~exist({out}, 'file'), 'Reference output already exists');
load({projections}, 'g');
assert(isequal(size(g), [257 138 16]), 'Unexpected projection shape');
save_steps = false; LPfiltering = false; pre_interp = true; circle = true;
""",
    )
    source = replace_between(
        source, "PI = zeros(MX,MY,2);", "disp('backprojecting')",
        f"""load({intervals}, 'PI');
assert(isequal(size(PI), [256 256 2]), 'Unexpected PI shape');
""",
    ) if not stages_only else source
    # Save each array before the original script clears it.
    for name, marker, first in (
        ("g1", "clear g;", True),
        ("g2", "clear g1;", False),
        ("g3", "clear g2", False),
        ("g4", "clear g3", False),
        ("g5", "clear g4", False),
    ):
        option = "'-v7'" if first else "'-append'"
        source = replace_once(source, marker, f"save({out}, '{name}', {option});\n{marker}")

    if stages_only:
        marker = "%% optional pre-interpolation"
        if source.count(marker) != 1:
            raise ValueError("Cannot locate pre-interpolation section")
        source = source[:source.index(marker)]
    else:
        marker = "F = F./(2*pi);"
        if source.count(marker) != 1:
            raise ValueError("Cannot locate final MATLAB normalization")
        source = source[:source.index(marker)] + marker + f"\nsave({out}, 'F', '-append');\n"

    # The symmetric Hann window avoids a Signal Processing Toolbox dependency.
    source = source.replace("hanning(", "helikat_reference_hann(")
    source += """
function w = helikat_reference_hann(n)
    w = 0.5 - 0.5*cos(2*pi*(0:n-1)'/(n-1));
end
"""
    return "% Generated locally from the supplied flat_slice.m.\n" + source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab-source", required=True, type=Path)
    parser.add_argument("--script", required=True, type=Path, help="generated .m file")
    parser.add_argument("--output", required=True, type=Path, help="reference .mat file")
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "henry_2013",
    )
    parser.add_argument("--stages-only", action="store_true")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.matlab_source, args.script, args.output)]
    if len(set(paths)) != 3:
        parser.error("source, generated script and output must be distinct")
    if args.output.exists() or args.script.exists():
        parser.error("generated script and reference output must not already exist")
    source = args.matlab_source.read_text(encoding="utf-8-sig")
    generated = instrument(source, args.data_dir, args.output, args.stages_only)
    with args.script.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(generated)
    print(f"Generated {args.script}. Run it in MATLAB to create {args.output}.")


if __name__ == "__main__":
    main()
