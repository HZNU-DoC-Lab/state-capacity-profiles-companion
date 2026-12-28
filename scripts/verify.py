"""Offline checks of published aggregate contrasts. Python 3.12, standard library."""
from __future__ import annotations

import csv
import hashlib
from math import isclose, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "figures"


def read(name):
    return checked(DATA / f"{name}.csv")

def checked(path):
    key = path.resolve().relative_to(ROOT).as_posix()
    with (ROOT / "MANIFEST.csv").open(encoding="utf8") as manifest:
        matches = [x["sha256"] for x in csv.DictReader(manifest) if x["path"] == key]
    require(matches == [hashlib.sha256(path.read_bytes()).hexdigest()], key)
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_manifest():
    with (ROOT / "MANIFEST.csv").open(encoding="utf-8", newline="") as file:
        entries = list(csv.DictReader(file))
    names = {row["path"] for row in entries}
    require(len(names) == len(entries), "Duplicate file in manifest")
    for row in entries:
        path = (ROOT / row["path"]).resolve()
        require(path.is_relative_to(ROOT), "Unexpected path")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], row["path"])
    tables = {p.relative_to(ROOT).as_posix() for p in DATA.rglob("*.csv")}
    require(tables == {p for p in names if p.startswith("data/figures/")}, "CSV inventory")
    print(f"Verified {len(entries)} files, including {len(tables)} aggregate tables")


def adjust(values, slots, method="holm"):
    """Return adjusted values in input order, retaining reserved slots at P = 1."""
    require(len(values) <= slots and slots > 0, "Family size")
    require(all(isfinite(x) and 0 <= x <= 1 for x in values), "Invalid P")
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [None] * len(values)
    if method == "holm":
        bound = 0.0
        for rank, i in enumerate(order):
            bound = min(1.0, max(bound, (slots - rank) * values[i]))
            result[i] = bound
    elif method == "bh":
        bound = 1.0
        for rank in reversed(range(len(order))):
            i = order[rank]
            bound = min(bound, values[i] * slots / (rank + 1))
            result[i] = bound
    else:
        raise ValueError(method)
    return result


def family(name, rows, slots, raw="p", adjusted="holm", method="holm"):
    tests = [r for r in rows if r[raw]]
    require(all(bool(r[raw]) == bool(r[adjusted]) for r in rows), f"{name} missing values")
    calculated = adjust([float(r[raw]) for r in tests], slots, method)
    for r, q in zip(tests, calculated):
        require(isclose(q, float(r[adjusted]), abs_tol=1e-11), f"{name} mismatch {r}")
    print(f"{name} | {len(tests)}/{slots} estimable | {sum(q < .05 for q in calculated)} "
          f"below .05 | minimum adjusted value {min(calculated):.6g}")


def gains(rows, size, endpoint, pair="history-augmented"):
    matched = [r for r in rows if (r["size"], r["endpoint"], r["pair"]) == (size, endpoint, pair)]
    require(matched and len(matched) == len({r["stream"] for r in matched}), "Forecast keys")
    selected = [r for r in matched if float(r["holm"]) < .05]
    better = sum(float(r["effect"]) > 0 for r in selected)
    worse = sum(float(r["effect"]) < 0 for r in selected)
    return better, worse, len(matched)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics-only", action="store_true")
    if not parser.parse_args().statistics_only:
        verify_manifest()
    panel = checked(ROOT/"paper_figures/SourceData/Fig1g.csv")
    both, = [x for x in panel if x["label"]=="Both"]
    effect, = [x for x in read("human/primary") if x["family"]=="E4"]
    for a,b in (("value","estimate"),("low","lower"),("high","upper")):
        require(isclose(float(both[a]),100*float(effect[b]),abs_tol=1e-10),"Fig1g "+a)
    from examples.check_retest import main as memory
    memory()
    family("Memory", read("human/primary"), 5)
    results = read("networks/contrasts")
    for key, slots in (("primary", 9), ("conditional", 2)):
        family(key, [r for r in results if r["family"] == key], slots)
    matches = read("networks/matches")
    total, kept = (sum(int(r[k]) for r in matches) for k in ("candidates", "retained"))
    print(f"Joint matches | {kept}/{total} pairs")
    for row in read("networks/replay"):
        for key, a, b in (("D", "On", "Clean"), ("B", "On", "Off"), ("R", "Off", "Clean")):
            # The source table rounds each loss to four decimal places.
            require(abs(float(row[a]) - float(row[b]) - float(row[key])) <= .000151, key)
    external = read("human/external")
    require(len(external) == 44, "External family size")
    for row in external:
        require(float(row["holm_input"]) == float(row["p"] or 1), "Holm input")
        if row["method"] == "whole-record bootstrap":
            require(0 < float(row["draws"]) <= float(row["attempted"]) == 100000, "Draws")
    family("External", external, 44)
    physiology = read("human/physiology")
    require(all(int(r["valid"]) == 10000 for r in physiology), "Permutation counts")
    family("Physiology", physiology, 74, "p10000", "q10000", "bh")
    family("Difficulty", read("models/difficulty"), 160)
    forecast = read("models/forecast")
    require(all(int(r["draws"]) == 500000 for r in forecast), "Forecast draws")
    family("Forecast", forecast, 128)
    for pair in ("history-augmented", "parent-adapted"):
        for size in ("8", "70"):
            for target in ("choiceNLL", "lateMAE"):
                a, b, n = gains(forecast, size, target, pair)
                print(f"{pair} {size}B {target} | lower loss {a}/{n}, higher loss {b}/{n}")


if __name__ == "__main__":
    main()
