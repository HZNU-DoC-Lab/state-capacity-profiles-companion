"""Read the aggregate tables for Fig. 1c,g. No fitting or resampling."""
import csv
import math
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "data" / "figures" / "human"


def read(name):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from verify import checked
    return checked(TABLES / name)


def select(rows, **criteria):
    matches = [row for row in rows if all(row[k] == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def main():
    tests = read("primary.csv")
    predictions = read("prediction.csv")
    span = select(tests, family="E3", contrast="acc3 C")
    retest = select(tests, family="E4", contrast="later 1-4")
    spec = dict(target="later", seed="20261221")
    history = select(predictions, model="B1", **spec)
    added = select(predictions, model="B4", **spec)
    if len({int(row["n"]) for row in (history, added, retest)}) != 1:
        raise ValueError("The paired retest denominators differ")
    if sum(int(added[key]) for key in ("wins", "losses", "ties")) != int(added["n"]):
        raise ValueError("The outcome counts do not sum to the retest denominator")

    base, full = float(history["rmse"]), float(added["rmse"])
    change = full - base
    # E4 and gain are reductions (history minus augmented). Report increases here.
    for reduction in (float(retest["estimate"]), float(added["gain"])):
        if not math.isclose(change, -reduction, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("The RMSE difference disagrees with the saved reduction")
    print(f"Fig. 1c | n={span['n']} | digit span {100*float(span['estimate']):+.2f} pp/SD")
    print(f"Fig. 1g | n={retest['n']} | RMSE {100*base:.2f} -> {100*full:.2f} pp")
    print(f"Change in RMSE {100*change:+.3f} pp | lower {added['wins']}, higher {added['losses']}, tied {added['ties']}")


if __name__ == "__main__":
    main()
