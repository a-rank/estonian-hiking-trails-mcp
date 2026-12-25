"""Keep a review of the owner as a yardstick for test_owner.py, once they have gone through the loops of a page:

    uv run python tests/freeze.py west-of-vosu

writes data/verdicts/west-of-vosu-<day>.json, for the owner alone, with the verdict on each loop, its line, and what wishes.json has of it.
Only what they said of a loop as it is now counts: a verdict on what it was before it was mended is none on this one. Places where they
showed a better way go into `pairs` by hand: `ours` and `theirs` are the loop as it was and as they want it, as points, and `house` tells
whether that leads past one. The limits in test_owner.py are those of the first review: look at them again then."""

import datetime as dt
import json
import sys

from estonian_hiking_trails_mcp import park as parks
from estonian_hiking_trails_mcp import review, routes


def main(name: str) -> None:
    folder, day = parks.DATA / "review" / name, dt.date.today().isoformat()
    page, wishes, said = (
        review._read(folder / "loops.json", None),
        review._read(folder / "wishes.json", {}),
        review.Remarks(folder),
    )
    kept = []
    for loop in page["loops"]:
        verdict = (said.said.get(loop["id"]) or review.NOTHING)["verdict"]
        points = [list(point) for point in routes.read(loop["id"]).line.coords]
        kept.append(
            {
                "n": loop["n"],
                "set": loop["set"],
                "verdict": verdict,
                "wishes": wishes.get(loop["id"], {}),
                "points": points,
            }
        )
    if not any(loop["verdict"] for loop in kept):
        sys.exit(f"There is no verdict yet on any loop in {folder}.")
    file = parks.DATA / "verdicts" / f"{name}-{day}.json"
    if file.exists():  # with what was added by hand
        sys.exit(f"{file} is there already. Take it away first, if it is to be made again.")
    parks._write(
        file,
        json.dumps({"area": page["area"], "reviewed": day, "sets": page["sets"], "loops": kept, "pairs": []}).encode(),
    )
    file.parent.chmod(0o700)
    print(f"{sum(bool(loop['verdict']) for loop in kept)} of {len(kept)} loops have a verdict: {file}")


if __name__ == "__main__":
    main(*sys.argv[1:] or ("west-of-vosu",))
