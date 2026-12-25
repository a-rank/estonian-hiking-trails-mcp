"""Does the program still agree with the owner? Against what they said of loops that they went through, one file for each review in
`data/verdicts/`. A loop can get worse without breaking any rule, and only their words tell. The files are private, because loops may
follow their walks, so without them these tests are skipped."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from estonian_hiking_trails_mcp import coords, loops, mend, review, routes
from estonian_hiking_trails_mcp import park as parks

REVIEWS = sorted((parks.DATA / "verdicts").glob("*.json"))
pytestmark = pytest.mark.skipif(not REVIEWS, reason="needs the owner's verdicts in data/verdicts/")


@pytest.fixture(scope="module", params=REVIEWS, ids=lambda file: file.stem)
def said(request):
    """One review: the park, its loops with their verdicts and wishes, and the ways that the owner showed."""
    return SimpleNamespace(park=parks.load(), **json.loads(request.param.read_bytes()))


def _worth(park, points) -> float:
    """What a loop is worth on the network as it is now. By points along its line: the ways there have other numbers by now, and some
    are gone; those count like land without a path."""
    line, net = LineString(points), park.network
    at = np.arange(5, line.length, 10)
    i, e = net.index.query_nearest(shapely.points(coords.along(line, at)), max_distance=3, all_matches=False)
    price = np.full(len(at), 3.0)
    price[i] = (routes.prices(net) / net.length)[e]
    ways = np.unique(net.index.query(line, predicate="dwithin", distance=0.7))
    door = (park.asphalt[np.unique(net.ends[ways])] <= routes.DOOR).any()
    xy = np.array(line.coords)
    whole = loops.worth(price.mean() * line.length, line.length, abs(Polygon(xy).area), door)
    return float(whole) - loops.BENT * loops.hooks(*loops.evenly(xy))


def _ahead(some: list[float], others: list[float]) -> float:
    """In how many of 100 pairs the first is worth more than the second."""
    return 100 * float((np.array(some)[:, None] > np.array(others)).mean())


def test_the_way_that_the_owner_showed_is_worth_more(said):
    """Where a way past houses is meant, `worth` knows nothing of that. At the other marked places it prefers theirs: in the first
    review at 29 of 33."""
    better = [_worth(said.park, v["theirs"]) > _worth(said.park, v["ours"]) for v in said.pairs if not v["house"]]
    assert len(better) > 20 and np.mean(better) >= 0.8, f"at {sum(better)} of {len(better)}"


def test_good_loops_are_worth_more_than_refused_ones(said):
    """In the first review in 89 of 100 pairs of short loops, and in 96 of the long ones; and good ones more than a maybe in 75 and 87."""
    for number, least in enumerate(((84, 69), (90, 80))):
        worth = {
            v: [_worth(said.park, o["points"]) for o in said.loops if (o["set"], o["verdict"]) == (number, v)]
            for v in review.VERDICTS
        }
        over = _ahead(worth["good"], worth["no"]), _ahead(worth["good"], worth["maybe"])
        assert over[0] >= least[0] and over[1] >= least[1], f"set {number}: {over}"


def _again(one: dict) -> tuple:
    """A loop that the owner called good, as they want it: how much of it is left, and which of their wishes are met."""
    park = review._now["park"]
    line, wishes = LineString(one["points"]), review._wishes(one["wishes"])
    nodes = mend.mend(park, line, wishes, 5000, 15_000, liked=True)
    if not nodes:
        return 0.0, []
    new = routes.as_route(park, nodes, wishes.begin).line
    return mend.left(line, new), [met for _, met in wishes.met(line, new)]


def test_the_loops_on_the_page_are_still_on_the_network():
    """Way by way, on the network as it is built today. Else one that the owner likes could not be kept, or would be mended where
    nobody asked for it. A renewed map may take a way from one or two of them."""
    pages = sorted((parks.DATA / "review").glob("*/loops.json"))
    if not pages:
        pytest.skip("there is no page with loops")
    net = parks.load().network
    for page in pages:
        shown, lost = json.loads(page.read_bytes())["loops"], {}
        for loop in shown:
            line = LineString([point for _, points in loop["parts"] for point in points])
            pairs = [pair for piece in mend.trace(net, line) for pair in zip(piece, piece[1:])]
            missing = line.length - sum(net.length[net.between[pair]] for pair in pairs)
            if missing > 0.01 * line.length:
                lost[loop["n"]] = round(missing)
        assert len(lost) <= 0.02 * len(shown), f"{page.parent.name}: metres of loops that are on no way: {lost}"


def test_good_loops_can_still_be_kept_and_mended(said):
    """Of the first review 88 of 91 could be kept, half of them with 9 tenths of their way, and 7 of 8 wishes were met."""
    good = [v for v in said.loops if v["verdict"] == "good"]
    review._now.update(park=said.park)
    routes.graph(said.park, 0, "search")  # once for all processes
    with review._workers() as workers:
        done = list(workers.map(_again, good, chunksize=2))
    left = np.array([share for share, _ in done])
    met = [v for _, wishes in done for v in wishes]
    assert (left >= mend.HALF).mean() >= 0.93, f"{(left >= mend.HALF).sum()} of {len(good)} are kept"
    assert np.median(left) >= 0.88 and (left > 0.99).mean() >= 0.3, "what they like changes only where it has to"
    assert np.mean(met) >= 0.8, f"{sum(met)} of {len(met)} wishes are met"
