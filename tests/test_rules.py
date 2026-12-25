"""What could get worse without anybody noticing, on made-up land where all is known: the owner's rules one by one, what a good loop is,
whether a search offers as many and as good loops as before, and what a loop that the owner likes keeps. Offline."""

import contextlib
import datetime as dt
import functools
import gc
import itertools
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point, box
from shapely.ops import substring

from estonian_hiking_trails_mcp import coords, loops, mend, park, review, routes

X, Y = 600_000.0, 6_600_000.0  # the south-west corner of all the made-up land
PLAIN = {  # what is known of a way if nothing else is said: a path in the forest, on both maps
    "way": "path", "road": "", "open": True, "behind": False, "needed": False, "yard": 0.0, "numbered": False, "zones": 0, "marked": 0.0,
    "private": 0.0, "wet": 0.0, "bare": 0.0, "field": 0.0, "forest": 1.0, "ford": 0, "fords": (), "sights": (), "known": 1.0, "hard": 0.0,
    "gap": 0.5, "alone": False, "official": True, "linked": False, "graded": 0.0, "grade": 0.0, "broken": False, "walked": "", "own": False,
    "high": 0.0, "island": False,
}  # fmt: skip


def _land(ways, zones=(), piece=100):
    """A park of ways, each a line and what is known of it, in pieces of at most 100 m like the real ones. `facts` keeps what was said."""
    nodes, ends, lines, facts = {}, [], [], []
    for points, said in ways:
        whole = LineString(points)
        n = int(np.ceil(whole.length / piece - 1e-6))
        for k in range(n):
            part = substring(whole, k / n, (k + 1) / n, normalized=True)
            tips = part.coords[0], part.coords[-1]
            ends.append([nodes.setdefault((round(x, 2), round(y, 2)), len(nodes)) for x, y in tips])
            lines.append(part)
            facts.append({**PLAIN, **said, **({"ford": 0, "fords": ()} if k else {})})  # a ditch is in one place
    said = {k: [f[k] for f in facts] for k in PLAIN}
    flags = {k: v if k in ("road", "fords", "sights") else np.array(v) for k, v in said.items() if k != "way"}
    net = park.Network(
        nodes=np.array(list(nodes)), ends=np.array(ends), lines=np.array(lines, dtype=object),
        way=np.array([park.WAY_NAMES.index(w) for w in said["way"]]), **flags,
    )  # fmt: skip
    none, middle = park.Shapes(np.array([Point(0, 0)], dtype=object), [("", 0)]), net.nodes.mean(0)
    here = park.Park(
        {"roads": dt.date.today().isoformat()}, box(*shapely.total_bounds(net.lines)).buffer(900), list(zones),
        [park.Place("Küla", "village", "village", *middle), *(park.Place(f"Kivi {k}", "sight", "boulder", *middle) for k in range(1, 99))],
        net, none, none, none, None, *[none] * 6,
    )  # fmt: skip
    here.facts = {k: np.array(v) for k, v in said.items() if k not in ("fords", "sights")}
    here.sights = said["sights"]
    return here


# ------------------------------------------------------------------------------------- what a good loop is, counted plainly

PRICE = {"path": 1.0, "earth road": 1.1, "own track": 1.2, "forest ride": 1.35, "ridge": 1.6, "river bank": 2.0, "no path": 3.0, "gravel road": 4.5, "paved road": 6.0, "public road": 10.0, "main road": 40.0}  # fmt: skip


def _prices(here):
    """What each piece of way costs, in metres of path that are as good: written down once more, apart from the program."""
    f, metres = here.facts, shapely.length(here.network.lines)
    kind, wild = f["way"], np.isin(f["way"], park.WILD)
    hard = np.isin(kind, ["gravel road", "paved road", "public road", "main road"])
    natural = f["forest"] + f["wet"] + f["bare"] >= 0.5
    cost = metres * np.array([PRICE[k] for k in kind]) * (1 + 0.5 * f["wet"]) * np.where(hard | natural, 1, 1.5)
    cost *= np.where(~hard & natural & (kind != "ridge"), 1 - 0.3 * f["high"], 1)
    cost += np.where(f["ford"] >= 2, 300, 0)
    one_map = (f["known"] < 0.6) & (f["marked"] < 0.5) & (f["gap"] < 0.2) & (f["walked"] == "") & ~wild
    cost *= np.where(one_map, np.where(kind == "forest ride", 1.4, 1.25), 1) * np.where(f["alone"], 1.3, 1)
    main = shapely.union_all(here.network.lines[kind == "main road"])
    loud = shapely.distance(shapely.line_interpolate_point(here.network.lines, 0.5, normalized=True), main) <= 300
    walked = (f["walked"] != "") & (kind != "own track")
    return cost * (1 + 0.25 * f["marked"] + 0.75 * walked + 0.125 * f["private"] + 0.25 * loud)


def _pieces(here, line):
    """The numbers of the pieces of way under a line, by their middles."""
    middle = shapely.line_interpolate_point(here.network.lines, 0.5, normalized=True)
    return np.flatnonzero(shapely.dwithin(middle, line, 0.02))


def _points(here, line):
    """The nodes of a loop in its order, from the line alone."""
    on = np.unique(here.network.ends[_pieces(here, line)])
    at = shapely.line_locate_point(line, shapely.points(here.network.nodes[on]))
    return _ordered(on[np.argsort(at, kind="stable")].tolist())


def _ordered(on):
    """The nodes of a loop, each once, begun at the lowest one and led to the lower one of its two neighbours, and closed: so it is always the
    same list."""
    k = on.index(min(on))
    on = on[k:] + on[:k]
    return [on[0], *(on[1:] if on[1] < on[-1] else on[:0:-1]), on[0]]


def _hooks(line):
    """The share of a loop where one walks 200 m to 1 km and ends less than a third of that from where one was."""
    n = round(line.length / 20)
    step, on = line.length / n, np.zeros(n, bool)
    spots = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(n) * step))
    for k in range(round(200 / step), int(1000 / step) + 1):
        for i in np.flatnonzero(3 * np.hypot(*(np.roll(spots, -k, 0) - spots).T) < k * step):
            on[(i + np.arange(k + 1)) % n] = True
    return on.mean()


def _right_angles(spots, whole):
    """The largest share of a loop on straight legs of 150 m or more that lie along each other or at right angles."""
    ring = np.array(spots[:-1])
    ring = np.roll(ring, -np.argmax(np.hypot(*(ring - ring.mean(0)).T)), 0)
    legs = np.diff(shapely.get_coordinates(shapely.simplify(shapely.linearrings(ring), 15)), axis=0)
    legs = [(np.hypot(*leg), np.degrees(np.arctan2(leg[1], leg[0])) % 90) for leg in legs if np.hypot(*leg) >= 150]
    return max((sum(m for m, a in legs if min(abs(a - b), 90 - abs(a - b)) <= 10) for _, b in legs), default=0) / whole


def _score(here, price, nodes, way=0.0, away=0.0, hooks=True):
    """How good a loop is, with the numbers of `loops.worth`, written down once more. Its nodes as `_points` gives them."""
    net = here.network
    e, at = [net.between[pair] for pair in itertools.pairwise(nodes)], net.nodes[nodes]
    (x, y), whole = (at - at[0]).T, net.length[e].sum()
    land = abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2
    good = 0.7 * np.log(4 * np.pi * land / whole**2) - 2 * np.log(price[e].sum() / whole) + 0.5 * np.log(whole / 1000)
    good += 0.15 * (here.asphalt[nodes] <= 100).any()
    good -= 1.5 * _hooks(routes.line_of(net, nodes)) if hooks else 0
    sights = min(len({k for piece in e for k in here.sights[piece]}), 8)
    corners = max(_right_angles(at, whole) - 0.3, 0)
    return 2 + 2 * good + 0.12 * sights - 2 * corners - 1.5 * way / 1000 - away / 1000


# ------------------------------------------------------------------------------------- a country


def _country(seed=1, side=20, step=330.0, gaps=0.15, bad=1.0, roads=True):
    """Streets of all kinds with bends and gaps, 40 square km of them, with a state road across the middle and a main road at the south edge."""
    rng = np.random.RandomState(seed)  # its numbers stay the same in every version of numpy
    spot = {
        (x, y): (X + step * x + rng.uniform(-80, 80), Y + step * y + rng.uniform(-80, 80))
        for x in range(side)
        for y in range(side)
    }
    kinds = "path", "earth road", "forest ride", "ridge", "river bank", "no path", "gravel road", "paved road"
    share = 0.33, 0.27, 0.2, 0.05, 0.04, 0.04, 0.05, 0.02
    ways, sight = [], itertools.count(1)
    for x, y in spot:
        for other in ((x + 1, y), (x, y + 1)):
            if other not in spot:
                continue
            a, b = np.array(spot[x, y]), np.array(spot[other])
            dice = rng.uniform(size=12)
            middle = (a + b) / 2 + rng.uniform(-45, 45, 2)
            kind = kinds[np.searchsorted(np.cumsum(share), dice[0] * sum(share))]
            if roads and y == side // 2 and other[1] == y:
                ways.append(([a, b], {"way": "public road", "road": "1 Here-There"}))
                continue
            if roads and y == 0 and other[1] == 0:
                ways.append(([a, b], {"way": "main road", "road": "2 Far-Away"}))
                continue
            if dice[1] < gaps:
                continue
            tame, said = kind in ("path", "earth road", "forest ride"), {"way": kind}
            if tame and dice[2] < 0.15 * bad:
                said |= {"marked": 1.0}
            elif tame and dice[2] < 0.4 * bad:
                said |= {"known": 0.0, "gap": 0.0, "alone": bool(dice[3] < 0.3), "official": bool(dice[3] >= 0.3)}
            if dice[4] < 0.12 * bad:
                said |= {"walked": "2025-05-01"}
            if dice[5] < 0.3:
                said |= {"private": 1.0}
            if tame and dice[6] < 0.06 * bad:
                said |= {"forest": 0.0}
            if dice[7] < 0.06:
                said |= {"high": 1.0}
            if kind in ("gravel road", "paved road"):
                said |= {"needed": bool(dice[8] < 0.6)}
            if dice[9] < 0.05 * bad:
                said |= {"ford": 2, "fords": (10.0,)}
            if dice[10] < 0.08:
                said |= {"sights": (next(sight),)}
            ways.append(([a, middle, b], said))
    return _land(
        [
            *ways,
            ([(X, Y - 3000), (X + 300, Y - 3000)], {"way": "public road"}),
            ([(X, Y - 3500), (X + 300, Y - 3500)], {"way": "main road"}),
        ]
    )


# ------------------------------------------------------------------------------------- the owner's rules, one by one

GRAVEL, IDLE = {"way": "gravel road", "needed": True}, {"way": "gravel road"}  # past a house, and where there is none
OPEN, TRAIL, DOUBT = {"forest": 0.0}, {"marked": 1.0}, {"known": 0.0, "gap": 0.0}
BANK, FREE, DITCH = {"way": "river bank"}, {"way": "no path"}, {"ford": 2, "fords": (10.0,)}
HARD = "too much asphalt or gravel"
WHY = "asphalt or gravel where no house or bridge asks for it"
OTHER = "too much other ground"
MARKED = "too much on marked trails"
ONE_MAP = "too much that only one map shows"
WATER = "crosses a stream with no bridge"
DITCHES = "too many ditches with no bridge"
NO_PATH = "too much with no path"
SOFT = "too little on paths, earth roads, rides and ridges"
SQUARE = "too much like a rectangle"
HOOKS = "too much to and fro"
OWN = "too close to its own path"
NOT_BESIDE = "does not fit beside the others"


def _loop_of(points, *said):
    """One loop alone, in pieces of about 25 m, on forest paths but for some of them: the first one, how many, and what they are."""
    ring = shapely.segmentize(LineString([*points, points[0]]), 25)
    points, facts = np.array(ring.coords), [{} for _ in range(len(ring.coords) - 1)]
    for first, many, what in said:
        for k in range(first, first + many):
            facts[k % len(facts)] = {**facts[k % len(facts)], **what}
    net = _land([(points[k : k + 2], facts[k]) for k in range(len(facts))]).network
    return net, [*range(len(facts)), 0]


def _wrong(net, nodes, rules):
    """What is wrong with a loop, which does not depend on where it begins nor on the way round."""
    told = {rules.fault(net, some) for some in (nodes, nodes[::-1], [*nodes[77:-1], *nodes[:78]])}
    assert len(told) == 1, told
    return told.pop()


def _circle(whole=6000.0, n=240):
    turn = np.arange(n) / n * 2 * np.pi
    return np.c_[X + whole / 2 / np.pi * np.cos(turn), Y + whole / 2 / np.pi * np.sin(turn)]


@pytest.mark.parametrize(
    "said, wrong, liked",
    [
        ([], "", ""),
        ([(0, 12, GRAVEL), (60, 11, GRAVEL)], "", ""),  # past houses 300 m at a time, and 575 m of 6 km in all
        ([(0, 13, GRAVEL)], HARD, HARD),
        ([(232, 13, GRAVEL)], HARD, HARD),  # over the start of the loop
        ([(0, 12, GRAVEL), (60, 12, GRAVEL), (120, 2, GRAVEL)], HARD, HARD),
        ([(0, 1, IDLE)], "", ""),  # a road that is crossed, 25 m farther along
        ([(0, 2, IDLE)], WHY, WHY),
        ([(0, 35, OPEN)], "", ""),  # 15 %
        ([(0, 37, OPEN)], OTHER, OTHER),
        ([(0, 59, TRAIL)], "", ""),  # a quarter
        ([(0, 61, TRAIL)], MARKED, ""),
        ([(0, 97, TRAIL)], MARKED, MARKED),
        ([(0, 59, DOUBT)], "", ""),
        ([(0, 61, DOUBT)], ONE_MAP, ""),
        ([(0, 97, DOUBT)], ONE_MAP, ONE_MAP),
        ([(k, 1, DITCH) for k in (0, 50, 100)], "", ""),
        ([(k, 1, DITCH) for k in (0, 50, 100, 150)], DITCHES, DITCHES),
        ([(5, 1, {"ford": 4, "fords": (10.0,)})], WATER, WATER),
        ([(0, 12, FREE), (60, 12, FREE), (120, 11, FREE)], "", ""),  # 300 m at a time, and 15 %
        ([(0, 13, FREE)], NO_PATH, NO_PATH),
        ([(0, 12, FREE), (60, 12, FREE), (120, 12, FREE), (180, 1, FREE)], NO_PATH, ""),
        ([(0, 119, BANK)], "", ""),  # half of it on paths
        ([(0, 121, BANK)], SOFT, ""),
        ([(0, 35, OPEN), (60, 90, BANK)], SOFT, ""),  # a path over open land is no good one
        ([(0, 145, BANK)], SOFT, SOFT),
    ],
)
def test_each_rule_of_the_owner(said, wrong, liked):
    """A loop that just keeps a rule is allowed, one that just breaks it is not, and the answer says why. Of a loop that the owner likes
    they have seen what it runs on: it may have more of that, but not more roads, water and land without a path at a time."""
    net, nodes = _loop_of(_circle(), *said)
    assert _wrong(net, nodes, routes.Rules()) == wrong
    assert _wrong(net, nodes, routes.LIKED) == liked


def test_other_ground_that_is_allowed():
    """`max_other_km` stands in for the short stretches, it does not come on top of them."""
    for said, wrong in (
        ([(0, 35, IDLE)], ""),
        ([(0, 37, IDLE)], HARD),
        ([(0, 12, GRAVEL), (60, 12, GRAVEL), (120, 13, GRAVEL)], HARD),
        ([(0, 37, OPEN)], OTHER),
    ):
        assert _wrong(*_loop_of(_circle(), *said), routes.Rules(more=900.0)) == wrong, said


def test_what_is_just_at_a_limit():
    """A quarter of it on marked trails, to the last digit: the quick look by the links adds up in another order, and must not refuse what
    the rules allow."""
    refused = 0
    for n in range(120, 200, 4):
        net, nodes = _loop_of(_circle(24.0 * n, n), (0, n // 4, TRAIL))
        links = loops.Links(
            net,
            np.ones(len(net.lines), bool),
            net.length,
            np.zeros(len(net.nodes), bool),
            grounds=routes.grounds(net),
            also=nodes[::7],
        )
        routes.Rules().judge(links)
        ring = links.ring(nodes)
        assert not (links.broken(ring) and not links.fault(ring)), n
        refused += bool(
            routes.Rules().over(routes.Ground(*links.on[loops.steps(links, ring)].sum(0).tolist()))
        ) and not links.fault(ring)
    assert refused, "without the margin one of these is refused"


def test_a_loop_beside_others():
    """All of it is compared with them."""
    net, nodes = _loop_of(_circle())
    for some, wrong in (((20, 21), NOT_BESIDE), ((230,), NOT_BESIDE), ((), "")):
        rules = routes.Rules(fits=lambda edges: len(edges) == 240 and not set(some) & set(edges))
        assert _wrong(net, nodes, rules) == wrong


def _fingers(many):
    """A round loop of 5.6 km with some ways of 300 m out and back, 60 m apart."""
    ring = []
    for k in range(18):
        at = [k * 20 - 1.9, k * 20 + 1.9] if k < many else []
        for turn, r in [
            *((v, 900.0) for v in at[:1]),
            *((v, 1200.0) for v in (k * 20 - 1.4, k * 20 + 1.4) if at),
            *((v, 900.0) for v in at[1:]),
            *((k * 20 + v, 900.0) for v in (4, 8, 12, 16)),
        ]:
            ring.append((X + r * np.cos(np.radians(turn)), Y + r * np.sin(np.radians(turn))))
    return ring


def _waist(metres):
    """Two halves of a loop that come near each other in the middle."""
    turn = np.arange(240) / 240 * 2 * np.pi
    return np.c_[X + 1000 * np.cos(turn), Y + np.sin(turn) * (metres / 2 + 900 * np.cos(turn) ** 2)]


def _uneven(metres):
    """Two straight sides, one with bends of so many metres, and a round one."""
    turn, bends = np.linspace(-90, 90, 30), np.arange(0, 2001, 100)
    side = [(X + v, Y + 1200 + metres * (k % 2)) for k, v in enumerate(bends)]
    return (
        [(X + v, Y) for v in (0, 1000, 2000)]
        + [(X + 2000 + 450 * np.cos(np.radians(v)), Y + 600 + 600 * np.sin(np.radians(v))) for v in turn[1:-1]]
        + side[::-1]
    )


def test_shapes_that_the_owner_does_not_want():
    """Rectangles, also with small bends, ways to and fro, and a place that is passed twice. In a loop that they like the shape may stay."""
    knot = _circle()  # it crosses its own path within a few metres
    knot[101:103] = knot[100] + (0, 9), knot[100] + (6, -5)
    for points, wrong, liked in (
        (_circle(), "", ""),
        ([(X, Y), (X + 2000, Y), (X + 2000, Y + 1000), (X, Y + 1000)], SQUARE, ""),
        (_uneven(19), SQUARE, ""),  # its corners alone look less like one
        (_uneven(28), "", ""),
        (_fingers(1), "", ""),
        (_fingers(3), HOOKS, ""),
        (_waist(28), "", ""),
        (_waist(22), OWN, OWN),
        (knot, OWN, OWN),
    ):
        net, nodes = _loop_of(points)
        assert (_wrong(net, nodes, routes.Rules()), _wrong(net, nodes, routes.LIKED)) == (wrong, liked)


WAYS = [  # what a way is like, and whether a route may use it: through points that one chooses, on the way to the start, in a loop, in one
    # on mapped ways only, and on forest ways alone
    ({}, "yes yes yes yes yes"),
    ({"way": "forest ride"}, "yes yes yes yes yes"),
    ({"way": "forest ride", "behind": True}, "no no no no no"),  # behind a house
    ({"way": "forest ride", "field": 1.0, "official": False}, "no no no no no"),  # the clearing ends at a field
    ({"field": 1.0, "forest": 0.0, "official": False, "alone": True}, "no no no no no"),  # it may be ploughed by now
    ({"field": 1.0, "forest": 0.0}, "yes yes yes yes no"),  # a path of the official map
    ({"forest": 0.0}, "yes yes yes yes no"),  # past houses
    ({"forest": 0.0, "official": False, "alone": True}, "yes yes no no no"),  # that only OpenStreetMap knows
    ({"way": "gravel road"}, "yes yes yes yes no"),  # for a short stretch
    ({"way": "earth road", "hard": 1.0}, "yes yes yes yes no"),  # gravel by now
    ({"way": "public road"}, "yes yes no no no"),  # a numbered state road
    ({"way": "river bank"}, "yes no yes no yes"),
    ({"way": "no path"}, "yes no yes no yes"),
    ({"way": "forest ride", "linked": True}, "yes yes yes no yes"),  # the map breaks it off there
    ({"way": "forest ride", "linked": True, "walked": "2025-05-01"}, "yes yes yes yes yes"),
    ({"ford": 4, "fords": (10.0,)}, "yes no no no no"),  # a river with no bridge
    ({"island": True}, "yes yes no no no"),
    ({"zones": 2}, "yes yes yes yes yes"),  # the user decides about closed zones
]


def test_which_ways_a_route_may_use():
    """Each kind of way alone, for each kind of route; and a way outside the park, one that leads up to a state road, and closed zones."""
    alone = [([(X + 500 * k, Y), (X + 500 * k, Y + 90)], facts) for k, (facts, _) in enumerate(WAYS)]
    here = _land([*alone, ([(X, Y + 5000), (X, Y + 5090)], {}), ([(X + 5000, Y + 90), (X + 5090, Y + 90)], {})])
    here.outline = box(X - 50, Y - 50, X + 10000, Y + 500)
    kinds = ("any", {}), ("access", {}), ("search", {}), ("search", {"wild": False}), ("forest", {})
    may = lambda k, shut=0: ["yes" if routes.graph(here, shut, w, **more).use[k] else "no" for w, more in kinds]  # noqa: E731
    for k, (facts, allowed) in enumerate(WAYS):
        assert may(k) == allowed.split(), facts
    for k in (len(WAYS), len(WAYS) + 1):
        assert may(k) == "yes yes no no no".split(), "beyond the park, or up to a state road"
    zone = next(k for k, (facts, _) in enumerate(WAYS) if "zones" in facts)
    assert may(zone, shut=2) == ["no"] * 5 and may(zone) == ["yes"] * 5, (
        "closed zones are left out if that is asked for, and only then"
    )


def test_the_ways_of_a_search_are_kept_with_the_park():
    """The next question gets them at once. Few are kept at a time, one part of the park among them, and none longer than the map itself."""
    ring = [(ARC["inner", k], {}) for k in range(12)]
    here, other = _land(ring), _land(ring)
    g = routes.graph(here, 0, "search")
    assert routes.graph(here, None, "search") is g and routes.graph(other, 0, "search") is not g
    assert len({id(routes.graph(here, *v)) for v in ((0, "any"), (0, "search"), (1, "search"))}) == 3
    there = [coords.Bounds(unit="between A and A", shape=box(X - r, Y - r, X + r, Y + r)) for r in (1500, 1501)]
    assert routes.graph(here, 0, "search", there[0]) is not routes.graph(here, 0, "search", there[1]), "not by its name"
    middle = coords.lat_lon(X, Y)[1]
    west, east = (routes.graph(here, 0, "search", coords.Bounds(**{side: middle})) for side in ("east", "west"))
    assert west is not east and east is routes.graph(here, 0, "search", coords.Bounds(west=middle))
    assert routes.graph(here, 0, "search") is g, "that of the whole park is still there"
    for shut in range(20):
        routes.graph(here, shut, "search")
    assert len(vars(here)["graphs"]) <= 5
    gone = [weakref.ref(one) for one in (here, here.network, g, east, *vars(here)["graphs"].values())]
    del here, g, west, east
    gc.collect()
    assert [ref() for ref in gone] == [None] * len(gone)


# ------------------------------------------------------------------------------------- a loop that the owner likes


def _at(k, r):
    """A point on a wheel: k twelfths round it, so many metres from the middle."""
    return X + r * np.cos(k * np.pi / 6), Y + r * np.sin(k * np.pi / 6)


INNER, OUTER = 950.0, 1200.0
ARC = {
    (ring, k): [_at(k + v / 6, r) for v in range(7)]
    for ring, r in (("inner", INNER), ("outer", OUTER))
    for k in range(12)
}
# Two other ways, from 2 to 3 and from 4 to 5.
BESIDE = [_at(v, INNER + r) for v, r in ((2, 0), (1.95, 70), (1.7, 17), (1.55, 70), (1.7, 140), (2.3, 140), (3, 0))]
ZIGZAG = [_at(4, INNER), *(_at(4 + v / 11, INNER + (275 if v % 2 else 15)) for v in range(1, 11)), _at(5, INNER)]


@functools.cache
def _wheel():
    """Two rings of paths, one round the other, with a spoke at each twelfth: a loop round the inner one can take the outer one for a piece.
    A marked trail runs along the inner ring from 8 on, and at 3 it is the wet bank of a river; there the outer one has four ditches. At 5 that
    has 105 m of gravel, and at 7 it is a clearing, with a path beside it. At 2 there is another way instead, which comes within 17 m of the
    inner ring, at 4 a zigzag, and at 8 and 10 nothing. An asphalt road leads up to 9."""
    bank = {**BANK, "wet": 1.0, "walked": "2025-05-01"}
    ways = [(ARC["inner", k], bank if k == 3 else TRAIL if k > 7 else {}) for k in range(12)]
    ways += [([_at(k, INNER), _at(k, OUTER)], {}) for k in range(12)] + [(BESIDE, {}), (ZIGZAG, {})]
    ways += [(ARC["outer", k], {"way": "forest ride"} if k == 7 else {}) for k in (0, 1, 6, 7, 9, 11)]
    ways += [([_at(7, OUTER), *(_at(7 + v / 10, OUTER + 130) for v in range(1, 10)), _at(8, OUTER)], {})]
    ways += [(ARC["outer", 5][:3], {}), (ARC["outer", 5][2:4], IDLE), (ARC["outer", 5][3:], {})]
    ways += [(ARC["outer", 3][k : k + 2], DITCH if k in (0, 2, 3, 5) else {}) for k in range(6)]
    return _land([*ways, ([_at(9.5, OUTER + 100), _at(9.5, OUTER + 400)], {"way": "paved road"})])


def _round_the_wheel(*out):
    """The loop round the inner ring, but at some of the twelfths on the outer one, or on the other way that is there."""
    line = []
    for k in range(12):
        line += [_at(k, INNER), *(BESIDE if k == 2 else ARC["outer", k])] if k in out else ARC["inner", k]
    return LineString([*line, line[0]])


def _led(wishes, *out, low=5000, high=9000, liked=True, **more):
    """At which twelfths a loop leaves the inner ring once it is as the owner wants it, and the line of it."""
    here = _wheel()
    nodes = mend.mend(here, _round_the_wheel(*out), wishes, low, high, liked, **more)
    if not nodes:
        return None, None
    line = routes.line_of(here.network, nodes)
    return [k for k in range(12) if line.distance(Point(ARC["inner", k][3])) > 1], line


def test_a_loop_that_the_owner_likes_changes_where_they_want_it():
    """And 300 m round these places, but nowhere else: at 6 it takes the outer ring, which is worse, and a third of it is on a marked trail,
    but they have seen that, and said that it is good. The page tells truly which wishes are met."""
    old, inner, outer = _round_the_wheel(6), *([ARC[ring, k][3] for k in range(12)] for ring in ("inner", "outer"))
    assert _led(mend.Wishes(), 6)[0] == [6]
    for wishes, there, met in (
        (mend.Wishes(away=[inner[1]]), {1}, [True]),
        (mend.Wishes(through=[outer[0]]), {0}, [True]),
        (mend.Wishes(through=[outer[0], outer[11]], away=[inner[1]]), {0, 1, 11}, [True] * 3),
        (mend.Wishes(through=[outer[5]]), {5}, [True]),  # a road with no house: they showed it themselves
        (mend.Wishes(through=[outer[7]]), {7}, [True]),  # over the clearing, though the path beside it is better
        (mend.Wishes(through=[outer[0], outer[3]]), {0}, [True, False]),  # the second one has too many ditches
        (mend.Wishes(away=[inner[10]]), set(), [False]),  # there is no other way
        (
            mend.Wishes(away=[inner[2]]),
            {2},
            [True],
        ),  # the other way there comes near its own path: rather that than none
        (mend.Wishes(away=[inner[1], inner[10]]), {1}, [True, False]),
    ):
        got, line = _led(wishes, 6)
        near = {(k + v) % 12 for k in there for v in (-1, 0, 1)}
        assert got and there <= set(got) and set(got) ^ {6} <= near and [v for _, v in wishes.met(old, line)] == met, (
            wishes,
            got,
        )
    spot = _at(9.5, OUTER + 90)
    out, line = _led(mend.Wishes(begin=spot), 6)
    assert {6, 9} <= set(out) and Point(line.coords[0]).distance(Point(spot)) < 150, (
        "led there from 340 m away, and begun there"
    )
    out, line = _led(mend.Wishes(longer=True), 6)
    assert 6 in out and line.length > 1.2 * old.length
    assert _led(mend.Wishes(away=[outer[6]]), 6, low=6500)[1].length >= 6500, "it does not get too short for that"
    assert _hooks(_led(mend.Wishes(away=[inner[4]]), 6)[1]) <= 0.3, "nor a zigzag"
    assert routes.pinched(_round_the_wheel(2, 6)), "a loop that no new one may be like, so near its own path"
    assert {0, 2, 6} <= set(_led(mend.Wishes(away=[inner[0]]), 2, 6)[0]), "but this one they have seen"
    here = _wheel()
    better = _led(mend.Wishes(), 6, liked=False)[1]
    assert (
        _score(here, _prices(here), _points(here, better)) > _score(here, _prices(here), _points(here, old)) + 0.01
    ), "another one gets better"


def test_a_mended_loop_keeps_to_its_place():
    """It stays in the part of the park and off the other loops, as every new one does; rather unchanged than not at all."""
    here, wishes = _wheel(), mend.Wishes(away=[ARC["inner", 1][3]])
    assert _led(wishes, 6)[0] == [1, 6]
    inside = coords.Bounds(
        unit="the wheel but for a corner",
        shape=box(X - 2000, Y - 2000, X + 2000, Y + 2000).difference(Point(_at(1.5, OUTER)).buffer(150)),
    )
    assert _led(wishes, 6, area=inside)[0] == [6]
    other = set(_pieces(here, LineString(ARC["outer", 1])).tolist())
    fits = routes.Apart(here.network, [other], 0.1)
    assert _led(wishes, 6, fits=fits)[0] == [6], "if a wish can't be met nothing changes elsewhere either"
    both = mend.Wishes(away=[ARC["inner", 1][3], ARC["inner", 0][3]])
    assert _led(both, 6, fits=fits)[0] == [0, 6], "of two wishes the one that can be met"
    alone = _land([(ARC["inner", k], {}) for k in range(12)] + [([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})])
    assert mend.mend(alone, _round_the_wheel(), mend.Wishes(longer=True), 5000, 9000, True), (
        "one that can't be longer stays"
    )


def test_a_good_loop_on_a_renewed_map():
    """It stays as it is until the map shows something on it that they never saw: gravel, or water with no bridge. A road that was on it
    when they said that it is good may stay, also if something else on it is to be changed."""
    river = {"ford": 4, "fords": (10.0,)}

    def led(said, hard=0.0, **wishes):
        ways = [(ARC["inner", k], said if k == 3 else {}) for k in range(12)]
        ways += [(ARC["outer", k], {}) for k in (3, 8)] + [([_at(k, INNER), _at(k, OUTER)], {}) for k in (3, 4, 8, 9)]
        here = _land([*ways, ([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})])
        nodes = mend.mend(here, _round_the_wheel(), mend.Wishes(**wishes), 5000, 9000, True, hard=hard)
        line = routes.line_of(here.network, nodes)
        return [k for k in range(12) if line.distance(Point(ARC["inner", k][3])) > 1]

    assert led({}) == [] and led(GRAVEL) == led(IDLE) == led(river) == [3]
    assert led(GRAVEL, hard=497) == led(IDLE, hard=497) == [] and led(river, hard=497) == [3]
    away = [ARC["inner", 8][3]]
    assert led(IDLE, hard=497, away=away) == [8] and led(IDLE, away=away) == [3, 8]


def test_a_refused_loop_does_not_come_back_with_a_small_detour():
    """A square with sides of 1 km, that goes 100 m out for 200 m of its way: nine tenths of it are the same."""
    square = [(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)]
    moved = LineString([(1, 1), (999, 1), (999, 999), (1, 999), (1, 1)])
    assert review._alike(moved, [LineString(square)]), "nor if a newer map has it a metre farther in"
    detour = LineString([*square[:3], (600, 1000), (600, 1100), (400, 1100), (400, 1000), *square[3:]])
    half = LineString([*square[:3], (700, 1000), (700, 500), (0, 500), (0, 0)])
    assert review._alike(detour, [LineString(square)]) and not review._alike(half, [LineString(square)])


def test_a_loop_drawn_on_an_older_map():
    """There a way ran 7 m beside where the map has it now: it is the same loop, and not one that has to change. One that is on no way of the
    map can't be mended."""
    old, turn = _round_the_wheel(6), lambda x, y: np.arctan2(y - Y, x - X) % (2 * np.pi)
    line = LineString(
        [
            (x + 7 * np.cos(a), y + 7 * np.sin(a)) if 1.1 < a / np.pi * 6 < 1.9 else (x, y)
            for x, y in old.coords
            for a in [turn(x, y)]
        ]
    )
    assert mend.mend(_wheel(), line, mend.Wishes(), 5000, 9000, True) and line.hausdorff_distance(old) > 6
    here, nodes = _wheel(), mend.mend(_wheel(), line, mend.Wishes(), 5000, 9000, True)
    assert _points(here, old) == _ordered(nodes[:-1])
    assert mend.mend(here, LineString([(x + 9000, y) for x, y in old.coords]), mend.Wishes(), 5000, 9000, True) is None


def test_how_much_of_a_loop_has_to_be_left():
    """A quarter of the inner ring is a good path, and all else of it a marked trail; the outer one is better there. That is another loop, not
    this one mended."""
    ways = [(ARC["inner", k], TRAIL if k >= 3 else {}) for k in range(12)] + [
        (ARC["outer", k], {}) for k in range(3, 12)
    ]
    ways += [([_at(k, INNER), _at(k, OUTER)], {}) for k in (0, 3)] + [
        ([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})
    ]
    here, away = _land(ways), mend.Wishes(away=[ARC["inner", 6][3]])
    for liked in (True, False):
        nodes = mend.mend(here, _round_the_wheel(), away, 5000, 9000, liked)
        line = nodes and routes.line_of(here.network, nodes)
        assert not line or mend.left(_round_the_wheel(), line) > 1 / 3


def test_whether_a_wish_is_met():
    """What the page tells the owner of a place: whether the way leads over it now, no longer runs there, or begins near it."""
    old, new = LineString([(0, 0), (1000, 0), (1000, 900)]), LineString([(0, 20), (600, 20), (1000, 0), (1000, 900)])
    for place, *met in (
        ((290, 20), True, True, True),
        ((290, 45), True, True, True),
        ((310, 55), False, True, False),
        ((1000, 500), True, False, False),
        ((1200, 500), False, False, False),
    ):
        assert mend.Wishes(through=[place], away=[place], begin=place).met(old, new) == [(place, v) for v in met], place


# ------------------------------------------------------------------------------------- routes that are saved, and ways through points


def test_a_saved_route_comes_back_as_it_was(monkeypatch, tmp_path):
    """With the way from the stop, and by the name that it always had: the owner's remarks and wishes go by that name."""
    monkeypatch.setattr(routes, "DATA", tmp_path)
    line = LineString([(X + 0.123, Y + 0.456), (X + 900, Y), (X + 900.26, Y + 700.51), (X + 0.123, Y + 0.456)])
    there = {
        "place": "bus stop Siin",
        "metres": 120,
        "off_forest_ways": 20,
        "points": [[X - 120.0, Y], [X + 0.1, Y + 0.5]],
    }
    whole = routes.Route("", "Kolgaküla loop by Kivi", ["Kolgaküla", "Kivi", "Kolgaküla"], line, there, (X - 120.0, Y))
    names = []
    for one in (
        whole,
        *(routes.replace(whole, **{k: None for k in some}) for some in (["car"], ["access"], ["access", "car"])),
    ):
        saved = routes.save(one)
        read = routes.read(saved.id)
        assert (read.name, read.via, read.access, read.car) == (one.name, one.via, one.access, one.car)
        assert read.line.equals(saved.line) and read.line.hausdorff_distance(line) < 0.01 and read.is_loop
        names.append(saved.id)
    assert names == ["kolgakula-3km-" + mark for mark in ("8d772", "aee67", "7d3ca", "0b3bb")], "as on 2026-12-24"


def test_the_way_to_the_start_runs_along_a_loop():
    """Such a loop is not offered from there: one would walk the same ground twice. Where the two only meet at the start it is fine."""
    loop = LineString([(X, Y), (X + 1000, Y), (X + 1000, Y + 800), (X, Y + 800), (X, Y)])
    there = lambda *points: {"points": [(X + x, Y + y) for x, y in points]}  # noqa: E731
    assert not routes._touches(loop, None) and not routes._touches(loop, there((-300, -200), (0, 0)))
    assert routes._touches(loop, there((-300, -200), (-5, 300), (-5, 100), (0, 0))), "5 m beside it for 200 m"
    assert routes._touches(loop, there((500, -300), (500, 0), (500, 900), (0, 900), (0, 800))), "right over it"


def _one_ring(**said):
    """A round loop of 6 km, and a bus stop beside it with two ways there: 300 m through a closed zone, and 677 m round that."""
    ring, (x, y) = [*_circle(), _circle()[0]], (X + 6000 / 2 / np.pi, Y)
    ways = [(ring[k : k + 11], said) for k in range(0, 240, 10)] + [
        ([(x + 300, y), (x + 400, y)], {"way": "public road"})
    ]
    ways += [
        ([(x, y), (x + 300, y)], {"zones": 1}),
        ([(x, y), (x + 60, y + 30), (x + 60, y + 200), (x + 300, y + 200), (x + 300, y)], {}),
    ]
    zone = park.Zone("Lahemaa RP, Siin skv", park.ALL_YEAR, "", box(x + 100, y - 50, x + 200, y + 50))
    return _land(ways, [zone]), [park.Place("Peatus", "bus stop", "bus stop", x + 300, y)]


def test_where_the_car_may_stand():
    """Up to 500 m from the loop; and for one who wants mapped ways only, not behind a gap in a clearing."""
    x, y = _at(0, INNER)
    for metres, said, wild, found in (
        (300, {}, True, 1),
        (480, {}, True, 1),
        (620, {}, True, 0),
        (300, {"way": "forest ride", "linked": True}, True, 1),
        (300, {"way": "forest ride", "linked": True}, False, 0),
        (300, {}, False, 1),
    ):
        road = [([(x, y), (x + metres, y)], said), ([(x + metres, y), (x + metres + 100, y)], {"way": "public road"})]
        here = _land([(ARC["inner", k], {}) for k in range(12)] + road)
        rings = routes.graph(here, 0, "search", wild=wild).rings(5000)
        assert len(routes._by_car(here, 0, rings, None, wild)) == found, (metres, said, wild)


def test_the_way_to_the_start_keeps_out_of_closed_zones_too():
    """If the user wants none; else it takes the shorter way."""
    here, start = _one_ring()
    for avoid, metres in ((False, 300), (True, 677)):
        found, tried = routes.search(here, None, start, 5, 7, 0.25, 0, 1, avoid_closed=avoid, store=False)
        assert [(r.access["metres"], round(r.line.length, -2)) for r in found] == [(metres, 6000)], tried


def test_a_better_way_that_runs_along_the_way_to_the_start(monkeypatch):
    """The outer ring has many sights, but the path from the bus stop runs right beside it: the loop stays as it was found."""
    x, y = _at(1, OUTER + 4)
    ways = [(ARC["inner", k], {}) for k in range(12)] + [([_at(k, INNER), _at(k, OUTER)], {}) for k in (1, 2)]
    ways += [(ARC["outer", 1], {"sights": tuple(range(1, 9))}), ([_at(0, INNER), (x, y)], {})]
    here = _land([*ways, ([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})])
    stop = park.Place("Peatus", "bus stop", "bus stop", x, y)
    found, tried = routes.search(here, None, [stop], 5, 8, 0.25, 0, 1, store=False)
    assert [round(r.line.length, -1) for r in found] == [round(_round_the_wheel().length, -1)], tried


def test_km_of_other_ground_that_the_user_allows():
    """Half a kilometre of gravel, where no house asks for it: the only loop there is found if so much is allowed."""
    here = _land(
        [(ARC["inner", k], IDLE if k == 3 else {}) for k in range(12)]
        + [([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})]
    )
    many = [len(routes.search(here, None, [], 5, 7, 0.25, km, 1, store=False)[0]) for km in (0, 0.4, 0.5, 2)]
    assert many == [0, 0, 1, 1]


def test_the_answer_says_why_nothing_fits():
    """So that the agent relaxes the right limit."""
    for said, why in ((TRAIL, MARKED), (DOUBT, ONE_MAP), (BANK, SOFT)):
        here, start = _one_ring(**said)
        found, tried = routes.search(here, None, start, 5, 7, 0.25, 0, 1, store=False)
        assert not found and "dropped: " in tried and tried.endswith(why)


def test_ways_through_points(monkeypatch, tmp_path):
    """Over a path rather than a road, also if that is five times as far; not over a state road that one can go round; back by another
    way; and a place beside the way from the car is near the route."""
    monkeypatch.setattr(routes, "DATA", tmp_path)
    place = lambda x, y: park.Place(f"{x},{y}", "point", "point", X + x, Y + y)  # noqa: E731
    way = lambda *points: [(X + x, Y + y) for x, y in points]  # noqa: E731
    here = _land(
        [
            (way((0, 0), (700, 0)), {"way": "gravel road"}),
            (way((0, 0), (0, 1600), (700, 1600), (700, 0)), {}),
            *((way(a, b), {}) for a, b in itertools.pairwise([(700, 0), (1000, 0), (1300, 0), (1700, 0)])),
            (way((700, 0), (700, -300), (1700, -300), (1700, 0)), {}),
            *(
                (way(a, b), {"way": "public road", "road": "1 Siit-Sinna"})
                for a, b in itertools.pairwise(
                    [(1000, 500), (1000, 0), (1000, -100), (1300, -100), (1300, 0), (1300, 500)]
                )
            ),
            (way((1700, 0), (2700, 0)), {}),
            (way((1700, 0), (1700, 700), (2700, 700), (2700, 0)), {}),
            (way((2700, 0), (3000, 0)), {"way": "gravel road"}),
            (way((3000, 0), (3000, 500)), {"way": "public road", "road": "2 Siit-Tagasi"}),
        ]
    )
    over, round_ = (
        routes.plot(here, [place(*a), place(*b)])[0].line.length for a, b in (((0, 0), (700, 0)), ((700, 0), (1700, 0)))
    )
    assert (round(over), round(round_)) == (3900, 1600), "over the path, and round the state road"
    there_and_back, _ = routes.plot(here, [place(1700, 0), place(2700, 0), place(1700, 0)])
    assert there_and_back.line.is_simple and round(there_and_back.line.length) == 3400
    r, gaps = routes.plot(here, [place(2850, 30), place(1700, 0)], car=place(2990, 5))
    assert (
        r.car == (X + 3000, Y)
        and r.access["metres"] == r.access["off_forest_ways"] == 300
        and round(r.line.length) == 3400
    )
    assert gaps == pytest.approx([30, 0], abs=1)


# ------------------------------------------------------------------------------------- searches


@functools.cache
def _asked(seed, low, high, count, near=None, start=None, **limits):
    """A search on a made-up country: the country, what its ways cost by `_prices`, the loops that it offers, and the points of each."""
    here = _country(seed)
    place = lambda at: park.Place("here", "point", "point", X + at[0], Y + at[1])  # noqa: E731
    found, tried = routes.search(
        here, None, [place(start)] if start else [], low, high, limits.pop("marked", 0.25), 0, count, max_doubt=limits.pop("doubt", 0.25),
        min_soft=limits.pop("soft", 0.5), near=near and place(near), store=False,
    )  # fmt: skip
    return here, _prices(here), found, [_points(here, r.line) for r in found], tried


def _changes(here, use, price, nodes):
    """Every loop that differs from one in one piece: for each two of its crossings the cheapest way outside it. Counted plainly."""
    net, on = here.network, np.zeros(len(here.network.nodes), bool)
    on[nodes] = True
    rest = use.copy()
    rest[[net.between[pair] for pair in itertools.pairwise(nodes)]] = False
    e, many = np.flatnonzero(rest), np.bincount(net.ends[use].ravel(), minlength=len(on))
    rows, columns, cost = np.r_[net.ends[e].T.ravel()], np.r_[net.ends[e][:, ::-1].T.ravel()], np.r_[price[e], price[e]]
    ring = nodes[:-1]
    crossings = [k for k, v in enumerate(ring) if many[v] > 2]
    for i in crossings:
        out = ~on[rows] | (rows == ring[i])  # it touches the loop at its end, but does not go on from there
        far, before = dijkstra(
            csr_matrix((cost[out], (rows[out], columns[out])), shape=(len(on),) * 2),
            indices=ring[i],
            return_predecessors=True,
        )
        for j in crossings:
            if i != j and np.isfinite(far[ring[j]]):
                way = [ring[j]]
                while way[-1] != ring[i]:
                    way.append(int(before[way[-1]]))
                yield _ordered(way[:0:-1] + (ring[j:] + ring[:i] if j > i else ring[j:i]))


ASKED = (
    ((1, 5, 9, 6), {}),
    ((1, 5, 9, 4), {"near": (2000, 1500)}),
    ((3, 4, 8, 3), {"start": (4000, 5000)}),
)  # over the land, near a place, from a point


def _worth(asked, more, r, nodes, here, price, hooks=True):
    """What a loop that was asked for so is worth: a way to the start and land between it and the place that it should be near take off."""
    at = np.add(more["near"], (X, Y)) if "near" in more else None
    away = 0 if at is None else 4 * np.hypot(*(here.network.nodes[nodes] - at).T).min()
    return _score(here, price, nodes, r.access["metres"] if r and r.access else 0, away, hooks)


def test_what_a_good_loop_is():
    """The prices of all ways, and the score by which loops are chosen and made better, are those written down here.
    Counted anew from what the land is made of: a weight that changes makes the loops worse, and nothing else would tell."""
    for seed in (1, 2):
        here = _country(seed)
        assert routes.prices(here.network) == pytest.approx(_prices(here), rel=1e-6)
    for asked, more in ASKED:
        here, price, found, points, tried = _asked(*asked, **more)
        assert len(found) == asked[-1], tried
        for r, nodes in zip(found, points):
            assert r.score == pytest.approx(_worth(asked, more, r, nodes, here, price), abs=0.005), r.name


def test_no_offered_loop_has_a_detour():
    """No other way for a piece of it makes a loop better by the score, the rules and beside the other loops: tried one by one, with nothing
    of what makes loops better in the program itself."""
    for asked, more in ASKED[:2]:
        here, price, found, points, _ = _asked(*asked, **more)
        net, use = here.network, routes.graph(here, 0, "search").use
        sets = [{net.between[pair] for pair in itertools.pairwise(nodes)} for nodes in points]
        metres = lambda some: net.length[list(some)].sum()  # noqa: E731
        for k, (r, nodes) in enumerate(zip(found, points)):
            now, tried = r.score + 0.05, 0
            for other in _changes(here, use, price, nodes):
                mine, tried = {net.between[pair] for pair in itertools.pairwise(other)}, tried + 1
                if (
                    not 1000 * asked[1] <= metres(mine) <= 1000 * asked[2]
                    or _worth(asked, more, None, other, here, price, hooks=False) < now
                ):
                    continue
                if any(metres(mine & v) > 0.5 * min(metres(mine), metres(v)) for v in sets[:k] + sets[k + 1 :]):
                    continue
                if _worth(asked, more, None, other, here, price) > now:
                    assert routes.Rules().fault(net, other), (r.name, k)
            assert tried > 100


def test_the_best_loop_comes_first(monkeypatch):
    """Also if it has become the best one only by the last look."""
    seen = []

    def last_look(self, one, others, rules):
        seen.append(one)
        return one._replace(value=one.value + 9 * (len(seen) == 3))

    monkeypatch.setattr(routes._Loops, "polished", last_look)
    found, _ = routes.search(_country(1), None, [], 5, 9, 0.25, 0, 3, store=False)
    assert [r.score for r in found] == [seen[k].found.score for k in (2, 0, 1)]


def test_as_many_and_as_good_loops_as_before():
    """By the count of this test, not by the program's own. The numbers are what it found on 2026-12-24, less what they differ by
    if other points are taken to begin with; a search that finds more may raise them."""
    for (asked, more), least in zip(ASKED, (13.3, 6.75, 3.25)):
        here, price, found, points, tried = _asked(*asked, **more)
        worth = [_worth(asked, more, r, nodes, here, price) for r, nodes in zip(found, points)]
        assert len(found) == asked[-1] and sum(worth) > least, (asked, more, [round(v, 2) for v in worth])


def test_loops_grown_from_small_rings():
    """How the page finds its loops: around small rings of ways, larger and larger, and then by the rules. There is no chance in this, so the
    numbers are just those of 2026-12-25; if it gets better, raise them."""
    for seed, many, least in ((2, 13, 14.43), (3, 11, 10.37)):
        here, worth = _country(seed), {}
        g, price = routes.graph(here, 0, "search"), _prices(here)
        links = routes.as_links(here, g.use, g.cost)
        routes.Rules().judge(links)
        for ring in loops.rings(links)[::4]:
            if ring := loops.grow(links, ring, [(5000, 7000)])[0]:
                if ring := loops.Better(links, 5000, 7000).settle(ring):
                    nodes = _ordered(links.nodes(ring)[:-1])
                    worth[tuple(nodes)] = _score(here, price, nodes)
        best = sorted(worth.values(), reverse=True)
        assert len(best) >= many and sum(best[:6]) >= least, (seed, [round(v, 2) for v in best])


def test_limits_that_a_caller_sets():
    """For marked trails, doubtful ways and good ground, by what the land is made of: half of what loops have there if nobody asks for less."""
    here, _, _, usual, _ = _asked(1, 5, 9, 6)
    f, kind, metres = here.facts, here.facts["way"], here.network.length
    share = {
        "marked": f["marked"] > 0.5,
        "doubt": (f["known"] < 0.6) & (f["marked"] < 0.5) & (f["walked"] == "") & ~np.isin(kind, park.WILD),
        "soft": ~np.isin(kind, ["path", "earth road", "forest ride", "ridge"]) | (f["forest"] < 0.5),
    }  # "soft" is what is not good ground

    def part(name, nodes):
        e = [here.network.between[pair] for pair in itertools.pairwise(nodes)]
        return np.average(share[name][e], weights=metres[e])

    most = {name: max(part(name, nodes) for nodes in usual) / 2 for name in share}
    assert min(most.values()) > 0.02, most
    for some in (("marked",), ("doubt", "soft")):
        _, _, found, points, tried = _asked(
            1, 5, 9, 1, **{name: 1 - most[name] if name == "soft" else most[name] for name in some}
        )
        assert found, tried
        for name in some:
            assert max(part(name, nodes) for nodes in points) <= most[name] + 1e-6, name


def test_the_same_points_to_begin_with():
    """The same question gives the same answer, also where nobody names a place: then the search begins at points taken by chance, but always
    the same ones."""
    here = _country(1)
    rings = routes.graph(here, 0, "search").rings(5000)
    some = [routes.everywhere(here.network, rings, 300, 40) for _ in "ab"]
    assert some[0] == some[1] and 20 < len(set(some[0])) < 40


def _all_loops(here, use, low, high):
    """Every loop between two lengths on a small land, by its nodes: from each crossing on over crossings with a higher number."""
    net, beside, steps, out = here.network, {}, {}, set()
    for e in np.flatnonzero(use):
        for a, b in (net.pairs[e], net.pairs[e][::-1]):
            beside.setdefault(a, []).append((b, net.metres[e]))
    while (dead := next((v for v in beside if len(beside[v]) < 2), None)) is not None:
        for after, _ in beside.pop(dead):
            beside[after] = [w for w in beside[after] if w[0] != dead]
    for v in (v for v in beside if len(beside[v]) > 2):
        for w, metres in beside[v]:  # from crossing to crossing
            way = [v, w]
            while len(beside[way[-1]]) == 2:
                w, more = next(s for s in beside[way[-1]] if s[0] != way[-2])
                way.append(w)
                metres += more
            steps.setdefault(v, []).append((way, metres))

    def go(way, metres):
        for step, more in steps[way[-1]]:
            if metres + more <= high and step[-1] == way[0]:
                if metres + more >= low and not set(step[1:-1]) & set(way):  # else back on the same way
                    out.add(tuple(_ordered([*way, *step[1:-1]])))
            elif metres + more <= high and step[-1] > way[0] and step[-1] not in way:
                go([*way, *step[1:]], metres + more)

    for first in steps:
        go([first], 0.0)
    return [list(v) for v in out]


def test_a_short_way_out_and_back_is_a_hook():
    """120 m out and back, 30 m apart, on a rectangle of 900 by 600 m: 270 m of 3.2 km, and some metres on both sides."""
    spur = [(430, 600), (430, 720), (400, 720), (400, 600)]
    corners = np.array([(0, 0), (900, 0), (900, 600), (0, 600), (0, 0)], dtype=float)
    share = lambda points: loops.hooks(*loops.evenly(np.array(points, dtype=float)))  # noqa: E731
    assert share(corners) < 0.02 and 0.1 < share([*corners[:3], *spur, *corners[3:]]) < 0.2


def test_the_worth_of_a_loop_does_not_depend_on_where_it_begins():
    """Nor on the way round. Until 2026-12-25 its share in hooks did, so that the last look could pass over a better way."""
    here = _country(5, 6, gaps=0.2, roads=False)
    g = routes.graph(here, 0, "search")
    links = routes.as_links(here, g.use, g.cost)
    some = [links.ring(nodes) for nodes in _all_loops(here, g.use, 3000, 5000)[::10]]
    hooked = [ring for ring in some if ring and 0 < links.bent(ring) < loops.BENT]
    assert len(hooked) > 10
    for ring in hooked:
        turned, worth = (
            [[*ring[k:-1], *ring[: k + 1]] for k in range(1, len(ring) - 1)] + [ring[::-1]],
            links.worth(ring),
        )
        for one in turned:
            assert links.worth(one) == pytest.approx(worth, abs=1e-9)
            links.hooked.clear()  # else it is only remembered
            assert links.worth(one) == pytest.approx(worth, abs=1e-9)


@pytest.mark.parametrize("side, seed", [(5, 3), (5, 5), (5, 8), (6, 5), (6, 9)])
def test_the_best_loops_of_small_land(side, seed):
    """Where every loop can be tried: the best one that keeps the rules is offered, then the best of those that share less than half with it,
    and so on, as many as there are."""
    here = _country(seed, side, gaps=0.2, roads=False)
    net, g, price = here.network, routes.graph(here, 0, "search"), _prices(here)
    low, high = 3000, 5000 if side == 5 else 4500
    best, metres = [], lambda some: net.length[list(some)].sum()  # noqa: E731
    for worth, nodes in sorted(
        ((_score(here, price, nodes), nodes) for nodes in _all_loops(here, g.use, low, high)), reverse=True
    ):
        mine = {net.between[pair] for pair in itertools.pairwise(nodes)}
        if (
            len(best) < 3
            and all(metres(mine & v) <= 0.5 * min(metres(mine), metres(v)) for _, v in best)
            and not routes.Rules().fault(net, nodes)
        ):
            best.append((worth, mine))
    found, tried = routes.search(here, None, [], low / 1000, high / 1000, 0.25, 0, 3, store=False)
    assert best and [r.score for r in found] == pytest.approx([worth for worth, _ in best], abs=0.005), tried


# ------------------------------------------------------------------------------------- a page


SPANS = (2.5, 3.5), (3.5, 5)


def _together(some, one):
    """Metres of a loop that run beside each of some others, from the lines alone: within 15 m, at an angle of less than 45 degrees."""
    at = np.arange(5, one.length, 10.0)
    here, way = shapely.line_interpolate_point(one, at), coords.along(one, at + 4) - coords.along(one, at - 4)
    out = []
    for line in some:
        near = shapely.line_locate_point(line, here)
        its = coords.along(line, np.minimum(near + 4, line.length)) - coords.along(line, np.maximum(near - 4, 0))
        flat = np.abs((way * its).sum(1)) > np.hypot(*way.T) * np.hypot(*its.T) * np.cos(np.pi / 4)
        out.append(10.0 * (flat & (shapely.distance(line, here) < 15)).sum())
    return np.array(out)


@functools.cache
def _page(processes=0, pieces=8, stay=(), more=(), refused=()):
    """The loops of a page on a made-up country, found by so many processes (0: by this one), beside some that are there already."""
    here = _country(2, 12, gaps=0.05, bad=0.3)
    alone = SimpleNamespace(map=lambda work, some, chunksize=1: [work(one) for one in some])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(review.places, "part", lambda *_: coords.Bounds())
        m.setattr(review, "PIECES", pieces)
        many = lambda: review._processes(processes)  # noqa: E731
        m.setattr(review, "_workers", many if processes else lambda: contextlib.nullcontext(alone))
        land = review.Land(here, "here")
        land.refused = list(refused)
        found = review.one_set(land, SPANS, stay=list(stay), more=list(more))
    here.shared = land.shared
    return here, found


def _ways_of(here, found):
    return [frozenset(_pieces(here, r.line).tolist()) for r in found]


def test_loops_of_a_page_do_not_repeat_each_other():
    """Of two at most a fifth of the shorter one is on the way of the other, and half of each is on no other at all; by the lines alone."""
    here, found = _page()
    most = []
    for line in (r.line for r in found):
        others = [r.line for r in found if r.line is not line]
        share, longer = _together(others, line) / line.length, np.array([v.length >= line.length for v in others])
        most.append(share[longer].max(initial=0))
        assert most[-1] < 0.23 and share.sum() < 0.53
        assert 2500 <= line.length <= 5000 and not routes.meets_itself(line)
    assert len(found) >= 10 and max(most) > 0.1
    assert review.Beside(here.shared, found).too_much() == 0, "to the metre, and along either of two"


def test_no_loop_of_a_page_has_a_detour():
    """No other way for a piece of it makes one better by the score, the rules and beside the others, with room to spare: tried one by one,
    and counted plainly. The page would be nearly as good without the last look, and nobody would know."""
    here, found = _page()
    net, use, price = here.network, routes.graph(here, 0, "search", coords.Bounds()).use, _prices(here)
    tried = 0
    for k, r in enumerate(found):
        now, others = _score(here, price, _points(here, r.line)), found[:k] + found[k + 1 :]
        assert r.score == pytest.approx(now, abs=0.005)
        fits = routes.Rules(fits=review.Beside(here.shared, others, 0.9))
        for other in _changes(here, use, price, _points(here, r.line)):
            metres, tried = net.length[loops.steps(net, other)].sum(), tried + 1
            if 2500 <= metres <= 5000 and _score(here, price, other) > now + 0.05:
                assert fits.fault(net, other), (r.name, k)
    assert tried > 1000


def test_the_last_look_minds_the_other_loop_too(monkeypatch):
    """A loop that stays has a zigzag of 1111 m beside a straight way of 960 m. That is more than a fifth of it, but not of the longer
    loop over the straight way, which has the sights: the choice refuses that one, and the last look must not lead another one there."""
    zigzag = [(24 * i, 7 * (-1) ** i + 10) for i in range(41)]
    there = [*zigzag, (1250, 930), (480, 1650), (-290, 930), zigzag[0]]
    other = [(0, 0), (960, 0), (1530, -1110), (480, -1870), (-570, -1110), (0, 0)]
    at = lambda points: [(X + x, Y + y) for x, y in points]  # noqa: E731
    ways = [(at(pair), {}) for pair in itertools.pairwise(there)] + [(at(other[1:]), {})]
    ways += [
        (at(other[:2]), {"way": "earth road", "sights": (1, 2, 3, 4)}),
        (at([(0, 0), (200, -80), (760, -80), (960, 0)]), {}),
    ]
    here = _land([*ways, (at([(-300, 0), (-500, 0)]), {"way": "paved road"})])
    monkeypatch.setattr(review.places, "part", lambda *_: coords.Bounds())
    land = review.Land(here, "here")
    stay, best = (routes.as_route(here, _points(here, LineString(at(some)))) for some in (there, other))
    assert review.Beside(land.shared, [stay], review.STRICTER)(loops.steps(here.network, best.nodes)), (
        "by itself it fits"
    )
    assert review.Beside(land.shared, [stay, best]).too_much() > 0, "but not by the other one"
    found = review.one_set(land, ((5, 7),), stay=[stay])
    assert len(found) == 2 and review.Beside(land.shared, found).too_much() == 0


def test_the_same_page_whoever_does_the_work():
    """In one process or in three, whichever of them is done first: the same loops, in the same order and at the same points."""
    here, found = _page()
    for processes in (1, 3):
        assert [r.nodes for r in _page(processes)[1]] == [r.nodes for r in found]
    assert set(_ways_of(here, _page(pieces=4)[1])) & set(_ways_of(here, found)), "the land is cut otherwise"


def test_a_page_goes_on_from_the_loops_that_there_are():
    """What the owner likes stays as it is. What they did not refuse is there again as the same loop, by its name, also if it was led the
    other way round; so it keeps its number and what was said of it. What they refused does not come back."""
    here, found = _page()
    named = [routes.replace(r, id=f"x-{k}", nodes=(), line=r.line.reverse()) for k, r in enumerate(found)]
    stay, more, bad = named[:2], named[2:-1], found[-1]
    _, again = _page(stay=_Once(stay), more=_Once(more), refused=_Once([bad.line]))
    assert again[:2] == stay
    kept = {r.id for r in again if r.id}
    assert len(kept) >= len(named) - 2 and all(r in named for r in again if r.id)
    assert len(set(_ways_of(here, again))) == len(again), "none is there twice"
    assert not any(review._alike(r.line, [bad.line]) for r in again)


class _Once(tuple):
    """Routes for `_page`, which tells two such lists apart by what they are and not by what is in them."""

    __hash__ = object.__hash__

    def __eq__(self, other):
        return self is other


def test_a_page_with_one_loop():
    """Nothing is beside it, and nothing is on land where no loop fits."""
    here = _land([(ARC["inner", k], {}) for k in range(12)] + [([_at(0, 3000), _at(0, 3300)], {"way": "paved road"})])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(review.places, "part", lambda *_: coords.Bounds())
        land = review.Land(here, "here")
        (one,) = review.one_set(land, ((5, 7),))
        assert one.line.length == pytest.approx(_round_the_wheel().length, rel=0.01)
        assert review.one_set(land, ((9, 12),)) == [] and review.one_set(land, ((9, 12),), more=[one]) == [one]
        m.setattr(review.places, "part", lambda *_: None)
        with pytest.raises(routes.NoRoute, match="Name a part of the park"):
            review.Land(here, "here")
