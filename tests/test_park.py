"""Tests on the real downloaded park. Skipped until `estonian-hiking-trails-mcp refresh` has run."""

import asyncio
import datetime as dt
import functools
import itertools
import json
import pickle
import re
import time

import numpy as np
import pytest
import shapely
from mcp import Client
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from estonian_hiking_trails_mcp import checks, coords, land, output, places, routes, server, services, witness
from estonian_hiking_trails_mcp import park as parks
from estonian_hiking_trails_mcp.park import WAY_NAMES

pytestmark = pytest.mark.skipif(not (parks.DATA / "park.pickle").exists(), reason="no local copy of the park")
MAY, OCTOBER = dt.date(2027, 5, 1), dt.date(2027, 10, 2)

# Protection rules of Lahemaa, RT I, 05.07.2023, 83: § 11 and § 16 (2). If this fails, the rules or the data changed:
# read the rules again, and correct the texts in server.py too.
SEASONS = {
    "Esku": "all year",
    "Remnispea": "all year",
    "Loosaarte": "1 Apr to 15 Jul",
    "Saartneeme": "1 Apr to 15 Jul",
    "Ulkkari": "1 Apr to 15 Jul",
    "Älvi": "1 Apr to 15 Jul",
    "Reiemäe": "15 Mar to 31 Aug",
    "Koolimäe": "15 Feb to 31 Jul",
    "Metsaveere": "15 Feb to 31 Jul",
    "Rüütli": "15 Feb to 31 Jul",
    "Laviku": "1 Feb to 30 Jun",
    "Loobu": "1 Feb to 30 Jun",
    "Põhjakalda": "1 Feb to 30 Jun",
    "Suursoo": "1 Feb to 30 Jun",
    "Hara soo": "1 Feb to 31 Aug",
}


@pytest.fixture(scope="module")
def park():
    return parks.load()


# What agents may ask for. Each question is asked once, and every rule is held against all the loops that come of them.
ASKED = {
    **{f"between {a} and {b}": {} for a, b in (("Kolga", "Kotka"), ("Kotka", "Nõmmeveski"), ("Loksa", "Viinistu"))},
    **{
        f"near {place}": {}
        for place in ("59.58178,25.88363", "Vatku küla", "Joaveski", "Kotka", "Kolgaküla", "Vihasoo")
    },
    "near 59.5360,25.6845": {},
    "near Hara soo": {},  # fens, and low ridges between them
    "parking Altja": {"low": 5},
    "parking any": {"low": 8, "high": 15, "count": 3, "max_marked": 0.4, "avoid_closed": True},
    "parking Käsmu": {"low": 7, "high": 12, "count": 3, "max_marked": 0.4, "avoid_closed": True, "day": OCTOBER},
    "parking 59.48275,25.67385": {"low": 5, "count": 3, "max_marked": 0.4, "avoid_closed": True, "day": MAY},
    "start any": {"low": 8, "high": 12, "count": 3, "max_marked": 0.4, "avoid_closed": True},
    "start Muike": {"low": 6, "high": 12, "count": 3, "max_marked": 0.4, "avoid_closed": True, "day": MAY},
    "start Viru raba": {"low": 5, "count": 3, "max_marked": 0.4, "avoid_closed": True},
}


@functools.cache
def _offered(question, low=4, high=9, count=8, day=None, max_marked=0.25, **more) -> tuple[list[routes.Route], str]:
    """The loops for a question: "between" or another part of the park, "near" a place, or by its "start" or "parking"."""
    park, (kind, _, place), begin = parks.load(), question.partition(" "), []
    if kind in ("start", "parking"):
        begin, more = (
            getattr(places, {"start": "starts"}.get(kind, kind))(park, place),
            more | {"car": kind == "parking"},
        )
    elif kind == "near":
        more |= {"near": places.locate(park, place)}
    else:
        more |= {"area": places.part(park, question)}
    return routes.search(park, day, begin, low, high, max_marked, 0, count, **more)


def _every(*kinds) -> list[tuple[str, routes.Route]]:
    """All the loops of `ASKED`, or those of some kinds of questions."""
    some = [question for question in ASKED if not kinds or question.startswith(kinds)]
    return [(question, r) for question in some for r in _offered(question, **ASKED[question])[0]]


@pytest.fixture(autouse=True)
def elsewhere(monkeypatch, tmp_path):
    """Routes made by tests go to a temporary folder."""
    monkeypatch.setattr(routes, "DATA", tmp_path)


def test_zones_agree_with_the_rules(park):
    found = {m[1]: z.season for z in park.zones if (m := re.match(r"Lahemaa RP, (.+?) (?:skv|loodusres)", z.name))}
    assert found == SEASONS


def test_the_saved_network_is_not_out_of_date(park):
    """What the program uses is what it would build now. Else FORMAT in park.py was not raised after a change, and the program goes on
    with the network of the earlier code until the map is renewed. Links that the owner keeps may differ a little."""
    try:
        made_by, saved = pickle.loads((parks.DATA / "park.pickle").read_bytes())
    except Exception:  # of an older version, or broken off
        made_by = None
    if made_by != parks.FORMAT:
        pytest.skip("the program builds it again at its next start")
    shut = lambda p: sorted((z.name, z.season, round(z.shape.area)) for z in p.zones)  # noqa: E731
    assert shut(park) == shut(saved), "closed zones"
    for flag in ("zones", "ford", "yard", "field", "behind", "broken", "island", "surfaced", "good", "private"):
        here, there = (p.network.length[getattr(p.network, flag) > 0].sum() for p in (park, saved))
        assert here == pytest.approx(there, rel=0.02, abs=300), f"km with {flag}"
    for number, name in enumerate(WAY_NAMES):
        here, there = (p.network.length[p.network.way == number].sum() for p in (park, saved))
        assert here == pytest.approx(there, rel=0.03, abs=500), f"km of {name}"
    here, there = (np.quantile(routes.prices(p.network) / p.network.length, (0.1, 0.5, 0.9)) for p in (park, saved))
    assert here == pytest.approx(there, rel=0.02), "what a metre costs"


def test_network_is_sound(park):
    net = park.network
    first = np.array([line.coords[0] for line in net.lines])
    last = np.array([line.coords[-1] for line in net.lines])
    assert max(np.abs(net.nodes[net.ends[:, k]] - tip).max() for k, tip in ((0, first), (1, last))) < 0.6
    assert net.length.max() <= 100.01 and len({tuple(sorted(e)) for e in net.pairs}) == len(net.pairs)
    ride, wild = net.way == WAY_NAMES.index("forest ride"), np.isin(net.way, [WAY_NAMES.index(w) for w in parks.WILD])
    inside = shapely.covered_by(net.lines, park.outline)
    assert 1400 < net.length[~ride & ~wild & ~net.own & inside].sum() / 1000 < 1600
    assert net.length[ride & inside].sum() > 700_000, "the live layer of rides has only one in four of them"
    assert len(routes.graph(park, None, "any").nodes) / len(net.nodes) > 0.9, "most of the network hangs together"
    g = routes.graph(park, None, "forest")
    size = np.bincount(g.block[g.block >= 0], net.length[g.block >= 0])
    assert (size > 5000).sum() > 30 and size.sum() > 1_800_000, "loops on forest ways alone exist in many areas"
    assert net.length[net.way == routes.FREE].sum() > 290_000, "links from one way to the next"
    middle = shapely.line_interpolate_point(net.lines[:, None], [0.1, 0.5, 0.9], normalized=True)
    i, j = net.index.query(middle[:, 1], predicate="dwithin", distance=0.5)
    i, j = i[i != j], j[i != j]
    i = i[(shapely.distance(middle[i], net.lines[j][:, None]) < 0.5).all(1) & (net.length[i] > 3)]
    double = np.unique(i[net.good[i]])
    assert net.length[double].sum() < 4000, "ways that share a path are there once: a loop needs two ways"


@pytest.fixture(scope="module")
def other_ground(park):
    """From the raw data: 2 m to each side of every road of asphalt, stone or gravel, and the shapes of the forest."""
    lines, props = parks._read("roads")
    hard = lines[[p["teekate_tekst"] not in ("Pinnas", "Puit", "Muu") for p in props]]
    hard = shapely.union_all(shapely.buffer(hard, 2.0))
    return hard, shapely.STRtree(parks._read("forests")[0]), shapely.STRtree(parks._read("wetlands")[0])


@pytest.fixture(scope="module")
def hard_in_osm():
    """From the raw answer: 2 m to each side of every way that OpenStreetMap says is asphalt, gravel or compacted."""
    ways = json.loads((parks._layers() / "osm.json").read_bytes())["elements"]
    said = [w for w in ways if w["tags"].get("surface") in ("asphalt", "paved", "gravel", "fine_gravel", "compacted")]
    lines = [LineString(np.c_[coords.x_y(*np.array([(p["lat"], p["lon"]) for p in w["geometry"]]).T)]) for w in said]
    return shapely.union_all(shapely.buffer(lines, 2.0))


def test_land_that_one_can_follow(park):
    """Where no way is mapped: from the raw data, sand beside a beach, a clear shore line without sand, a ditch beside a bank,
    a power line over its strip. And nearly as many km of each as on 2026-12-28: with less, every rule still holds, but the owner
    is offered less."""
    net, (streams, props) = park.network, parks._read("streams")
    dug = streams[[p["tyyp_tekst"] in ("Kraav", "Peakraav") and p["laius_tekst"][0] in "246" for p in props]]
    flowing = streams[[p["tyyp_tekst"] in ("Jõgi", "Oja") for p in props]]
    open_land, kinds = parks._read("open")
    sands = open_land[[p["tyyp_tekst"] == "Liivane ala" for p in kinds]]
    shore, kinds = parks._read("shore")
    beside = {
        "beach": (sands, 20, 40),
        "shore": (shore[[p["tyyp_tekst"] == "Selge" for p in kinds]], 5, 85),
        "ditch bank": (dug, 9, 320),
        "power line": (parks._read("power")[0], 1, 110),
        "river bank": (np.concatenate([flowing, parks._read("rivers")[0]]), 45, 235),  # without the swampy ones
    }
    for kind, (shapes, metres, km) in beside.items():
        e = np.flatnonzero((net.way == WAY_NAMES.index(kind)) & (net.length > 20))
        middle = shapely.line_interpolate_point(net.lines[e], 0.5, normalized=True)
        gap = shapely.STRtree(shapes).query_nearest(middle, return_distance=True, all_matches=False)[1]
        assert net.length[e].sum() > 1000 * km, kind
        assert np.quantile(gap, 0.97) <= metres and gap.max() < 70, kind  # its ends lead on


def test_ridges_stand_above_the_land_beside_them(park):
    """From the heights: within 50 m the ground is lower on one side or on both, and on neither does it rise at once. The
    steep banks of rivers are out."""
    net = park.network
    e = np.flatnonzero((net.way == WAY_NAMES.index("ridge")) & (net.length > 40))
    a, b = (
        shapely.get_coordinates(shapely.line_interpolate_point(net.lines[e], s, normalized=True)) for s in (0.4, 0.6)
    )
    across, middle = ((b - a) / np.hypot(*(b - a).T)[:, None])[:, ::-1] * (-1, 1), (a + b) / 2
    fall = lambda side: (
        parks.heights(*middle.T)
        - np.min(  # noqa: E731
            [parks.heights(*(middle + side * d * across).T) for d in (20, 30, 40, 50)], axis=0
        )
    )
    lower = np.maximum(fall(1), fall(-1))
    assert net.length[e].sum() > 280_000 and np.mean(lower > 1) > 0.95 and np.median(lower) > 2.5
    rise = [parks.heights(*(middle + side * 20 * across).T) - parks.heights(*middle.T) for side in (1, -1)]
    assert np.mean(np.max(rise, axis=0) > 1) < 0.02
    bank = net.way == WAY_NAMES.index("river bank")
    assert net.length[bank & net.good].sum() > 200_000 and net.grade[bank & net.good].max() <= parks.SIDE


def test_river_banks_stand_above_the_water(park):
    """Those that are ways do, and most of the banks do: six of seven. Where one lies as low as the water, no straight link runs along it
    either."""
    net, ground = park.network, parks._ground()
    banks = net.lines[(net.way == WAY_NAMES.index("river bank")) & (net.length > 45)]
    high = np.array([np.median(land.over_the_water(line, 10, *ground)) for line in banks])
    assert len(banks) > 1500 and (high >= land.SWAMP).mean() > 0.99
    waters = parks._read("streams")
    whole = land.river_banks(parks._read("rivers")[0], *waters)
    _, swamps = land.dry_banks(whole, *ground)
    assert 0.1 < shapely.length(swamps).sum() / shapely.length(whole).sum() < 0.2
    links = net.lines[net.way == WAY_NAMES.index("no path")]
    along = parks._inside(links, shapely.STRtree(links), shapely.buffer(swamps, 6, cap_style="flat"))
    assert along.max() < parks.ACROSS + 5


def test_short_cuts_keep_off_water_and_yards(park):
    """From the raw data. They are at most 300 m long, and never cross a lake, a quagmire, a stream over 2 m or a yard."""
    net = park.network
    lines = net.lines[net.way == WAY_NAMES.index("no path")]
    i, j = net.index.query(lines, predicate="crosses")
    ends = shapely.multipoints([(line.coords[0], line.coords[-1]) for line in lines[i]])
    where = shapely.intersection(lines[i], net.lines[j])
    aside = shapely.hausdorff_distance(where, shapely.intersection(where, shapely.buffer(ends, 2.1)))
    assert np.sum(~(aside < 0.1)) <= 2, "nor another way, but at a junction"  # that is nan where there is none
    whole = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(lines)))
    assert len(whole) > 500 and np.quantile(shapely.length(whole), 0.85) <= 300, "two of them may follow each other"
    (streams, props), (bogs, kinds) = parks._read("streams"), parks._read("wetlands")
    wide = streams[[p["laius_tekst"] not in ("1-2 m", "Torus", "2-4 m") for p in props]]
    quagmires = bogs[[p["tyyp_tekst"] == "Õõtsik" for p in kinds]]
    inner = shapely.line_interpolate_point(lines[shapely.length(lines) > 3], 0.5, normalized=True)
    for shapes in (wide, parks._read("rivers")[0], parks._read("lakes")[0], quagmires, parks._read("yards")[0]):
        assert len(shapely.STRtree(shapes).query(inner, predicate="dwithin", distance=0.5)[0]) == 0
        assert len(shapely.STRtree(shapes).query(lines, predicate="crosses")[0]) == 0
    fields = shapely.STRtree(shapely.buffer(parks._read("fields")[0], -4))
    for kind in ("no path", "ridge", "power line"):
        some = net.lines[net.way == WAY_NAMES.index(kind)]
        i, j = fields.query(some, predicate="intersects")
        over = shapely.length(shapely.intersection(some[i], fields.geometries[j]))
        assert over.max(initial=0) < 6, f"{kind}: over a field only a corner, where it leads on to a way"
    natural = shapely.STRtree(np.concatenate([parks._read("forests")[0], bogs, parks._read("open")[0]]))
    assert np.mean(natural.query_nearest(inner, return_distance=True, all_matches=False)[1] > 45) < 0.01


def _no_path(facts) -> list[tuple[float, float]]:
    """From km, to km of the stretches that the check calls straight on."""
    told = [s.split(":")[0] for s in facts["look_at_on_site"] if "no path, straight on" in s]
    return [tuple(map(float, part.split(" to "))) for s in told for part in s.removeprefix("km ").split(", ")]


@pytest.mark.slow
def test_the_forest_between_kolga_and_kolgakula(park):
    """West of the highway. Nothing was offered there once: sharp corners had counted as crossings."""
    corners = (
        "59.4887,25.6352 59.5084,25.6362 59.5189,25.6503 59.5202,25.6820 59.5177,25.6882 "
        "59.5122,25.6805 59.5059,25.6707 59.4975,25.6598 59.4869,25.6488"
    )
    forest = shapely.Polygon([coords.parse(c) for c in corners.split()])
    area = coords.Bounds(unit="the forest of Kolga", shape=forest)
    found, tried = routes.search(park, None, [], 3, 9, 0.25, 0, 4, area)
    assert len(found) >= 3, tried
    for r in found:
        facts = checks.check(park, r, None)
        assert sum("no bridge" in s and "2-4 m" in s for s in facts["look_at_on_site"]) <= routes.JUMPS + 1
        assert facts["crosses_itself"] == "no" and r.line.is_simple and facts["major_asphalt_roads_crossed"] == "none"


@pytest.mark.slow
def test_the_ridge_behind_kolgakula(park):
    """It was empty once: the edge of the terrace has a dotted path, but nothing led on from it, and at the Karumäe farm both the
    road and the ridge stopped."""
    edge, (found, tried) = places.locate(park, "59.5360,25.6845"), _offered("near 59.5360,25.6845")
    facts = [checks.check(park, r, None) for r in found if r.line.distance(Point(edge.x, edge.y)) < 60]
    assert facts, tried
    assert max(f["along_ridges"] for f in facts) >= 0.35, "along the edge; on 2026-12-25 it was 0.39"


def test_low_ridges_in_bogs(park):
    """From the heights: they lie in bogs or beside one. Nearly as many km as on 2026-12-27, when it was 13."""
    net, bogs = park.network, parks._read("wetlands")[0]
    found = land.bog_ridges(*parks._ground(), bogs, land.ridges(*parks._ground()))
    middle = shapely.line_interpolate_point(found, 0.5, normalized=True)
    near = np.unique(shapely.STRtree(bogs).query(middle, predicate="dwithin", distance=100)[0])
    assert shapely.length(found).sum() > 11_000 and len(near) == len(found)
    rock = np.isin(net.way, [WAY_NAMES.index("ridge"), routes.FREE])
    some = shapely.STRtree(net.lines[rock & net.good])
    there = np.unique(some.query(middle, predicate="dwithin", distance=5)[0])
    known = np.unique(net.index.query(middle, predicate="dwithin", distance=25)[0])
    assert len(there) > 0.6 * len(found) and len(known) > 0.9 * len(found), (
        "a way of their own, where none ran beside them"
    )


@pytest.fixture(scope="module")
def ways_there():
    """From the raw data: every road and path, marked trail and way of OpenStreetMap, and where the owner has walked."""
    ways = json.loads((parks._layers() / "osm.json").read_bytes())["elements"]
    osm = [w["geometry"] for w in ways if len(w.get("geometry", [])) > 1]
    osm = [LineString(np.c_[coords.x_y(*np.array([(p["lat"], p["lon"]) for p in some]).T)]) for some in osm]
    return shapely.STRtree(np.concatenate([parks._read("roads")[0], _trails(), np.array(osm, dtype=object)]))


@pytest.mark.slow
def test_through_fens_on_roads_and_paths_only(park, ways_there):
    """From the raw data: where a loop leads through a fen or over wet ground some map has a road or path, or the owner has walked there."""
    bogs, props = parks._read("wetlands")
    fens = shapely.STRtree(bogs[[p["tyyp_tekst"] in ("Madalsoo", "Soovik") for p in props]])
    walks = shapely.STRtree(park.walks.shapes if len(park.walks.shapes) else np.array([Point(0, 0)]))
    for question, r in _every():
        spots = shapely.line_interpolate_point(r.line, np.arange(1, r.line.length, 2))
        wet = spots[np.unique(fens.query(spots, predicate="intersects")[0])]
        for tree, metres in ((ways_there, 12), (walks, 40)):
            wet = (
                np.delete(wet, np.unique(tree.query(wet, predicate="dwithin", distance=metres)[0])) if len(wet) else wet
            )
        assert 2 * len(wet) <= 2 * parks.FEN, f"{question}: {r.id} leads {2 * len(wet)} m through a fen, at {wet[:3]}"
        told = checks.check(park, r, None)["km_in_bogs"]
        assert told == "none" or not [km for bog, km in told.items() if bog.startswith(checks.SOAKED) and km > 0.01], (
            r.id
        )


@pytest.mark.slow
def test_past_houses_on_roads_and_paths_only(park, ways_there):
    """From the raw data: no detours around backyards. Within 75 m of a yard a loop is on a road or path that some map has, where
    the owner has walked, or at the sea."""
    yards, passed = shapely.STRtree(parks._read("yards")[0]), 0
    walks = shapely.STRtree(park.walks.shapes if len(park.walks.shapes) else np.array([Point(0, 0)]))
    sea = shapely.STRtree(parks._read("shore")[0])
    for question, r in _every():
        spots = shapely.line_interpolate_point(r.line, np.arange(5, r.line.length, 10))
        near = spots[np.unique(yards.query(spots, predicate="dwithin", distance=73)[0])]
        passed += len(near)
        for tree, metres in ((ways_there, 12), (walks, 40), (sea, 25)):
            if len(near):
                near = np.delete(near, np.unique(tree.query(near, predicate="dwithin", distance=metres)[0]))
        assert len(near) <= 2, f"{question}: {r.id} runs {len(near) * 10} m behind houses, at {near[:3]}"
    assert passed > 200, "loops do pass houses"


def test_land_without_a_path_keeps_off_yards(park):
    """From the raw data: 75 m, also where its loose ends are led on to a road, and a clearing too. By the sea one may pass, and on a
    marked trail, and where the owner has walked."""
    net, yards = park.network, shapely.STRtree(shapely.buffer(parks._read("yards")[0], 74))
    kinds = [WAY_NAMES.index(w) for w in (*parks.WILD, "forest ride") if w not in ("beach", "shore")]
    for kind in ("any", "search", "forest"):
        use = routes.graph(park, None, kind).use & (net.marked < 0.5) & (net.walked == "")
        lines = net.lines[np.isin(net.way, kinds) & use]
        i, j = yards.query(lines, predicate="intersects")
        assert shapely.length(shapely.intersection(lines[i], yards.geometries[j])).sum() < 60, kind


def test_what_counts_over_a_field(park):
    """From the raw data: a road or path of the official map right there. No clearing, no marked trail, no walk of the owner and
    nothing that only OpenStreetMap has: that may be ploughed by now. This goes for every kind of route."""
    net = park.network
    fields = shapely.STRtree(shapely.buffer(parks._read("fields")[0], -4))
    i, j = fields.query(net.lines, predicate="intersects")
    over = np.zeros(len(net.lines))
    np.add.at(over, i, shapely.length(shapely.intersection(net.lines[i], fields.geometries[j])))
    deep = net.good & (over > 0.5 * net.length)
    assert 0 < net.length[deep].sum() < 20_000
    official = shapely.STRtree(parks._read("roads")[0])
    middle = shapely.line_interpolate_point(net.lines, 0.5, normalized=True)
    on_road = np.isin(np.arange(len(middle)), official.query(middle, predicate="dwithin", distance=1)[0])
    assert not (deep & ~on_road & (net.length > 12)).any()
    for kind in ("any", "access", "forest", "search"):
        use = routes.graph(park, None, kind).use
        assert net.length[use & (over > 0.5 * net.length) & ~on_road].sum() < 100, kind
    ploughed = [places.locate(park, p) for p in ("59.52842,25.70983", "59.5232,25.7171")]
    facts = checks.check(park, routes.plot(park, ploughed)[0], None)
    assert not [s for s in facts["look_at_on_site"] if "over a field" in s], "nor through points that one chooses"


def test_roads_at_the_edge_of_the_data(park):
    """The highway leads out of the area that is checked. It is cut there, not left out."""
    a, b = coords.parse("59.46357,25.62792"), coords.parse("59.46088,25.62812")
    facts = checks.check(park, routes.Route("x", "x", ["x"], LineString([a, b])), None)
    assert all("Tallinna-Narva" in road for road in facts["major_asphalt_roads_crossed"]) and len(facts["ground"]) > 0
    lines, props = parks._read("roads")
    state = lines[[p["tyyp_tekst"].endswith("maantee") for p in props]]
    inside = shapely.length(shapely.intersection(shapely.union_all(state), park.covered))
    major = np.isin(park.network.way, [WAY_NAMES.index("main road"), WAY_NAMES.index("public road")])
    assert park.network.length[major].sum() == pytest.approx(inside, rel=0.02)


@pytest.mark.slow
def test_the_way_to_a_loop_is_checked_too(park):
    """From a stop or a point. It keeps off rivers with no bridge, and the answer names the closed zones on it."""
    told = 0
    for start in ("Kõnnu tee", "59.56929,25.58549"):
        for r in routes.search(park, MAY, places.starts(park, start), 3, 10, 0.25, 0, 8)[0]:
            if not r.access:
                continue
            line = LineString(r.access["points"])
            assert not [f for f in _broken_rules(park, line, OCTOBER) if "bridge" in f]
            assert _metres_in(_raw_water(), line, bridges=park.crossings.shapes) < 5
            assert _metres_in(_raw_fields(), line, roads=parks._read("roads")[0]) < 10
            facts = checks.check(park, r, MAY)
            inside = [z for z in park.zones if z.closed_on(MAY) and line.intersection(z.shape).length > 5]
            words = [w for w in checks.summary(facts)["closed_zones"] if "of the way to the start" in w]
            assert len(words) == len({z.name for z in inside}) or len(words) == len(inside)
            told += len(words)
    assert told, "one of these starts lies in a zone"


@pytest.mark.slow
def test_loops_offered_together_share_less_than_half():
    """Of the shorter one, too."""
    for question, more in ASKED.items():
        lines, tried = _offered(question, **more)[0], _offered(question, **more)[1]
        assert len(lines) >= (3 if "count" in more or "59" in question else 5), (question, tried)
        for a, b in itertools.combinations([r.line for r in lines], 2):
            assert a.intersection(b.buffer(1)).length < 0.55 * min(a.length, b.length), question


def test_what_a_walk_shows(park):
    """From the raw tracks: a way counts as walked where a walk follows it. But a walk over a river opens no way there: the water may
    have been low on that day."""
    if not len(park.walks.shapes):
        pytest.skip("no tracks of the owner here")
    net, walks = park.network, park.walks.shapes
    lines = net.lines[(net.walked != "") & (net.length > 40)]
    beside = shapely.STRtree(walks).query(shapely.line_interpolate_point(lines, 0.5, normalized=True), "dwithin", 40)[0]
    assert len(np.unique(beside)) > 0.97 * len(lines)
    assert (net.walked[net.own & (net.length > 1)] != "").mean() > 0.98, "what only a walk shows has its day"
    rivers = shapely.STRtree(park.streams.shapes[[kind == "river" for kind, _ in park.streams.values]])
    free = np.flatnonzero(parks.SOFT[net.way] & (net.ford < parks.WADE))
    i, j = rivers.query(net.lines[free], predicate="intersects")
    spots = shapely.point_on_surface(shapely.intersection(net.lines[free[i]], rivers.geometries[j]))
    bridge = np.isin(np.arange(len(spots)), park.crossings.index.query(spots, predicate="dwithin", distance=12)[0])
    assert len(spots) > 20 and bridge.all(), "every way over a river that a route may take has a bridge on a map"
    whole = max(walks, key=shapely.length)
    facts = checks.check(park, routes.Route("x", "x", ["x"], whole), None)
    assert facts["walked_before"] > 0.97, "one's own walk is walked before, all of it"


def _raw_water() -> shapely.STRtree:
    """Rivers that are drawn as areas, lakes and quagmires. Not their last 2 m: a path on the bank may touch these."""
    bogs, props = parks._read("wetlands")
    quagmires = bogs[[p["tyyp_tekst"] == "Õõtsik" for p in props]]
    shapes = shapely.buffer(np.concatenate([parks._read("rivers")[0], parks._read("lakes")[0], quagmires]), -2)
    return shapely.STRtree(shapes[~shapely.is_empty(shapes)])


def _raw_fields() -> shapely.STRtree:
    shapes = shapely.buffer(parks._read("fields")[0], -4)
    return shapely.STRtree(shapes[~shapely.is_empty(shapes)])


def _metres_in(tree, line, bridges=(), roads=()) -> float:
    """How far a line runs through some shapes, more than 14 m from every bridge and 4 m from every road that is given."""
    parts = [line.intersection(tree.geometries[i]) for i in tree.query(line, predicate="intersects")]
    for some, metres in ((bridges, 14), (roads, 4)):
        near = [s for s in some if s.distance(line) < metres] if len(some) and parts else []
        parts = [p.difference(shapely.union_all(shapely.buffer(near, metres))) for p in parts] if near else parts
    return sum(p.length for p in parts)


@pytest.mark.slow
def test_no_loop_runs_in_the_water(park):
    """From the raw data, and the check says the same."""
    water = _raw_water()
    assert _metres_in(water, LineString([coords.parse(p) for p in ("59.47568,25.54056", "59.47621,25.54318")])) > 100
    for question, r in _every():
        assert _metres_in(water, r.line, bridges=park.crossings.shapes) < 5, f"{question}: {r.id}"
        look = checks.check(park, r, None)["look_at_on_site"]
        assert not [s for s in look if "lie in the water" in s], f"{question}: {r.id}"


def test_nobody_is_sent_to_an_island(park):
    net, g = park.network, routes.graph(park, None, "forest")
    mohni = np.hypot(*(shapely.get_coordinates(shapely.centroid(net.lines)) - coords.x_y(59.6830, 25.7990)).T) < 700
    assert net.length[mohni & net.good].sum() > 2000 and not g.use[mohni].any()
    assert net.length[net.island].sum() < 40_000 and g.use.sum() > 0


@pytest.mark.slow
def test_new_ground_comes_first(park):
    """Loops over ground that the owner knows are still there, but not among the best."""
    if not (park.network.walked != "").any():
        pytest.skip("no tracks of the owner here")
    found, _ = routes.search(park, None, [], 3, 10, 0.25, 0, 40, places.part(park, "west of Võsu"))
    known = [checks.check(park, r, None)["walked_before"] for r in found]
    assert np.mean(known[:8]) < 0.2 and max(known[:8]) < 0.45 and max(known) > 0.3


@pytest.mark.slow
def test_loops_on_mapped_ways_only(park):
    """Whoever wants no bushwhacking gets loops on ways alone. For others the check names every stretch without a path."""
    tame, mixed = (
        [checks.check(park, r, None) for r in _offered("between Kotka and Nõmmeveski", **more)[0]]
        for more in ({"wild": False}, {})
    )
    rides = shapely.STRtree(parks._read("rides")[0])
    use = routes.graph(park, None, "access", wild=False).use | routes.graph(park, None, "forest", wild=False).use
    e = np.flatnonzero(use & (park.network.way == WAY_NAMES.index("forest ride")) & (park.network.walked == ""))
    middle = shapely.line_interpolate_point(park.network.lines[e], 0.5, normalized=True)
    gone = rides.query_nearest(middle, return_distance=True, all_matches=False)[1] > 15
    assert park.network.length[e[gone]].sum() < 200, "from the raw data: no clearing that is only thought to go on"
    ways = {"path", "earth road", "forest ride", "own track", "gravel road", "gravel path", "paved road"}
    # Where a bank crosses them, a few metres count as that.
    assert len(tame) >= 2 and all(sum(f["ground"].get(w, 0) for w in ways) > 0.96 for f in tame)
    assert all(b - a <= 0.32 for f in mixed for a, b in _no_path(f)), "never far without a way"
    told = [f for f in mixed if f["ground"].get("no path", 0) > 0.02]
    assert told and all(any("no path, straight on" in s for s in f["look_at_on_site"]) for f in told)
    for kind, words in (
        ("river bank", "bank of a river"),
        ("ridge", "along a ridge"),
        ("ditch bank", "bank of a ditch"),
    ):
        on = [f for f in mixed if f["ground"].get(kind, 0) > 0.03]
        assert all(any(words in s for s in f["look_at_on_site"]) for f in on)
    ends = [places.locate(park, p) for p in ("Kotka", "Nõmmeveski")]
    facts = checks.check(park, routes.plot(park, ends, None, wild=False)[0], None)
    assert not set(facts["ground"]) & set(parks.WILD), "nor through points that one chooses"


def test_the_second_source(park):
    """All ways are compared. A gap in the trees tells forest roads from the forest beside them, on real ways."""
    net = park.network
    assert park.complete and set(np.unique(net.sure)) == {0, 1, 2}
    good = net.good & net.open & ~net.own & ~np.isin(net.way, [WAY_NAMES.index(w) for w in parks.WILD])
    in_osm, gap = (net.length[good & (net.sure == k)].sum() / net.length[good].sum() for k in (2, 1))
    assert 0.3 < in_osm < 0.6 and 0.2 < gap < 0.45 and 20_000 < net.length[net.gravelled].sum() < 80_000
    road = net.way == WAY_NAMES.index("earth road")
    some = np.flatnonzero(road & good & (net.sure == 2) & (net.forest > 0.95) & (net.length > 60))[:1500]
    beside = shapely.offset_curve(net.lines[some], 40)
    plain = shapely.get_type_id(beside) == 1
    middle = shapely.line_interpolate_point(beside[plain], 0.5, normalized=True)
    far = net.index.query_nearest(middle, return_distance=True, all_matches=False)[1] > 25
    control = witness.gaps(beside[plain][far], np.arange(far.sum()), parks.DATA / "trees")
    assert np.mean(net.gap[some] >= 0.2) > 0.45 and np.mean(control >= 0.2) < 0.2


@pytest.mark.slow
def test_ways_without_a_second_source_are_avoided_and_told(park):
    area = places.part(park, "Harjumaa")
    share = lambda r: (f := checks.check(park, r, None))["km_unconfirmed"] / f["km"]  # noqa: E731
    look = lambda most: routes.search(park, None, [], 5, 10, 0.25, 0, 12, area, max_doubt=most)  # noqa: E731
    strict, tried = look(0.05)
    assert strict and all(share(r) < 0.07 for r in strict) and "too much that only one map shows" in tried
    loose = max(look(0.25)[0], key=share)
    assert 0.1 < share(loose) < 0.27
    assert any("only one map shows" in s for s in checks.check(park, loose, None)["look_at_on_site"])


def test_what_the_owner_knows(park):
    """The roads in owner.json are earth, whatever OpenStreetMap has there. Other tracks of grade 1 or 2 are used, and told."""
    net = park.network
    for road in json.loads(parks._owner() or '{"earth": []}')["earth"]:
        told = LineString([coords.x_y(*spot) for spot in road["line"]])
        e = net.index.query_nearest(told.interpolate(0.5, normalized=True))[0]
        assert WAY_NAMES[net.way[e]] == "earth road" and net.good[e] and net.graded[e] == 0
    assert net.length[net.good & (net.graded >= 0.5)].sum() > 5000


def test_gravel_that_only_openstreetmap_knows(park):
    """The way from the stop Ulliallika to Virumägi: earth in ETAK, compacted in OpenStreetMap, grey in the photo."""
    r, _ = routes.plot(park, [places.locate(park, p) for p in ("59.48618,25.65196", "59.48480,25.66000")], None)
    facts = checks.check(park, r, None)
    assert facts["km_off_forest_ways"] > 0.15
    assert any("hard in OpenStreetMap" in o["ground"] for o in facts["off_forest_ways"])


@pytest.fixture(scope="module")
def state_roads():
    """From the raw data: the numbered roads of the state, all of asphalt."""
    lines, props = parks._read("roads")
    major = [p["tyyp_tekst"].endswith("maantee") or p["tyyp_tekst"].startswith("Ramp") for p in props]
    assert {p["teekate_tekst"] for p, m in zip(props, major) if m} == {"Püsikate"}
    return shapely.union_all(lines[major])


def _off_the_forest_ways(line, other_ground) -> tuple[np.ndarray, float]:
    """Metres of each stretch that the line runs along a hard road, and its share more than 45 m from any forest or bog.

    A saved route is rounded to 0.1 m, so its line never lies exactly on that of the road: only a strip along the road
    can show it. A piece of up to 15 m in the strip is a crossing.
    """
    hard, forest, bog = other_ground
    points = shapely.line_interpolate_point(line, np.arange(0, line.length, 20))
    gap = np.minimum(*(t.query_nearest(points, return_distance=True, all_matches=False)[1] for t in (forest, bog)))
    return _along(line, hard), float(np.mean(gap > 45))


def _along(line, roads) -> np.ndarray:
    """Metres of each stretch that a line runs along some roads, given as strips."""
    parts = shapely.length(shapely.get_parts(line.intersection(roads)))
    return parts[parts > 15]


def _trails() -> np.ndarray:
    """From the raw data: the marked trails."""
    shapes, props = parks._read("places")
    return shapes[[p["tyypnimi"] in parks.TRAILS for p in props]]


def _broken_rules(park, line, day):
    """What a route breaks, worked out from the shapes and not from the flags that the planner uses."""
    faults = [f"in {z.name}" for z in park.zones if z.closed_on(day) and line.intersection(z.shape).length > 5]
    for i in park.streams.index.query(line, predicate="intersects"):
        kind, width = park.streams.values[i]
        if width >= (1 if kind == "river" else 4):  # the owner gets over ditches and streams of up to 4 m
            for p in shapely.get_parts(line.intersection(park.streams.shapes[i])):
                p = shapely.point_on_surface(p)
                e = park.network.index.nearest(p)
                # The owner's own line or a marked trail gets over the same water, right there.
                known = np.r_[park.walks.shapes, _trails()]
                over = shapely.intersection(known, park.streams.shapes[i])
                if (
                    parks.SOFT[park.network.way[e]]
                    and not (shapely.distance(over, p) < 26).any()
                    and park.crossings.index.query_nearest(p, return_distance=True)[1][0] > 12
                ):
                    faults.append(f"a stream with no bridge at {p}")
    return faults


@pytest.mark.slow
def test_found_routes_keep_the_rules(park, other_ground, hard_in_osm, state_roads):
    """From the raw data, not from the flags that the search uses."""
    soft = {w for w, some in zip(WAY_NAMES, parks.SOFT) if some}
    for question, r in _every():
        more, by_car = ASKED[question], question.startswith("parking")
        day, low, high = more.get("day"), more.get("low", 4), more.get("high", 9)
        assert low - 0.05 <= r.line.length / 1000 <= high + 0.05 and r.is_loop
        assert _own_path_twice(r.line) == 0 and not routes.meets_itself(r.line), (
            "it never crosses or repeats its own path"
        )
        assert bool(r.car) == by_car
        faults, facts = _broken_rules(park, r.line, day), checks.check(park, r, day)
        if "avoid_closed" not in more:  # then they are shown, and the user decides
            faults = [fault for fault in faults if not fault.startswith("in ")]
        else:
            assert not [z for z in facts["closed_zones_on_the_route"] if z.get("closed_that_day", True)]
        assert not faults, f"{question}: {r.id}"
        steps = np.hypot(*np.diff(np.array(r.line.coords), axis=0).T)
        assert steps.max() < 101, "the line has no jumps"
        assert r.line.distance(state_roads) > 1, "a loop stays on one side of the major asphalt roads"
        assert facts["major_asphalt_roads_crossed"] == "none" and facts["crosses_itself"] == "no"
        assert facts["on_marked_trails"] <= more.get("max_marked", 0.25) + 0.03
        assert _square(r.line) < 0.65, "no rectangles"
        ground = facts["ground"]
        assert sum(ground.get(w, 0) for w in ("path", "earth road", "forest ride", "ridge")) >= 0.47, (
            "most of it on paths, earth roads, rides and ridges, says the owner"
        )
        assert ground.get("no path", 0) <= 0.17
        along, open_land = _off_the_forest_ways(r.line, other_ground)
        in_osm = _along(r.line, hard_in_osm)
        # Asphalt and gravel past a house or over a bridge, up to 300 m at a time.
        assert max(along.max(initial=0), in_osm.max(initial=0)) < 330 and open_land < 0.2, f"{question}: {r.id}"
        assert max(along.sum(), in_osm.sum()) <= 0.1 * r.line.length + 60
        assert facts["km_off_forest_ways"] <= 0.15 * facts["km"] + 0.1
        assert set(ground) <= soft | {"gravel road", "gravel path", "paved road", "paved path"}, "never a state road"
        assert not any("no way is mapped" in s and "straight ahead" not in s for s in facts["look_at_on_site"])
        assert facts["km_unconfirmed"] <= 0.25 * facts["km"] + 0.1
        assert sum("no bridge" in s and "2-4 m" in s for s in facts["look_at_on_site"]) <= routes.JUMPS + 1
        if r.access:  # it leads from the stop or the car to the route
            far, near = r.access["points"][0], r.access["points"][-1]
            assert np.hypot(*np.subtract(near, r.line.coords[0])) < 1
            stops = [r.car] if by_car else [(p.x, p.y) for p in places.starts(park, question.partition(" ")[2])]
            assert min(np.hypot(*np.subtract(p, far)) for p in stops) < (1 if by_car else 300)
            assert r.access["off_forest_ways"] <= r.access["metres"] + 1 and r.access["metres"] <= 3000


def _square(line) -> float:
    """The share of a loop on straight parts of 150 m or more that lie at right angles or along the longest of them."""
    c = np.array(line.simplify(15).coords)
    legs = [(np.hypot(*d), np.degrees(np.arctan2(d[1], d[0])) % 90) for d in np.diff(c, axis=0) if np.hypot(*d) >= 150]
    same = lambda a, b: min(abs(a - b), 90 - abs(a - b)) <= 9  # noqa: E731
    return max((sum(m for m, a in legs if same(a, b)) for _, b in legs), default=0) / line.length


def _own_path_twice(line) -> int:
    """How often a line meets itself, worked out from its shape alone: the points where more than two of its parts end,
    after it is cut at every place where it touches itself. The start of a loop is one point."""
    parts = shapely.get_parts(shapely.node(shapely.snap(line, line, 0.05)))
    tips = np.round([c for p in parts if p.length > 1 for c in (p.coords[0], p.coords[-1])], 0)
    _, count = np.unique(tips, axis=0, return_counts=True)
    return int((count > 2).sum())


@pytest.mark.slow
def test_the_car_stands_on_a_hard_road(park):
    """From the raw data: asphalt or gravel under the car, and from there to a numbered road without leaving such ground."""
    lines, props = parks._read("roads")
    hard = [p["teekate_tekst"] in ("Püsikate", "Kruuskate", "Kivikate") and p["tyyp_tekst"] != "Rada" for p in props]
    roads, numbered = lines[hard], np.array([p["tyyp_tekst"].endswith("maantee") for p, h in zip(props, hard) if h])
    tree, reached = shapely.STRtree(roads), set(np.flatnonzero(numbered).tolist())
    every_road = shapely.STRtree(lines)
    todo = list(reached)
    while todo:
        new = set(tree.query(roads[todo], predicate="dwithin", distance=0.5)[1].tolist()) - reached
        reached |= new
        todo = list(new)
    for area, low, high in (("west of Võsu", 5, 9), ("east of Võsu", 3, 5)):
        found, tried = routes.search(park, None, [], low, high, 0.25, 0, 5, places.part(park, area), car=True)
        assert len(found) >= 4, tried
        for r in found:
            under = tree.query(Point(r.car), predicate="dwithin", distance=1)
            assert reached & set(under.tolist()), f"{r.id}: no car gets to {r.car}"
            facts = checks.check(park, r, None)
            assert facts["parking"].startswith(coords.text(*r.car))
            touching = [props[k]["tyyp_tekst"] for k in every_road.query(Point(r.car), "dwithin", 1)]
            assert not {"Tugimaantee", "Põhimaantee", "Ramp või ühendustee"} & set(touching), "not on or at a main road"
            assert not any("private land" in s for s in facts["look_at_on_site"])
            assert facts["start_place"].startswith(
                "right at the car" if not r.access else f"{r.access['metres']} m on foot"
            )
            assert not r.access or r.access["metres"] <= routes.CAR_WALK
            if r.access:  # the car could not stand any closer: the loop touches no road that is fit for it
                spots = park.network.nodes[routes._car_spots(park)]
                assert shapely.distance(shapely.points(spots), r.line).min() > 0.2


@pytest.mark.slow
def test_the_car_stays_where_it_was_put(park):
    """At an exact spot the car keeps to the nearest hard road, and the tool says where it could stand closer."""
    found, tried = routes.search(park, None, places.parking(park, "59.6012,25.9190"), 5, 9, 0.5, 0, 2, car=True)
    asked = coords.parse("59.6012,25.9190")
    assert all(np.hypot(*np.subtract(r.car, asked)) < 60 for r in found) and "could stand closer" in tried
    near, _ = routes.search(park, None, places.parking(park, "Käsmu"), 5, 9, 0.25, 0, 3, car=True)
    here = places.locate(park, "Käsmu")
    assert near and all(np.hypot(r.car[0] - here.x, r.car[1] - here.y) <= 3000 for r in near)
    with pytest.raises(routes.NoRoute, match="asphalt or gravel road, and the nearest one is .* m from 59.6"):
        routes.search(park, None, places.parking(park, "59.6050,25.8850"), 5, 9, 0.25, 0, 3, car=True)


def test_plot_begins_and_ends_at_the_car(park, tmp_path):
    points = [places.locate(park, p) for p in ("59.48549,25.67707", "59.49182,25.68030", "59.49420,25.66702")]
    r, gaps = routes.plot(park, points, None, "", places.parking(park, "59.48278,25.67381")[0])
    facts = checks.check(park, r, None)
    assert r.is_loop and max(gaps) < 60 and facts["crosses_itself"] == "no" and _own_path_twice(r.line) == 0
    assert facts["parking"].startswith("59.482") and "Kalme" in r.name
    text = output.gpx(r, facts)
    assert "<name>Car</name>" in text and "<sym>Parking Area</sym>" in text
    assert routes.read(r.id).car == pytest.approx(r.car)


def test_a_route_on_hard_roads_is_noticed(park, other_ground):
    """The control for the test above: the way to Palmse can't avoid them."""
    r, _ = routes.plot(park, [places.locate(park, n) for n in ("Muike", "Palmse mõis")], None, wild=False)
    along = _off_the_forest_ways(r.line, other_ground)[0].sum()
    assert along > 1000
    assert checks.check(park, r, None)["km_off_forest_ways"] == pytest.approx(along / 1000, abs=0.5)


@pytest.mark.slow
def test_the_same_question_gives_the_same_answer(park):
    car = places.parking(park, "Käsmu")
    first, second = (routes.search(park, None, car, 6, 12, 0.4, 0, 3, car=True)[0] for _ in "ab")
    assert [r.id for r in first] == [r.id for r in second] != []


@pytest.mark.slow
def test_only_in_one_part_of_the_park(park):
    """Three loops west of Võsu lie entirely there, and the best two in two places: they may touch, but no more than a third of
    the second is near the first."""
    vosu = coords.lat_lon(*(getattr(places.locate(park, "Võsu"), k) for k in "xy"))[1]
    area = places.part(park, "west of Võsu")
    found, tried = routes.search(park, None, [], 5, 9, 0.25, 0, 3, area, car=True)
    assert len(found) == 3, tried
    for r in found:
        assert coords.lat_lon(*np.array(r.line.coords).T)[1].max() < vosu + 1e-5
        assert coords.lat_lon(*r.car)[1] < vosu + 0.01
    spots = shapely.line_interpolate_point(found[1].line, np.arange(0, found[1].line.length, 25))
    assert shapely.dwithin(spots, found[0].line, routes.PLACE).mean() < 0.36
    everywhere = routes.search(park, None, [], 5, 9, 0.25, 0, 8, car=True)[0]
    east = [r for r in everywhere if coords.lat_lon(*r.line.coords[0])[1] > vosu]
    assert east, "the limit does not stay for the next search"
    for east, car, message in (
        (25.4, True, "no forest ways west of 25.4"),
        (25.47, True, "near an asphalt or gravel road"),
        (25.47, False, "within 1.5 km of a bus stop"),
    ):
        begin = [] if car else places.starts(park, "any")
        with pytest.raises(routes.NoRoute, match=message):
            routes.search(park, None, begin, 8, 12, 0.25, 0, 3, coords.Bounds(east=east), car=car)
    with pytest.raises(routes.NoRoute, match="No loop of this length.*begins near Käsmu.*spots for the car"):
        begin, east = places.parking(park, "Käsmu"), coords.Bounds(east=25.7)
        routes.search(park, None, begin, 6, 9, 0.25, 0, 3, east, car=True)


@pytest.mark.slow
def test_loops_in_a_county(park):
    """Loops on the Harjumaa side lie in different places first, and entirely in that county and in the park."""
    area = places.part(park, "harjumaa side of lahemaa park")
    for words in ("Harjumaa", "Harju county", "the Harju maakond part"):
        assert places.part(park, words) == area
    assert {"Harju maakond", "Lääne-Viru maakond", "Kuusalu vald", "Haljala vald"} <= set(parks.units())
    for name, there in (("Kolga", True), ("Majakivi", True), ("Käsmu", False), ("Palmse mõis", False)):
        p = places.locate(park, name)
        assert area.holds(p.x, p.y) == there, name
    found, tried = routes.search(park, None, [], 2, 10, 0.25, 0, 5, area, car=True)
    assert len(found) == 5, tried
    county, inside = area.shape.buffer(1), park.outline.buffer(200)
    assert all(county.covers(r.line) and inside.covers(r.line) for r in found), "the data reaches 1 km beyond the park"
    beside = lambda a, b: a.line.intersection(b.line.buffer(250)).length / a.line.length  # noqa: E731
    assert max(beside(a, b) for i, a in enumerate(found) for b in found[:i]) < 0.4
    north, there = (
        places.part(park, "Harjumaa, north of Loksa"),
        [places.locate(park, n) for n in ("Kasispea", "Kolga")],
    )
    assert [bool(north.holds(p.x, p.y)) for p in there] == [True, False]


@pytest.mark.slow
def test_some_other_ground_adds_routes_and_hides_none(park):
    area, args = places.part(park, "Harjumaa"), (4, 10, 0.25)
    strict = routes.search(park, None, [], *args, 0, 5, area, car=True)[0]
    loose = routes.search(park, None, [], *args, 0.6, 20, area, car=True)[0]  # the best ones do without
    near = lambda r, some: any(r.line.distance(o.line) < 500 for o in some)  # noqa: E731
    assert strict and all(near(r, loose) for r in strict)
    used = [checks.check(park, r, None)["km_off_forest_ways"] for r in loose]
    assert max(used) <= 0.65 and max(used) > 0, "the limit holds, and it is of use"


def test_loops_near_a_named_place(park):
    """They pass close to the waterfall, and are not called after it twice."""
    juga = places.locate(park, "Vasaristi juga")
    found, _ = routes.search(park, None, [], 2.5, 5, 0.25, 0, 2, near=juga)
    assert found[0].line.distance(Point(juga.x, juga.y)) < 300
    assert found[0].name.count("Vasaristi juga") == 1


@pytest.mark.slow
def test_crossed_roads_are_told(park, other_ground):
    """A way over the road Võsu-Kotka and on through the forest: each road once, as in the raw data."""
    r, _ = routes.plot(park, [places.locate(park, p) for p in ("59.54440,25.75560", "59.53550,25.75570")])
    facts = checks.check(park, r, None)
    assert len(facts["major_asphalt_roads_crossed"]) == 1 and "Võsu-Kotka" in facts["major_asphalt_roads_crossed"][0]
    for question, r in _every("between", "near"):
        told = checks.check(park, r, None)["other_roads_crossed"]
        told = [] if told == "none" else [v for v in told if "OpenStreetMap" not in v]
        assert len(set(told)) == len(told), "each once"
        spans = [[float(v) for v in re.match(r"km ([\d.]+)(?: to ([\d.]+))?", words).groups() if v] for words in told]
        # Along one road and on along the next one is one stretch on the map.
        stretches = sum(a[0] - b[-1] > 0.03 for a, b in zip(spans, [[-1], *spans]))
        crossings = shapely.get_parts(r.line.intersection(other_ground[0]))
        at = sorted(r.line.project(shapely.centroid(c)) for c in crossings if c.length > 0.1)
        apart = [a for a, b in zip(at, [-99, *at]) if a - b > 25 and r.line.length - a > 25]
        assert abs(len(apart) - stretches) <= 1, (question, r.id, told, apart)


@pytest.mark.slow
def test_loops_without_a_car(park):
    """Parking is no condition unless the user asks for it: the route then begins where the way from a road is shortest, on foot and
    over no river without a bridge."""
    nodes = shapely.points(park.network.nodes)
    for question, r in _every("between", "near"):
        facts = checks.check(park, r, None)
        assert r.car is None and r.access is None and "parking" not in facts
        assert re.search(r"\d m (on foot )?from a ", facts["start_place"]) or facts["start_place"].startswith(
            "at bus stop"
        )
        on = np.flatnonzero(shapely.dwithin(nodes, r.line, 0.3))
        first = on[np.argmin(shapely.distance(nodes[on], Point(r.line.coords[0])))]
        if np.isfinite(way := park.asphalt[on]).any():
            assert park.asphalt[first] <= way.min() + 1, "it begins where it comes nearest to an asphalt road"
        else:
            way = park.from_road[0][on]
            assert np.isfinite(way).any() and park.from_road[0][first] <= way.min() + 1, (
                "it begins where the way from a road is shortest"
            )
        assert not routes.pinched(r.line), "nor one junction twice"
    area = places.part(park, "between Kotka and Nõmmeveski")
    a, b = (places.locate(park, w) for w in ("Kotka", "Nõmmeveski"))
    assert area.holds(a.x, a.y) and area.holds(b.x, b.y)
    good = lambda g: sum(g.get(w, 0) for w in ("path", "earth road", "forest ride", "ridge"))  # noqa: E731
    found, _ = _offered("between Kotka and Nõmmeveski")
    soft = [good(checks.check(park, r, None)["ground"]) for r in found]
    assert any(r.line.length > 5000 and s > 0.7 for r, s in zip(found, soft)), "through the forest by Kotka"


def test_a_clearing_that_goes_on_after_a_break(park):
    """East of Kotka 139 m lie between two clearings on one straight line. A route may go on there, and is told so."""
    net = park.network
    broken = np.flatnonzero(net.broken & net.good & net.open)  # not through a yard
    assert len(broken) > 200, "on 2026-12-25 there were 245"
    for e in broken[np.argsort(-net.length[broken], kind="stable")][:5]:
        a, b = (coords.text(*net.nodes[k]) for k in net.ends[e])
        r, _ = routes.plot(park, [places.locate(park, a), places.locate(park, b)], None)
        told = [s for s in checks.check(park, r, None)["look_at_on_site"] if "the clearing goes on straight ahead" in s]
        assert told, f"{a} to {b}"


@pytest.mark.slow
def test_closed_zones_are_shown_and_the_user_decides(park):
    """Hara soo is closed from 1 February to 31 August. Routes through it are offered and say so."""
    zone = next(z for z in park.zones if "Hara soo" in z.name)
    p = zone.shape.representative_point()
    args = ([], 3, 9, 0.25, 0, 6)
    near = parks.Place("there", "point", "point", p.x, p.y)
    found = routes.search(park, None, *args, near=near)[0]
    through = [r for r in found if r.line.intersection(zone.shape).length > 200]
    assert through
    for day, closed in ((MAY, True), (OCTOBER, False), (None, None)):
        told = next(
            z for z in checks.check(park, through[0], day)["closed_zones_on_the_route"] if "Hara soo" in z["zone"]
        )
        assert told["closed"] == "1 Feb to 31 Aug" and told.get("closed_that_day") is closed
        assert abs(told["metres_inside"] - through[0].line.intersection(zone.shape).length) < 2
    kept_out = routes.search(park, MAY, *args, near=near, avoid_closed=True)[0]
    assert not [r for r in kept_out if r.line.intersection(zone.shape).length > 1]


def test_plot_into_a_closed_zone(park):
    """Two points deep in Hara soo: a way leads there, unless closed zones are to be kept out of."""
    net, i = park.network, next(i for i, z in enumerate(park.zones) if "Hara soo" in z.name)
    inside = [
        n
        for e in np.flatnonzero(net.zones == 1 << i)
        for n in net.pairs[e]
        if park.zones[i].shape.contains(Point(net.nodes[n]).buffer(routes.SNAP + 10))
    ]
    a, b = (parks.Place(str(n), "point", "point", *net.nodes[n]) for n in (inside[0], inside[-1]))
    for day in (MAY, None):
        with pytest.raises(routes.NoRoute, match="Hara soo"):
            routes.plot(park, [a, b], routes.closed_zones(park, day))
    r, _ = routes.plot(park, [a, b])
    assert checks.check(park, r, MAY)["closed_zones_on_the_route"][0]["zone"].startswith("Lahemaa RP, Hara soo")


def test_plot_goes_through_the_points(park):
    names = ["Muike", "Kloostrikivid", "Muike"]
    r, gaps = routes.plot(park, [places.locate(park, n) for n in names], None)
    assert r.is_loop and max(gaps) < 100
    spots = [coords.text(*r.line.interpolate(m).coords[0]) for m in (0, 900)]
    named, _ = routes.plot(park, [places.locate(park, s) for s in spots], None, "Kloostrikivid põhjast")
    assert named.id.startswith("kloostrikivid-pohjast-"), "coordinates make a poor name"
    for wrong, message in (
        (["Muike"], "at least two"),
        (["Muike", "Muike"], "same spot"),
        (["Muike", "59.70,25.60"], "nearest open way"),
    ):
        with pytest.raises(routes.NoRoute, match=message):
            routes.plot(park, [places.locate(park, n) for n in wrong], None)


def test_gpx_comes_back_the_same(park, tmp_path):
    r, _ = routes.plot(park, [places.locate(park, n) for n in ("Muike", "Kloostrikivid", "Muike")], None)
    before = checks.check(park, r, None)
    (tmp_path / "a.gpx").write_text(output.gpx(r, before))
    back = checks.from_gpx(str(tmp_path / "a.gpx"))
    after = checks.check(park, back, None)
    assert back.line.hausdorff_distance(r.line) < 1.5
    assert after["km"] == before["km"]
    assert after["km_off_forest_ways"] == pytest.approx(before["km_off_forest_ways"], abs=0.1)
    assert after["streams"] == before["streams"]
    missing = [s for s in before["look_at_on_site"] if "no bridge or culvert mapped" in s]
    assert (f"{len(missing)} of them with no bridge" in before["streams"]) == bool(missing), (
        "one says what the other does"
    )
    assert before["km_off_forest_ways"] > 0 and before["off_forest_ways"], "no forest way leads through Palmse"


@pytest.mark.slow
def test_the_way_to_the_start_is_a_track_of_its_own(park, tmp_path):
    r = routes.search(park, None, places.starts(park, "Muike"), 6, 12, 0.3, 0, 1)[0][0]
    assert r.access["off_forest_ways"] > 100, "the stop Muike stands on a road"
    assert "m on foot from bus stop Muike" in checks.check(park, r, None)["start_place"]
    file = tmp_path / "b.gpx"
    file.write_text(output.gpx(routes.read(r.id), checks.check(park, r, None)))
    assert file.read_text().count("<trk>") == 2
    back = checks.from_gpx(str(file))
    assert back.line.length == pytest.approx(r.line.length, rel=0.01) and back.access["place"] == "bus stop Muike"
    ours, theirs = (checks.check(park, v, MAY)["the_way_to_the_start"] for v in (r, back))
    assert ours["major_asphalt_roads_crossed"] == theirs["major_asphalt_roads_crossed"] != "none"


@pytest.mark.slow
def test_a_saved_loop_does_not_cross_itself(park):
    """Two of these left their start side by side, and rounded to 10 cm they crossed."""
    for _, r in _every():
        saved = routes.read(routes.save(r).id)
        assert not routes.meets_itself(saved.line) and checks.check(park, saved, None)["crosses_itself"] == "no"


def test_no_loop_there(park):
    """On the island of Mohni, where one does not get on foot."""
    (island,) = places.starts(park, "59.6839,25.8003")
    with pytest.raises(routes.NoRoute, match="No loop of this length.*bus stops with more forest ways: .* at 59"):
        routes.search(park, None, [island], 12, 16, 0.3, 0, 1)


@pytest.mark.slow
def test_a_loop_begins_where_it_was_asked_to(park):
    """On a bit of gravel past a house, for example. Loops without any gravel had taken its place, though a kilometre away."""
    net, links = park.network, routes.as_links(park, (g := routes.graph(park, None, "search")).use, g.cost)
    without = np.concatenate(routes.graph(park, None, "forest").rings(5000))
    spots = []
    for _, r in _every("between", "near"):
        nodes = links.nodes(next(_rings_of(park, links, [r])))
        hard = [a for a, b in zip(nodes, nodes[1:]) if net.surfaced[net.between[a, b]] and a not in without]
        spots += hard[:1]
    assert spots
    for node in spots[:4]:
        start = places.starts(park, coords.text(*net.nodes[node]))
        found, _ = routes.search(park, None, start, 5, 10, 0.25, 0, 2, store=False)
        assert min(r.access["metres"] if r.access else 0 for r in found) < 50, start


@pytest.mark.slow
def test_nothing_makes_an_offered_loop_better(park):
    """Every other way for a piece of it, also over one more point, is tried against the score, the rules and the other loops."""
    net, g = park.network, routes.graph(park, None, "search", places.part(park, "west of Võsu"))
    found, _ = routes.search(park, None, [], 5, 12, 0.25, 0, 5, places.part(park, "west of Võsu"), store=False)
    links = routes.as_links(park, g.use, g.cost)
    sets = [
        {net.between[pair] for pair in zip(ring, ring[1:])}
        for ring in (links.nodes(v) for v in _rings_of(park, links, found))
    ]
    assert len(sets) == 5
    for k, ring in enumerate(_rings_of(park, links, found)):
        rules = routes.Rules(fits=routes.Apart(net, sets[:k] + sets[k + 1 :], 0.5))
        nodes = links.nodes(ring)
        rules.judge(links)
        better = links.nodes(routes.last_look(park, links, 5000, 12000)(ring))
        now, then = (routes.as_route(park, v).score for v in (nodes, better))
        assert then <= now + 0.05, f"loop {k}: {now:.3f}, and {then:.3f} with another way"


@pytest.mark.slow
def test_hard_ground_only_past_houses_and_over_water(park, other_ground):
    """From the raw data: where a loop runs on asphalt or gravel for more than a crossing, there is a yard or a stream."""
    yards = shapely.STRtree(parks._read("yards")[0])
    water = shapely.STRtree(np.concatenate([parks._read(k)[0] for k in ("streams", "rivers", "lakes")]))
    net, seen = park.network, 0
    e = np.flatnonzero(net.surfaced & net.needed & (net.length > 20))  # where a loop may walk on it for a while
    beside = [
        some.query(net.lines[e], predicate="dwithin", distance=metres)[0] for some, metres in ((yards, 77), (water, 5))
    ]
    assert len(e) > 4000 and len(np.unique(np.concatenate(beside))) == len(e)
    for question, r in _every():
        for part in shapely.get_parts(r.line.intersection(other_ground[0])):
            if part.length > 45:
                seen += 1
                houses = len(yards.query(part, predicate="dwithin", distance=77))
                assert houses or len(water.query(part, predicate="dwithin", distance=5)), (question, part.wkt[:80])
    assert seen >= 10, "some loops do lead past a house on gravel"


def test_places(park, monkeypatch):
    monkeypatch.setattr(services, "addresses", lambda *a: [])  # asked for names that the map lacks; see test_live.py
    assert places.locate(park, "kasmu").name == "Käsmu" and places.locate(park, "Käsmu").kind == "bus stop"
    assert "Vahakivi" in [p.name for p in places.find(park, "noiakivi")], "found by its other name"
    assert places.around(park, places.locate(park, "Muike"), "sight")[0][0] < 200
    for name, message in (("Kivikalme", "several"), ("Kasmo", "Similar"), ("Tallinna linn", "No place")):
        with pytest.raises(routes.NoRoute, match=message):
            places.locate(park, name)


def test_starts(park):
    kinds = {p.kind for p in places.starts(park, "Viru raba")}
    assert kinds == {"bus stop", "car park"}, "the stops on the highway and the car park at the bog"
    assert len(places.starts(park, "59.5,25.9")) == 1 and len(places.starts(park, "any")) > 100
    assert places.parking(park, "") == places.parking(park, "any") == []
    assert places.parking(park, "Viru raba")[0].kind == "car park", "at the bog, not the stops on the highway"
    assert {p.kind for p in places.starts(park, "Altja küla")} <= {"bus stop", "car park"}


@pytest.mark.slow
def test_loops_near_a_place(park):
    """They come close to it, the nearest ones first, and there are as many as were asked for if there are. No better one is found in a
    thousand loops made at random through a point beside the place."""
    here = places.locate(park, "Kotka")
    found, _ = routes.search(park, None, [], 5, 12, 0.25, 0, 6, near=here)
    gaps = [r.line.distance(Point(here.x, here.y)) for r in found]
    assert len(found) == 6 and max(gaps) < 1500 and np.mean(gaps[:3]) < 600
    g, rules, net = routes.graph(park, None, "search"), routes.Rules(), park.network
    links = routes.as_links(park, g.use, g.cost)
    on = np.unique(np.concatenate(g.rings(5000)))
    root = int(on[np.argmin(np.hypot(*(net.nodes[on] - (here.x, here.y)).T))])
    rings = routes.through(g, links, root, 5000, 12000, 150)
    fine = [links.worth(r) for r in rings if not rules.fault(net, links.nodes(r))]
    best = max(routes.as_links(park, g.use, g.cost).worth(ring) for ring in _rings_of(park, links, found))
    assert len(fine) > 20 and best > max(fine) - 0.05
    strict, _ = routes.search(park, None, [], 3, 10, 0.25, 0, 6, near=places.locate(park, "Kolgaküla"), wild=False)
    assert len(strict) >= 3, "there are few on mapped ways alone, so it has to look closer"


def _rings_of(park, links, found):
    """Loops that a search has found, as rings of links: by the points of the network that they come to."""
    tree = cKDTree(park.network.nodes)
    for r in found:
        far, near = tree.query(shapely.get_coordinates(r.line))
        nodes = near[far < 0.7].tolist()  # a way may end 0.6 m beside its node
        nodes = [v for v, last in zip(nodes, [None, *nodes]) if v != last]
        if ring := links.ring(nodes if nodes[0] == nodes[-1] else [*nodes, nodes[0]]):
            yield ring


@pytest.mark.slow
def test_what_an_agent_may_ask_for(park):
    """Requests that once failed or were answered in part."""
    ask = server.search_routes
    assert ask(3, 10, near="59.53663,25.67341", parking="any", count=2)["routes"], "the car stands near that point"
    assert ask(3, 10, start="59.53048,25.66065")["routes"], "a loop passes right there, though no road leads to it"
    assert ask(3, 10, start="Lepispea")["routes"], "from the stop's road, not from a nearer spot on the shore"
    with pytest.raises(routes.NoRoute, match="no route is left"):
        server.plot_route(["59.60505,26.05165", "59.60494,26.05128", "59.60505,26.05165"])
    tame = ask(3, 10, near="Kolgaküla", mapped_ways_only=True, count=8)["routes"]
    looks = [checks.check(park, routes.read(r["route"]), None)["look_at_on_site"] for r in tame]
    assert len(tame) > 1 and not [s for some in looks for s in some if "no way is mapped" in s]


@pytest.mark.slow
@pytest.mark.connects
def test_tools_answer_an_agent(park):
    """Through the protocol: all tools are there, and a failure tells the agent what to change."""
    from estonian_hiking_trails_mcp.server import mcp

    async def talk():
        async with Client(mcp) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            found = await c.call_tool("search_routes", {"start": "Muike", "min_km": 6, "max_km": 12, "count": 1})
            both = await c.call_tool("search_routes", {"start": "Muike", "parking": "Muike", "min_km": 6, "max_km": 12})
            assert both.is_error and "not both" in both.content[0].text
            car = await c.call_tool("search_routes", {"parking": "Kalme küla", "min_km": 5, "max_km": 9, "count": 1})
            assert "on a" in json.loads(car.content[0].text)["routes"][0]["parking"]
            long = await c.call_tool("search_routes", {"area": "Harjumaa", "min_km": 14, "max_km": 20, "count": 8})
            free = json.loads(long.content[0].text)["routes"][0]
            assert "parking" not in free and free["closed_zones"] and "path" in free["ground"]
            wrong = await c.call_tool("check_route", {"route": "muike-1km-00000"})
            date = await c.call_tool("plot_route", {"points": ["Muike", "Palmse mõis"], "date": "1. mai"})
            return names, found, wrong, date, c.instructions

    names, found, wrong, date, instructions = asyncio.run(talk())
    assert names == ["find_place", "search_routes", "plot_route", "check_route", "draw_map", "export_gpx", "park_data"]
    assert json.loads(found.content[0].text)["routes"][0]["closed_zones"]
    assert wrong.is_error and "Use an id that" in wrong.content[0].text
    assert date.is_error and "YYYY-MM-DD" in date.content[0].text
    assert len(instructions) < 2000, "some clients cut longer instructions"


@pytest.mark.slow
def test_a_search_does_not_get_slower(park):
    """Some agents wait 60 s for a tool, and they ask several times for one hike. In processor time, against a fixed calculation of the
    same kind on the same computer, so that a slow or busy one makes no difference. On 2026-12-25 the search took 51 times as long."""
    dice = np.random.default_rng(1)
    ways = csr_matrix((dice.random(120_000) + 0.1, dice.integers(0, 40_000, (2, 120_000))), shape=(40_000, 40_000))

    def seconds(work) -> float:
        begin = time.process_time()
        work()
        return time.process_time() - begin

    def fixed():
        dijkstra(ways, directed=False, indices=range(6))
        some = {}
        for k in range(300_000):
            some[k % 1000] = some.get(k % 1000, 0) + k
        table = dice.random((300, 300))
        for _ in range(20):
            table = np.sort(table @ table % 1.0, axis=0)

    before = seconds(fixed)
    search = seconds(lambda: server.search_routes(5, 9, near="Kolga"))
    times = 2 * search / (before + seconds(fixed))
    assert times < 110, f"{times:.0f} times as long as the fixed calculation"
