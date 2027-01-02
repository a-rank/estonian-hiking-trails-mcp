"""Tests that need neither the network nor the downloaded park."""

import asyncio
import datetime as dt
import hashlib
import json
import os
import pickle
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely import STRtree
from shapely.geometry import LineString, Point, box
from test_loops import every_loop

from estonian_hiking_trails_mcp import (
    checks,
    coords,
    land,
    loops,
    output,
    park,
    places,
    routes,
    server,
    services,
    tracks,
    witness,
)


@pytest.mark.parametrize(
    "wording, when",
    [
        ("01.02-30.06 keeld", [(201, 630)]),
        ("15.03-31.08 piirang", [(315, 831)]),
        ("01.02-30.06 keeld, 01.09-31.10 piirang veealal", [(201, 630), (901, 1031)]),
        ("aastaringne keeld", park.ALL_YEAR),
        ("01.02-30.06 keeld, aastaringne piirang", park.ALL_YEAR),
        # Anything that can't be read must count as closed, never as open.
        ("kevadel", park.ALL_YEAR),
        ("", park.ALL_YEAR),
        (None, park.ALL_YEAR),
        ("01.13-30.06 keeld", park.ALL_YEAR),
    ],
)
def test_ban_wording(wording, when):
    assert park.periods(wording) == when


def test_zone_seasons():
    zone = park.Zone("z", [(201, 630)], "", box(0, 0, 1, 1))
    assert [zone.closed_on(dt.date(2027, m, d)) for m, d in ((1, 31), (2, 1), (6, 30), (7, 1))] == [
        False,
        True,
        True,
        False,
    ]
    assert zone.closed_on(None), "without a date a zone with any season is closed"
    assert zone.season == "1 Feb to 30 Jun"
    winter = park.Zone("w", [(1101, 331)], "", box(0, 0, 1, 1))
    assert winter.closed_on(dt.date(2027, 1, 15)) and not winter.closed_on(dt.date(2027, 6, 1))


def test_coordinates_agree_with_the_register():
    """The bus stop Vatku has both kinds of coordinates in the points of interest."""
    lat, lon = coords.lat_lon(602568, 6601427)
    assert (lat, lon) == pytest.approx((59.5379328, 25.8130641), abs=2e-5)
    x, y = coords.parse(coords.text(602568, 6601427))
    assert np.hypot(x - 602568, y - 6601427) < 1
    assert coords.parse("25.81306, 59.53793") == pytest.approx(coords.parse("59.53793, 25.81306"))
    assert coords.parse("Vatku") is None
    assert coords.parse("Vatku at 59.53793,25.81306") == pytest.approx(coords.parse("59.53793,25.81306"))


def test_part_of_the_park():
    """ "west of" a place is everything up to its meridian; several limits hold together."""
    west = places.part(None, "west of 59.5762,25.9604")
    assert west == coords.Bounds(east=pytest.approx(25.9604, abs=1e-6)) and str(west) == "west of 25.9604"
    corner = places.part(None, "West of 59.5762,25.9604, north of 59.5,25.7")
    assert (corner.south, corner.east) == pytest.approx((59.5, 25.9604)) and (corner.north, corner.west) == (90, -180)
    assert places.part(None, "north of 59.5,25.7 and west of 59.5762,25.9604") == corner
    x, y = coords.x_y(np.array([59.55, 59.55, 59.45]), np.array([25.9, 26.0, 25.9]))
    assert corner.holds(x, y).tolist() == [True, False, False]
    assert places.part(None, " ") is None
    assert places.part(None, "west of 25.92, north of 59.57° N") == coords.Bounds(east=25.92, south=59.57)
    for wrong in ("the west side", "near Käsmu", "left and west of 59.5,25.9"):
        with pytest.raises(routes.NoRoute, match="Can't read the area.*near a place use `near`"):
            places.part(None, wrong)
    with pytest.raises(routes.NoRoute, match="Lahemaa lies between"):
        places.part(None, "west of 59.5")


def _page(first, n, total):
    return json.dumps(
        {
            "features": [{"id": f"f{i}", "geometry": None, "properties": {}} for i in range(first, first + n)],
            "numberMatched": total,
        }
    ).encode()


def test_features_reads_all_pages(monkeypatch):
    monkeypatch.setattr(
        services, "get", lambda url, p, timeout=0: _page(p["startIndex"], min(5000, 8623 - p["startIndex"]), 8623)
    )
    assert len(services.features("a:b", "INCLUDE")) == 8623


@pytest.mark.parametrize(
    "body, message",
    [
        (_page(0, 10, 12), "server counts 12"),
        (b"<ows:ExceptionText>No such layer</ows:ExceptionText>", "No such layer"),
    ],
)
def test_features_refuses_wrong_answers(monkeypatch, body, message):
    monkeypatch.setattr(services, "get", lambda *a, **k: body)
    with pytest.raises(services.ServiceError, match=message):
        services.features("a:b", "INCLUDE")


def _triangle(x=600_000, y=6_600_000) -> dict:
    """An area as the services send it."""
    return {"type": "Polygon", "coordinates": [[[x, y], [x, y + 100], [x + 100, y], [x, y]]]}


def test_an_empty_answer_never_replaces_a_layer(monkeypatch, tmp_path):
    """A wrong request gives no features and no error. That must not become "there are no ban zones"."""
    monkeypatch.setattr(park, "DATA", tmp_path)
    old = {n: {"layer": v[0], "count": v[2], "date": "2026-01-01"} for n, v in park.LAYERS.items()}
    park._write(tmp_path / "layers" / "index.json", json.dumps(old).encode())
    park._write(tmp_path / "layers" / "bans.geojson", b"old bans")
    (tmp_path / "layers" / "heights.npz").touch()
    shape = _triangle()
    monkeypatch.setattr(
        services,
        "features",
        lambda layer, where: (
            [] if "piirangu" in layer else [{"id": i, "geometry": shape, "properties": {}} for i in range(12000)]
        ),
    )
    monkeypatch.setattr(park, "build", lambda: "park")
    monkeypatch.setattr(park, "_second_source", lambda *a: (False, {}))
    today = SimpleNamespace(
        date=SimpleNamespace(today=lambda: dt.date(2026, 12, 25), fromisoformat=dt.date.fromisoformat)
    )
    monkeypatch.setattr(park, "dt", today)  # a run at midnight has two days
    failed = park.refresh()
    assert list(failed) == ["bans"] and "only 0 features" in failed["bans"]
    index = json.loads((tmp_path / "layers" / "index.json").read_text())
    assert index["bans"]["date"] == "2026-01-01" and index["roads"]["date"] == "2026-12-25"
    assert (tmp_path / "layers" / "bans.geojson").read_bytes() == b"old bans"


def test_swapped_coordinates_are_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(park, "DATA", tmp_path)
    shape = {"type": "LineString", "coordinates": [[6600000, 600000], [6600090, 600000]]}
    monkeypatch.setattr(
        services, "features", lambda *a: [{"id": i, "geometry": shape, "properties": {}} for i in range(12000)]
    )
    with pytest.raises(services.ServiceError, match="not easting, northing"):
        park._download("roads", 0)


def test_pieces():
    line = LineString([(0, 0), (250, 0), (250, 130)])
    parts = park._pieces(line, [250.0, 0.2, 379.9])
    assert max(p.length for p in parts) <= 100 and sum(p.length for p in parts) == pytest.approx(380)
    assert all(a.coords[-1] == b.coords[0] for a, b in zip(parts, parts[1:]))
    assert (250, 0) in [p.coords[-1] for p in parts]


def test_a_ride_joins_the_roads():
    """It gets a node where it crosses a road, so that a route can cross without walking along it. Its loose end is
    joined, and what runs beside a road is left out."""
    road, path = LineString([(0, 0), (1000, 0)]), LineString([(0, 500), (1000, 500)])
    ways, cuts = [road, path], {}
    skew = LineString([(100, -300), (400, 480)])  # ends 20 m before the path
    beside = LineString([(600, 505), (900, 505)])
    park._add_ways(np.array([skew, beside], dtype=object), ways, cuts, beside=10)
    assert len(ways) == 3, "the ride beside the path is not added"
    ride = ways[2]
    assert ride.coords[-1] == (400, 500), "the loose end is joined to the path"
    where = ride.intersection(road)
    assert min(abs(c - where.x) for c in cuts[0]) < 0.01 and min(abs(c - ride.project(where)) for c in cuts[2]) < 0.01
    assert min(abs(c - 400) for c in cuts[1]) < 0.01


def test_loose_ends_meet():
    """A way that stops up to 10 m before another is led on to it. One that ends on it only needs a point there."""
    road = LineString([(0, 0), (200, 0)])
    near, far, on = (LineString([(x, y), (x, 90)]) for x, y in ((50, 6), (100, 14), (150, 0)))
    ways, kinds, cuts = [road, near, far, on], ["earth road", "path", "path", "path"], {}
    nothing = shapely.STRtree([box(900, 900, 901, 901)])
    park._join_loose_ends(ways, kinds, cuts, 10, nothing)
    assert [w.coords[:] for w in ways[4:]] == [[(50, 6), (50, 0)]] and kinds[4:] == ["path"]
    assert sorted(cuts.pop(0)) == [50, 150] and not cuts


def test_loose_ends_do_not_lead_into_a_yard():
    """Land without a path is cut off 20 m from a yard: it is not led on through these 20 m again. A path is."""
    road, yard = LineString([(0, 0), (200, 0)]), shapely.STRtree([box(40, -20, 60, 5.5)])
    for kind, joined in (("ridge", 0), ("path", 1), ("shore", 1)):
        ways, kinds = [road, LineString([(50, 6), (50, 90)])], ["earth road", kind]
        park._join_loose_ends(ways, kinds, {}, 10, yard)
        assert len(ways) == 2 + joined, kind
    for shut, joined in ((yard, False), (None, True)):
        ways = [road]
        park._add_ways(np.array([LineString([(50, 6), (50, 190)])]), ways, {}, 10, shut)
        assert (ways[1].distance(road) == 0) == joined
    assert not park._enters(LineString([(50, 5.5), (50, 90)]), yard), "one that begins at the edge leads away from it"


def test_rides_go_straight_on_over_a_gap():
    """The map breaks them off at a road or a power line. Only ends that face each other are joined, up to 60 m apart."""
    ride = lambda *points: LineString(points)  # noqa: E731
    over = [ride((0, 0), (0, 300)), ride((2, 330), (4, 700))]
    aside = [ride((500, 0), (500, 300)), ride((540, 320), (900, 320))]  # turns off at a right angle
    far = [ride((2000, 0), (2000, 300)), ride((2000, 430), (2000, 700))]  # one line, broken for 130 m
    bent = [ride((3000, 0), (3000, 300)), ride((3015, 400), (3060, 700))]
    further = [ride((4000, 0), (4000, 300)), ride((4000, 460), (4000, 700))]
    links = [link.coords[:] for link in park._links(np.array(over + aside + far + bent + further))]
    assert links == [[(0, 300), (2, 330)], [(2000, 300), (2000, 430)]]


def test_trails_on_one_path_are_added_once():
    """The long trails are drawn again on the paths of the short ones, not quite the same."""
    ways, cuts = [LineString([(0, 0), (0, 1000)])], {}
    long, short = LineString([(0, 500), (400, 500), (900, 500)]), LineString([(100, 500.3), (600, 500.2), (600, 900)])
    for trail in (long, short):
        park._add_ways(np.array([trail]), ways, cuts, beside=15)
    assert sum(w.length for w in ways[1:]) == pytest.approx(900 + 400, abs=20)


def test_woods():
    cells = np.zeros((10, 20), dtype=bool)
    cells[2:5, 3:9] = True  # x 30 to 90, y 50 to 80
    woods = park.Woods(np.packbits(cells, axis=1), 0, 100)
    assert woods.at(np.array([35, 95, 35, -5, 500]), np.array([75, 75, 45, 75, 75])).tolist() == [
        True,
        False,
        False,
        False,
        False,
    ]
    assert woods.share(np.array([LineString([(30, 65), (150, 65)])]))[0] == pytest.approx(0.5, abs=0.05)


def _net(ends, metres, sights):
    between = {pair: e for e, (a, b) in enumerate(ends) for pair in ((a, b), (b, a))}
    return SimpleNamespace(pairs=ends, metres=metres, sights=sights, between=between)


def _grid(points, ends):
    """A network of straight forest paths between points."""
    points, ends = np.array(points, dtype=float), np.array(ends)
    lines = np.array([LineString(points[list(e)]) for e in ends], dtype=object)
    m = len(ends)
    zero = np.zeros(m)
    net = SimpleNamespace(nodes=points, ends=ends, lines=lines, length=shapely.length(lines), way=zero.astype(int))
    net.pairs, net.metres = ends.tolist(), net.length.tolist()
    net.between = {(a, b): e for e, pair in enumerate(net.pairs) for a, b in (pair, pair[::-1])}
    net.good, net.marked, net.private, net.wet = np.ones(m, bool), zero, zero, zero
    net.ford, net.sights, net.sure, net.loud = zero, [()] * m, np.full(m, 2), np.zeros(m, bool)
    net.fords, net.broken = [()] * m, np.zeros(m, bool)
    net.walked, net.high, net.island = np.full(m, ""), zero, np.zeros(m, bool)
    net.needed, net.alone = np.zeros(m, bool), np.zeros(m, bool)
    net.surfaced, net.cost, net.official, net.index = (
        np.zeros(m, bool),
        net.length,
        np.ones(m, bool),
        shapely.STRtree(lines),
    )
    return net


@pytest.mark.parametrize(
    "tags, hard",
    [
        ({"highway": "track", "surface": "gravel", "tracktype": "grade4"}, True),  # the surface decides
        ({"highway": "track", "surface": "ground", "tracktype": "grade2"}, False),
        ({"highway": "track", "tracktype": "grade2"}, True),
        ({"highway": "track", "tracktype": "grade3"}, False),
        ({"highway": "unclassified"}, True),
        ({"highway": "unclassified", "tracktype": "grade5"}, False),
        ({"highway": "service"}, False),  # says nothing about the ground
        ({"highway": "path"}, False),
        ({"highway": "path", "surface": "compacted"}, True),
        ({"highway": "path", "surface": "fine_gravel"}, True),
        ({"highway": "path", "surface": "wood"}, False),
    ],
)
def test_what_openstreetmap_calls_hard(tags, hard):
    assert witness.is_hard(tags) is hard


def _osm(*ways):
    """An answer of the OpenStreetMap server: each way is its tags and its points, in metres from a corner."""
    elements = []
    for tags, points in ways:
        lat, lon = coords.lat_lon(*(np.array(points, dtype=float) + (610000, 6600000)).T)
        elements.append({"type": "way", "tags": tags, "geometry": [{"lat": a, "lon": b} for a, b in zip(lat, lon)]})
    return json.dumps({"elements": elements}).encode()


def test_ways_and_bridges_of_openstreetmap():
    """Paths and tracks count, but not where they are hard or closed to walkers."""
    answer = _osm(
        ({"highway": "path"}, [(0, 0), (100, 0)]),
        ({"highway": "track", "surface": "ground"}, [(0, 10), (110, 10)]),
        ({"highway": "track", "surface": "gravel"}, [(0, 20), (120, 20)]),
        ({"highway": "track", "access": "private"}, [(0, 30), (130, 30)]),
        ({"highway": "path", "access": "private", "foot": "yes", "bridge": "yes"}, [(0, 40), (140, 40)]),
        ({"highway": "path", "foot": "no"}, [(0, 50), (150, 50)]),
        ({"highway": "residential"}, [(0, 60), (160, 60)]),
        ({"highway": "path", "bridge": "no"}, [(0, 70), (170, 70)]),
    )
    found = {kind: np.round(shapely.length(lines)).tolist() for kind, lines in witness.soft_ways(answer).items()}
    assert found == {"path": [100, 140, 170], "earth road": [110]}
    assert np.round(shapely.length(witness.bridges(answer))).tolist() == [140]


def test_what_counts_as_a_second_source():
    path, track, main = (park.WAY_NAMES.index(k) for k in ("path", "earth road", "main road"))
    cases = (  # the kind of way, only in OpenStreetMap, how much of it is there, gap in the trees, marked: the source
        (path, False, 1.0, 0.0, 0.0, 2),
        (path, False, 0.0, 0.3, 0.0, 1),
        (path, False, 0.0, 0.1, 0.0, 0),
        (path, True, 1.0, 0.1, 0.0, 0),  # one map is one source, whichever it is
        (path, True, 1.0, 0.3, 0.0, 1),
        (track, True, 1.0, 0.0, 0.0, 2),  # nearly all of these are there
        (path, True, 1.0, 0.0, 1.0, 2),  # a marked trail
        (path, False, np.nan, np.nan, 0.0, 3),
        (main, False, 1.0, np.nan, 0.0, 2),
    )
    way, alone, known, gap, marked, expected = (np.array(v) for v in zip(*cases))
    m, y = len(cases), 100.0 * np.arange(len(cases))
    nodes = np.r_[np.c_[np.zeros(m), y], np.c_[np.full(m, 50), y]]
    net = park.Network(
        nodes=nodes,
        ends=np.c_[np.arange(m), np.arange(m) + m],
        lines=np.array([LineString(nodes[[i, i + m]]) for i in range(m)], dtype=object),
        way=way,
        road=[""] * m,
        open=np.ones(m, bool),
        behind=np.zeros(m, bool),
        needed=np.zeros(m, bool),
        zones=np.zeros(m, int),
        marked=marked,
        private=np.zeros(m),
        wet=np.zeros(m),
        fen=np.zeros(m),
        bare=np.zeros(m),
        field=np.zeros(m),
        forest=np.ones(m),
        ford=np.zeros(m),
        fords=[()] * m,
        sights=[()] * m,
        known=known,
        hard=np.zeros(m),
        gap=gap,
        alone=alone,
        official=~alone,
        linked=np.zeros(m, bool),
        yard=np.zeros(m),
        numbered=np.zeros(m, bool),
        graded=np.zeros(m),
        grade=np.zeros(m),
        broken=np.zeros(m, bool),
        walked=np.full(m, ""),
        own=np.zeros(m, bool),
        high=np.zeros(m),
        island=np.zeros(m, bool),
    )
    assert net.sure.tolist() == expected.tolist()
    assert net.loud.tolist() == [False] * 5 + [True] * 4, "within 300 m of the main road"


def test_the_way_under_a_line_at_a_junction():
    """Four paths meet under a point of the line: the one counts that the line follows."""
    net = _grid([(0, 0), (45, 0), (100, 0), (45, 60), (45, -60)], [(0, 1), (1, 3), (1, 4), (1, 2)])
    net.index = shapely.STRtree(net.lines)
    for points, followed in (
        ([(0, 0), (100, 0)], {0, 3}),
        ([(0, 0), (45, 0), (45, 60)], {0, 1}),
        ([(100, 0), (45, 0), (45, -60)], {3, 2}),
    ):
        _, edges = checks.ground(SimpleNamespace(network=net), LineString(points))
        assert set(edges.tolist()) == followed


def test_compare_with_openstreetmap():
    line = lambda *points: LineString(np.array(points) + (610000, 6600000))
    lines = np.array(
        [line((0, 0), (100, 0)), line((0, 50), (100, 50)), line((0, 200), (100, 200)), line((0, 300), (60, 300))]
        + [line((0, 400), (100, 400))]
    )
    known, hard, graded = witness.compare(
        lines,
        _osm(
            ({"highway": "track"}, [(-20, 3), (50, 3)]),  # beside half of the first
            ({"highway": "track", "surface": "gravel"}, [(-20, 52), (150, 48)]),  # on the second
            ({"highway": "tertiary", "surface": "asphalt"}, [(-20, 208), (150, 208)]),  # a road 8 m beside the third
            ({"highway": "tertiary", "surface": "asphalt"}, [(30, 250), (30, 350)]),  # a road across the fourth
            ({"highway": "track", "tracktype": "grade2"}, [(-20, 400), (150, 400)]),  # no surface: ETAK decides
        ),
    )
    assert known.tolist() == pytest.approx([0.5, 1, 0, 0, 1], abs=0.11)
    assert hard.tolist() == [0, 1, 0, 0, 0] and graded.tolist() == [0, 0, 0, 0, 1]


def _tile(folder, heights, corner=(610000, 6600000)):
    """A tile of tree heights with the colours of the service; `heights` is a grid of 2000 by 2000 m, north first."""
    image = Image.fromarray(np.searchsorted(list(witness.COLOURS.values()), heights).astype(np.uint8), mode="P")
    image.putpalette([v for colour in witness.COLOURS for v in colour])
    image.save(folder / f"{corner[0]}_{corner[1]}.png")


def test_gap_in_the_trees(tmp_path):
    heights = np.full((2000, 2000), 18.5)
    heights[:, 498:503] = 0.5  # an open ride from south to north, 500 m from the west edge
    heights[1000:, 1500:] = 0.5  # a clear-cut in the south-east
    _tile(tmp_path, heights)
    line = lambda x, y0, y1, x0=610000, n=6600000: LineString([(x0 + x, n + y0), (x0 + x, n + y1)])
    lines = [
        line(500, 1000, 1100),
        line(503, 1200, 1300),
        line(560, 1000, 1100),
        line(1700, 300, 400),
        line(500, 2500, 2600),
    ]
    gap = witness.gaps(np.array(lines), np.arange(5), tmp_path)
    assert gap[0] > 0.9 and gap[1] > 0.9, "on the ride, and 3 m beside it on the map"
    assert gap[2] == 0 and gap[3] == 0, "in closed forest, and where everything is low"
    assert np.isnan(gap[4]), "no tile there"


def test_neighbours_help_but_do_not_open_what_is_closed(tmp_path):
    """Five pieces of one ride. Uneven trees hide the gap over one of them; full forest stands on another."""
    heights = np.full((2000, 2000), 18.5)
    heights[:, 498:503] = 4
    heights[2000 - 1200 : 2000 - 1100, 498:503] = 16  # 1100 to 1200 m from the south: crowns reach over it
    heights[2000 - 1400 : 2000 - 1300, 498:503] = 18.5  # 1300 to 1400 m: grown over
    _tile(tmp_path, heights)
    lines = np.array([LineString([(610500.5, 6600000 + y), (610500.5, 6600100 + y)]) for y in range(1000, 1500, 100)])
    together, alone = witness.gaps(lines, np.zeros(5), tmp_path), witness.gaps(lines, np.arange(5), tmp_path)
    assert alone[1] < 0.2 < together[1] and together[3] < 0.05
    rows = witness._with_neighbours(np.arange(1.0, 6)[:, None], np.array([True, True, False, True, False]))[:, 0]
    assert rows.tolist() == [6, 6, 6, 9, 9], "two on each side, and none beyond a break"


def test_a_busy_openstreetmap_server(monkeypatch):
    """It is asked again after growing waits; an answer that was cut short does not count."""
    waits, answers = (
        [],
        [services.ServiceError("HTTP 502"), b"<html>busy</html>", b'{"remark": "runtime error: timed out"}'],
    )
    monkeypatch.setattr(services.time, "sleep", waits.append)

    def get(url, params, timeout=0):
        answer = answers.pop(0) if answers else b'{"elements": []}'
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(services, "get", get)
    assert json.loads(services.osm_ways([(59.5, 25.9)] * 3)) == {"elements": []}
    assert waits == list(services.OSM_WAITS)
    monkeypatch.setattr(services, "get", lambda *a, **k: b"busy")
    with pytest.raises(services.ServiceError, match="OpenStreetMap is busy"):
        services.osm_ways([(59.5, 25.9)] * 3)


def test_blocks():
    """Two squares joined by one path, and a dead end: a loop can't use the joining path or the dead end."""
    points = [(0, 0), (100, 0), (100, 100), (0, 100), (300, 0), (400, 0), (400, 100), (300, 100), (0, -100)]
    net = _grid(points, [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 6), (6, 7), (7, 4), (0, 8)])
    g = routes.Graph(net, np.ones(10, bool), net.length)
    assert len(set(g.block[:4])) == 1 and len(set(g.block[5:9])) == 1 and g.block[0] != g.block[5]
    assert g.block[[4, 9]].tolist() == [-1, -1]
    assert sorted(v for some in g.rings(400) for v in some) == list(range(8)) and g.rings(401) == []


def test_two_ways_that_share_no_point():
    """The cheapest way to the far corner takes the middle, where both ways round must pass. The pair avoids that."""
    #  0 - 1 - 2, with 0 - 3 - 2 over 1's neighbour: a trap for a search that keeps the cheapest way
    points = [(0, 0), (100, 0), (200, 0), (300, 0), (100, 150), (200, -150)]
    net = _grid(points, [(0, 1), (1, 2), (2, 3), (0, 5), (5, 2), (1, 4), (4, 3)])
    g = routes.Graph(net, np.ones(7, bool), net.length)
    one, two = routes._Field(g, 0, 5000, set()).two_ways(3)
    assert sorted([one, two]) == [[0, 1, 4, 3], [0, 5, 2, 3]]


def test_search_against_all_loops():
    """On nets of streets with gaps: only loops that exist, none that passes a point twice, never none where there are
    some, and nearly always the roundest of all. (On 60 nets it was 0.994 as round on average, and 0.84 at worst.)"""
    ratios, side = [], 5
    for seed in range(16):
        rng = np.random.default_rng(seed)
        points = [(x * 100 + rng.uniform(-20, 20), y * 100 + rng.uniform(-20, 20)) for y in range(5) for x in range(5)]
        ends = [(k, k + 1) for k in range(25) if k % side < 4] + [(k, k + side) for k in range(20)]
        net = _grid(points, [e for e in ends if rng.random() > 0.15])
        g = routes.Graph(net, np.ones(len(net.ends), bool), net.length)
        start = int(min(some[0] for some in g.rings(800)))
        every = {frozenset(loops.steps(net, nodes)) for nodes in every_loop(net, 800, 1200) if start in nodes}
        found = {}
        for nodes in routes._Field(g, start, 1200, set()).routes(50, 800, 1200):
            assert nodes[0] == nodes[-1] == start and len(set(nodes)) == len(nodes) - 1
            x, y = net.nodes[nodes].T
            area = abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2
            e = loops.steps(net, nodes)
            found[frozenset(e)] = 4 * np.pi * area / net.length[e].sum() ** 2
        assert set(found) <= every and bool(found) == bool(every)
        rings = [shapely.get_parts(shapely.polygonize([net.lines[e] for e in w]))[0] for w in every]
        if every:
            ratios.append(max(found.values()) / max(4 * np.pi * r.area / r.length**2 for r in rings))
    assert len(ratios) > 10 and np.mean(ratios) > 0.95 and min(ratios) > 0.8


def test_loops_are_lengthened_where_the_land_is_small():
    """Turning once or twice gives at most the outline of a small net; longer loops wind."""
    points = [(x * 100, y * 100) for y in range(5) for x in range(5)]
    ends = [(k, k + 1) for k in range(25) if k % 5 < 4] + [(k, k + 5) for k in range(20)]
    net = _grid(points, ends)
    use, cost = np.ones(40, bool), np.full(40, 100.0)
    g, links = routes.Graph(net, use, cost), loops.Links(net, use, cost, np.zeros(25, bool), also=[0])
    for shut in ((), (6,), (24, 23)):  # the last points of the way to the start, which the loop has to keep off
        found = [links.nodes(ring) for ring in routes.through(g, links, 0, 2000, 2400, 30, shut)]
        assert len(found) >= 6 and all(len(set(n)) == len(n) - 1 and 20 <= len(n) - 1 <= 24 for n in found)
        assert all(0 in n and not set(shut) & set(n) for n in found), shut


def test_meeting_its_own_path():
    square = [(0, 0), (500, 0), (500, 500), (0, 500), (0, 0)]
    assert routes.meets_itself(LineString(square)) == []
    [(first, second, metres)] = routes.meets_itself(LineString([(0, 0), (500, 0), (500, 300), (250, 300), (250, -300)]))
    assert (first, second) == pytest.approx((250, 1350), abs=20) and metres <= 20, "a crossing"
    [(first, _, metres)] = routes.meets_itself(
        LineString([(0, 0), (900, 0), (900, 400), (500, 400), (500, 3), (100, 3)])
    )
    assert first == pytest.approx(100, abs=15) and metres == pytest.approx(400, abs=30), (
        "the same path again, 3 m aside"
    )
    for turn in (25, 35, 50, 90):  # the two sides of a sharp corner are near each other, and no crossing
        up = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))]) * 800
        corner = LineString([(0, 0), (800, 0), tuple(up), (0, 0)])
        assert routes.meets_itself(corner) == [] and not routes.pinched(corner), turn
    twice = LineString([(0, 0), (500, 0), (500, 400), (250, 400), (250, 15), (0, 300)])
    assert not routes.meets_itself(twice) and routes.pinched(twice), "15 m from its own path"
    needle = LineString([(0, 0), (400, 0), (400, 20), (0, 20), (-300, 300)])
    assert routes.pinched(needle), "there and back 20 m aside"
    short = LineString([(0, 0), (400, 0), (400, 60), (412, 60), (412, 0), (800, -300)])
    assert routes.pinched(short), "and so for 60 m, 12 m aside"
    stem = LineString([(-200, 0), *square[:4], (0, 0), (-200, 0)])
    assert [round(m[2], -2) for m in routes.meets_itself(stem)] == [200], "a dead end walked out and back"
    spur = LineString([(0, 0), (200, 0), (200, 32), (203, 32), (203, 0), (400, 0), (400, 300), (0, 300), (0, 0)])
    assert [20 <= m[2] <= 35 for m in routes.meets_itself(spur)] == [True], "32 m there and back, 3 m aside"


def test_what_looks_like_rectangles():
    turn = np.linspace(0, 2 * np.pi, 60)
    box_, stairs = (
        [(0, 0), (900, 0), (900, 500), (0, 500)],
        [(0, 0), (800, 0), (800, 400), (400, 400), (400, 800), (0, 800)],
    )
    kite, round_ = [(0, 0), (500, 900), (900, 100)], np.c_[600 * np.cos(turn), 500 * np.sin(turn)]
    looks = [
        routes._square(np.array([*s, s[0]], float), LineString([*s, s[0]]).length) for s in (box_, stairs, kite, round_)
    ]
    assert looks[0] == looks[1] == 1 and looks[2] < 0.6 and looks[3] < 0.35


def test_a_rectangle_is_one_wherever_it_starts():
    corners = np.array([(0, 0), (400, 0), (400, 250), (0, 250)], dtype=float)
    points = np.concatenate([np.linspace(a, b, 6)[:-1] for a, b in zip(corners, np.roll(corners, -1, 0))])
    for start in range(len(points)):
        ring = np.roll(points, -start, 0)
        assert routes._square(np.r_[ring, ring[:1]], 1300) == pytest.approx(1)


def test_the_longest_stretch_with_no_path():
    metres = np.array([100.0, 50, 70, 30, 200])
    on = lambda *k: np.isin(np.arange(5), k)  # noqa: E731
    assert routes._longest_run(on(), metres) == 0
    assert routes._longest_run(on(1, 2, 4), metres) == 200
    assert routes._longest_run(on(0, 1, 4), metres) == 350, "over the start of a loop"
    assert routes._longest_run(on(0, 1, 2, 3, 4), metres) == 450
    assert routes._longest_run(on(0, 1, 4), metres, on(0, 1, 2, 4)) == 350, "all of it is so"
    assert routes._longest_run(on(0, 1, 3), metres, on(0, 3)) == metres[3], "of the other stretch not all"
    assert routes._longest_run(on(1, 2), metres, on(1)) == 0


def test_slopes(monkeypatch):
    """A plane that rises 3 m in 10 m to the north, with a step of 12 m at x = 100."""
    monkeypatch.setattr(park, "heights", lambda x, y: 0.3 * y + 12.0 * (x >= 100))
    lines = np.array([LineString(s) for s in ([(0, 0), (90, 0)], [(0, 0), (0, 90)], [(60, 0), (140, 0)])])
    assert park.slopes(lines) == pytest.approx([0, 0.3, 0.6])


def test_tidy_drops_side_trips_but_not_sights():
    #  0 -0- 1 -1- 2 -2- 3, and a dead end 1 -3- 4
    net = _net([(0, 1), (1, 2), (2, 3), (1, 4)], [100, 100, 100, 100], [(), (), (), ()])
    whole, main = [0, 1, 4, 1, 2, 3], [0, 1, 2, 3]
    assert routes.tidy(net, whole, side=1000) == main
    assert routes.tidy(net, whole, side=150) == whole, "longer than the limit"
    net.sights[3] = (7,)
    assert routes.tidy(net, whole, side=1000) == whole, "there is a sight"
    net.sights[1] = (7,)
    assert routes.tidy(net, whole, side=1000) == main, "the sight is seen from the main way too"
    net = _net([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], [80, 60, 30, 30, 30, 60], [()] * 6)
    assert routes.tidy(net, [0, 1, 2, 0, 2, 1, 3, 0], side=150) == [0, 1, 3, 0], "one trip in another: some of it stays"


def test_tidy_keeps_the_loop_itself():
    net = _net([(0, 1), (1, 2), (2, 0)], [500, 500, 500], [(), (), ()])
    assert routes.tidy(net, [0, 1, 2, 0], side=1000) == [0, 1, 2, 0]


def test_reading_gpx(tmp_path):
    file = tmp_path / "walk.gpx"
    file.write_text(
        '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><name>Test</name><trkseg>'
        '<trkpt lat="59.5" lon="25.9"/><trkpt lat="59.51" lon="25.9"/></trkseg></trk></gpx>'
    )
    r = checks.from_gpx(str(file))
    assert r.name == "Test" and r.line.length == pytest.approx(1114, abs=3)
    file.write_text("<gpx/>")
    with pytest.raises(routes.NoRoute, match="no track"):
        checks.from_gpx(str(file))
    with pytest.raises(routes.NoRoute, match="Can't read"):
        checks.from_gpx(str(tmp_path / "none.gpx"))


def test_inside_counts_whole_and_cut_lines():
    lines = np.array(
        [LineString([(1, 5), (9, 5)]), LineString([(5, 5), (25, 5)]), LineString([(50, 0), (60, 0)])], dtype=object
    )
    metres = park._inside(
        lines, shapely.STRtree(lines), np.array([box(0, 0, 10, 10), box(20, 0, 30, 10)], dtype=object)
    )
    assert metres.tolist() == [8, 10, 0]


def test_first_start_and_failed_download(monkeypatch, tmp_path):
    """With no data the agent hears so at once. A failed first download is told, and tried again after a minute."""
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "_state", dict(park._state, park=None, stamp=None, error="", thread=None))
    tries = []

    def fail(everything=False, say=None):
        tries.append(1)
        raise services.ServiceError("the service is down")

    monkeypatch.setattr(park, "refresh", fail)
    with pytest.raises(park.NotReady, match="first time"):
        park.load()
    park._state["thread"].join(5)
    with pytest.raises(park.NotReady, match="the service is down"):
        park.load()
    assert len(tries) == 1, "not again within a minute"
    os.utime(tmp_path / "last-attempt", (0, 0))
    with pytest.raises(park.NotReady):
        park.load()
    park._state["thread"].join(5)
    assert len(tries) == 2


def test_unknown_place_when_the_address_search_is_down(monkeypatch):
    def fail(words, most):
        raise services.ServiceError("no answer")

    monkeypatch.setattr(services, "addresses", fail)
    with pytest.raises(routes.NoRoute, match="no place called 'Xyz'.*no answer"):
        places.find(SimpleNamespace(places=[]), "Xyz")


def _gpx(tmp_path, *walks) -> Path:
    """A GPX file made up for a test. Each walk: its first moment, then (east, north, seconds after the point before)."""
    rows = []
    for start, points in walks:
        when, some = dt.datetime.fromisoformat(start), []
        for x, y, seconds in points:
            when += dt.timedelta(seconds=seconds)
            lat, lon = coords.lat_lon(x, y)
            some.append(f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}"><time>{when:%Y-%m-%dT%H:%M:%SZ}</time></trkpt>')
        rows.append(f"<trk><trkseg>{''.join(some)}</trkseg></trk>")
    file = tmp_path / "made-up.gpx"
    file.write_text(f'<gpx xmlns="http://www.topografix.com/GPX/1/1">{"".join(rows)}</gpx>')
    return file


def test_own_tracks_without_drives_and_rests(tmp_path):
    """400 m on foot, a rest in which the receiver scribbles, 300 m on foot, then 3 km by car."""
    x, y = 610_000, 6_600_000
    walk = [(x + 10 * i, y, 8) for i in range(41)]
    rest = [(x + 400 + 25 * np.cos(i), y + 25 * np.sin(i), 60) for i in range(30)]
    on = [(x + 400 + 10 * i, y, 8) for i in range(1, 31)]
    drive = [(x + 700 + 150 * i, y, 10) for i in range(1, 21)]
    ((day, line),) = tracks.read(_gpx(tmp_path, ("2024-05-04T10:00:00", walk + rest + on + drive)))
    assert day == "2024-05-04" and 660 < line.length < 860
    assert max(c[0] for c in line.coords) < x + 720, "nothing of the drive"


def test_what_a_track_adds(tmp_path):
    """A walk that follows a path 8 m beside it, leaves it for 300 m, crosses a road there, and comes back."""
    x, y = 610_000, 6_600_000
    at = lambda *points: LineString([(x + a, y + b) for a, b in points])  # noqa: E731
    path, road, far = at((0, 0), (1000, 0)), at((500, 100), (500, 400)), at((0, 900), (1000, 900))
    walk = at((0, 8), (350, 8), (350, 300), (650, 300), (650, 8), (1000, 8))
    ways = np.array([path, road, far], dtype=object)
    (new,) = tracks.unmapped(walk, ways)
    assert 850 < new.length < 950 and new.distance(at((500, 300), (501, 300))) < 1
    parts = np.array([at((0, 0), (300, 0)), at((360, 0), (640, 0)), at((700, 0), (1000, 0)), far], dtype=object)
    found = tracks.dates(parts, ["2023-02-01", "2025-07-09"], np.array([walk, at((0, 5), (300, 5))], dtype=object))
    assert found.tolist() == ["2025-07-09", "", "2023-02-01", ""], "the last day, and only where it was walked"


def test_taking_tracks_in(monkeypatch, tmp_path):
    x, y, saved = 610_000, 6_600_000, []
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "_read", lambda name: ([box(x, y, x + 5000, y + 5000)], [{}]))
    monkeypatch.setattr(park, "build", lambda walks: saved.append(tracks.load(walks)) or "network")
    eight = [(x + 1500 + 300 * np.sin(a), y + 1500 + 200 * np.sin(2 * a), 8) for a in np.linspace(0, 2 * np.pi, 160)]
    inside = ("2024-05-04T10:00:00", [(x + 10 * i, y + 500, 8) for i in range(101)])
    outside = ("2024-05-05T10:00:00", [(x + 10 * i, y + 90_000, 8) for i in range(101)])
    with pytest.raises(park.NotReady):
        park.take_tracks([_gpx(tmp_path, inside)])
    (tmp_path / "park.pickle").touch()
    assert park.take_tracks([_gpx(tmp_path, inside, outside)]) == (1, pytest.approx(1.0, abs=0.02))
    (days, lines), file = saved[0], tmp_path / "tracks.geojson"
    assert days == ["2024-05-04"] and lines[0].length == pytest.approx(1000, abs=15)
    assert file.stat().st_mode & 0o077 == 0, "only the owner may read where they have been"
    (tmp_path / "2").mkdir()
    two = [
        _gpx(where, (f"{day}T10:00:00", [(x + 10 * i, y + north, 8) for i in range(101)]))
        for where, day, north in ((tmp_path, "2024-07-01", 700), (tmp_path / "2", "2024-07-02", 900))
    ]
    assert park.take_tracks(two) == (2, pytest.approx(2.0, abs=0.04)), "each file counts"
    taken = file.read_bytes()
    two[1].write_text("<gpx><trk>")
    with pytest.raises(ValueError):
        park.take_tracks(two)
    assert file.read_bytes() == taken, "nor does one that can't be read take away the others"
    saved.pop()
    two[1].unlink(), two[1].parent.rmdir()
    park.take_tracks([_gpx(tmp_path, ("2024-06-01T10:00:00", eight))])
    assert [len(d) for d, _ in saved] == [1, 1], "the new file replaces the old one; a walk that crosses itself is one"
    assert sorted(f.name for f in tmp_path.iterdir() if f.name != "made-up.gpx") == [
        "park.pickle",
        "refresh.lock",
        "tracks.geojson",
    ]


def _short_cuts(ways, barriers=(), wild=1.0):
    ends = np.array([[2 * i, 2 * i + 1] for i in range(len(ways))])
    nodes, joined = np.array([c for w in ways for c in (w.coords[0], w.coords[-1])]), {}
    ends = np.array([[joined.setdefault(tuple(nodes[k]), k) for k in e] for e in ends])
    share = lambda some: np.full(len(some), wild)  # noqa: E731
    lines = np.array(ways, dtype=object)
    level, use = lambda some: park.slopes(some) <= park.STEEP, np.ones(len(ways), bool)
    found = land.short_cuts(nodes, ends, lines, use, share, STRtree(list(barriers)), level, 300)
    return sorted(tuple(sorted(np.round(nodes[a]).tolist() + np.round(nodes[b]).tolist())) for a, b in found)


def test_short_cuts(monkeypatch):
    """Two paths side by side, 200 m apart, that no way joins."""
    monkeypatch.setattr(park, "heights", lambda x, y: np.zeros(np.shape(x)))
    x, y = 610_000, 6_600_000
    low = [LineString([(x + a, y), (x + a + 100, y)]) for a in range(0, 1000, 100)]
    high = [LineString([(x + a, y + 200), (x + a + 100, y + 200)]) for a in range(0, 1000, 100)]
    found = _short_cuts(low + high)
    assert 3 <= len(found) <= 7, "some, but not one beside the other"
    assert _short_cuts(low + high, [box(x - 50, y + 90, x + 1050, y + 110)]) == [], "a lake lies between"
    assert _short_cuts(low + high, wild=0.5) == [], "a field lies between"
    middle = LineString([(x - 50, y + 100), (x + 1050, y + 100)])
    assert not [f for f in _short_cuts([*low, *high, middle]) if y in f and y + 200 in f], "a way lies between"
    ends = [LineString([(x + a, y), (x + a, y + 200)]) for a in (0, 500, 1000)]
    assert len(_short_cuts(low + high + ends)) < len(found), "none where the way round is short"
    monkeypatch.setattr(park, "heights", lambda x, y: np.where(np.asarray(y) > 6_600_100, 40.0, 0.0))
    assert _short_cuts(low + high) == [], "a cliff lies between"


def test_words_for_land_without_a_path():
    line = LineString([(0, 0), (1000, 0)])
    n = int(1000 / checks.STEP)
    ways = ["path"] * (n // 2) + ["no path"] * (n // 4) + ["ditch bank"] * (n - n // 2 - n // 4)
    days = ["2024-02-03"] * (n // 4) + ["2024-07-01"] * (n // 4) + [""] * (n - 2 * (n // 4))
    straight, ditch, winter, summer = checks._with_no_path(ways, days, line)
    assert straight.startswith("km 0.5 to 0.75: no path") and "along the bank of a ditch" in ditch
    assert "2024-02-03" in winter and "frost" in winter and "2024-07-01" in summer and "frost" not in summer


def _water(kind, width, *points) -> tuple[LineString, dict]:
    return LineString(points), {"tyyp_tekst": kind, "laius_tekst": width}


def test_river_banks():
    """A river that winds, and a stream with a side stream in the north. No line crosses its own river, and both keep near."""
    river = [(x, 60 * np.sin(x / 80)) for x in range(0, 2001, 10)]
    stream = [(x, 1000 + 8 * np.sin(x / 30)) for x in range(0, 1001, 5)]
    waters = (
        _water("Jõgi", "4-6 m", *river),
        _water("Oja", "1-2 m", *[p for p in stream if p[0] <= 500]),
        _water("Oja", "1-2 m", *[p for p in stream if p[0] >= 500]),
        _water("Oja", "1-2 m", *[(300, 1300), (300, 1040)]),
        _water("Kraav", "2-4 m", (0, 3000), (1000, 3000)),
    )
    lines, props = np.array([w[0] for w in waters], dtype=object), [w[1] for w in waters]
    banks = land.river_banks(np.array([], dtype=object), lines, props)
    big = [b for b in banks if b.distance(lines[0]) < 50]
    assert not any(b.crosses(lines[0]) for b in big) and 3500 < sum(b.length for b in big) < 5500, "both banks"
    points = shapely.points(np.concatenate([shapely.get_coordinates(shapely.segmentize(b, 10)) for b in big]))
    gaps = shapely.distance(points, lines[0])
    assert gaps.min() > 8 and np.quantile(gaps, 0.9) < 45, "from bend to bend"
    (small,) = [b for b in banks if b.distance(lines[1]) < 50 and b.length > 500]
    assert 900 < small.length < 1100 and small.distance(Point(600, 985)) < 15, "one bank, away from the side stream"
    assert not [b for b in banks if b.distance(lines[4]) < 100], "a ditch is no river"


def test_banks_that_lie_as_low_as_the_water():
    """A stream from west to east, 1 m deep, but not everywhere: over 300 m its north bank lies as low as the water, over 20 m elsewhere too,
    which is no hindrance, and 30 m between two swamps are dry, which is no use."""
    grid = np.full((40, 200), 5.0)  # from (0, 400) to the south-east
    grid[20, :] = 4.0  # the water, at y = 190 to 200
    for a, b in ((500, 800), (1200, 1220), (1500, 1600), (1630, 1760)):
        grid[:20, a // 10 : b // 10] = 4.1
    bank = LineString([(0, 205), (2000, 205)])
    dry, wet = land.dry_banks(np.array([bank], dtype=object), grid, 0, 400)
    told = lambda some: [tuple(round(v, -1) for v in (s.coords[0][0], s.coords[-1][0])) for s in some]  # noqa: E731
    assert told(dry) == [(0, 500), (790, 1500), (1750, 2000)] and told(wet) == [(500, 790), (1500, 1750)]
    high, none = land.dry_banks(
        np.array([bank], dtype=object), grid + np.where(np.arange(40) < 20, 2, 0)[:, None], 0, 400
    )
    assert told(high) == [(0, 2000)] and not len(none)
    grid[:20], grid[20] = 5.0, 4.6  # 0.4 m above the water is enough
    assert told(land.dry_banks(np.array([bank], dtype=object), grid, 0, 400)[0]) == [(0, 2000)]
    none, low = land.dry_banks(np.array([bank], dtype=object), np.full((40, 200), 5.0), 0, 400)
    assert not len(none) and told(low) == [(0, 2000)], "level land, where the water stands as high as the bank"


def test_ditches_go_on_through_junctions():
    """A main ditch with a side ditch every 100 m, which cuts it into pieces. Three short ones that meet are no long one."""
    main = [_water("Kraav", "2-4 m", (x, 0.05 * x), (x + 100, 0.05 * x + 5)) for x in range(0, 600, 100)]
    side = [_water("Kraav", "2-4 m", (x, 0.05 * x), (x + 10, 0.05 * x + 150)) for x in range(100, 600, 100)]
    bend = [_water("Kraav", "2-4 m", (2000, 0), (2200, 0)), _water("Kraav", "2-4 m", (2200, 0), (2300, 173))]
    bend.append(_water("Kraav", "2-4 m", (2200, 0), (2270, -120)))
    waters = [*main, *side, *bend]
    lines, props = np.array([w[0] for w in waters], dtype=object), [w[1] for w in waters]
    (bank,) = land.ditch_banks(lines, props)
    assert bank.length == pytest.approx(600, abs=5) and bank.centroid.y < 15, "one bank, without the side ditches"
    ring = shapely.get_parts(
        shapely.multilinestrings(
            [
                [(np.cos(a), np.sin(a)), (np.cos(b), np.sin(b))]
                for a, b in zip(np.linspace(0, 2 * np.pi, 25)[:-1], np.linspace(0, 2 * np.pi, 25)[1:])
            ]
        )
    )
    assert len(land._strokes(shapely.transform(ring, lambda c: c * 100))) == 1, "a ring ends"


def _hills(rows=120, columns=200) -> tuple[np.ndarray, np.ndarray]:
    """Land that rises to the south, with a ridge 3 m high along a bent line, a low one of 0.4 m, and a step of 5 m."""
    south, east = np.mgrid[0:rows, 0:columns].astype(float)
    crest = 30 + 6 * np.sin(east / 25)
    ground = 0.02 * 10 * south + 3 * np.exp(-(((south - crest) / 2.5) ** 2)) * ((east > 20) & (east < 180))
    ground += 0.4 * np.exp(-(((south - 65) / 2.5) ** 2)) + 5 / (1 + np.exp(-(south - 95) / 1.5))
    return ground.astype(np.float32), crest


def test_ridges():
    ground, crest = _hills()
    (line,) = land.ridges(ground, 600_000, 6_600_000)
    points = shapely.get_coordinates(shapely.segmentize(line, 10))
    true = 6_600_000 - (np.interp((points[:, 0] - 600_000) / 10 - 0.5, np.arange(200), crest[0]) + 0.5) * 10
    off = np.abs(points[:, 1] - true)
    assert 1500 < line.length < 1800 and np.quantile(off, 0.95) < 10 and off.max() < 20, "it runs on the crest"
    assert len(land.ridges(ground[50:], 600_000, 6_600_000)) == 0, "neither a low swell nor a step is a ridge"


def test_low_ridges_in_bogs():
    """Half as high and half as long as elsewhere, on the islands in a bog and between two bogs as well, and none twice."""
    south, east = np.mgrid[0:200, 0:200].astype(float)
    ridge = lambda row, a, b, high: high * np.exp(-(((south - row) / 2) ** 2)) * ((east >= a) & (east < b))  # noqa: E731
    ground = ridge(20, 20, 40, 0.8) + ridge(20, 150, 170, 0.8)  # in a bog, and where there is none
    ground += ridge(40, 20, 27, 0.8) + ridge(40, 60, 100, 0.3)  # too short, and too low
    ground += ridge(60, 20, 60, 3) + ridge(60, 60, 80, 0.65)  # a high one that goes on as a low one
    ground += ridge(80, 20, 40, 0.8)  # on an island in the bog
    ground += ridge(105, 20, 40, 0.8)  # on the strip between two bogs
    ground += ridge(180, 20, 40, 0.8)  # in a bog that is too small
    area = lambda x0, y0, x1, y1: box(600_000 + x0, 6_600_000 - y1, 600_000 + x1, 6_600_000 - y0)  # noqa: E731
    bogs = [area(0, 0, 1200, 1010) - area(150, 680, 450, 960), area(0, 1090, 1200, 1500), area(150, 1750, 450, 1850)]
    ground, bogs = ground.astype(np.float32), np.array(bogs, dtype=object)
    (high,) = usual = land.ridges(ground, 600_000, 6_600_000)
    found = land.bog_ridges(ground, 600_000, 6_600_000, bogs, usual)
    rows = [(6_600_000 - np.array(line.coords)[:, 1].mean()) / 10 - 0.5 for line in found]
    assert sorted(np.round(rows).tolist()) == [20, 60, 80, 105]
    assert all(120 <= line.length <= 230 and line.centroid.x < 601_000 for line in found)
    assert min(line.distance(high) for line in found) >= 19.9, "only where the high one ends"
    assert len(land.bog_ridges(ground, 600_000, 6_600_000, bogs[:0], usual)) == 0, "a land without bogs"


def test_edges_of_terraces():
    south, _ = np.mgrid[0:120, 0:200].astype(np.float32)
    step = 10 + 5 / (1 + np.exp(-(south - 60)))  # flat land, and 5 m higher from row 60 on
    (line,) = land.edges(step, 600_000, 6_600_000)
    row = (6_600_000 - shapely.get_coordinates(shapely.segmentize(line, 10))[:, 1]) / 10 - 0.5
    assert line.length > 1700 and row.min() > 60 and row.max() < 66, "along the top of the step, not on its slope"
    assert len(land.ridges(step, 600_000, 6_600_000)) == 0
    for ground, why in (
        (10 + 0.3 * (step - 10), "1.5 m are no edge"),
        (10 + south, "an even slope has none, however steep"),
        (step - 16, "nor has the bottom of the sea"),
    ):
        found = land.edges(ground, 600_000, 6_600_000)
        assert not [line for line in found if 6_598_900 < line.centroid.y < 6_599_900], (
            why
        )  # not at the edge of the sheet
    ridge, _ = _hills()
    assert len(land.edges(ridge[:80], 600_000, 6_600_000)) == 1, "a sharp ridge is an edge too, a low swell is none"


def test_the_end_of_a_ridge_leads_on():
    """Straight to the nearest way, if that is near and nothing lies between; not over another way."""
    path, road = LineString([(0, 0), (500, 0)]), LineString([(0, 20), (500, 20)])
    ridge = LineString([(100, 60), (100, 300)])
    fine, all_of_it = lambda some: np.ones(len(some), bool), lambda some: np.ones(len(some))
    nothing = STRtree([Point(0, 900)])

    def tried(ways, soft, follows, wild=all_of_it, barriers=nothing, within=150):
        ways = np.array(ways, dtype=object)
        found = land.lead_on(ways, np.array(follows), np.array(soft), wild, barriers, fine, within)
        return [(round(line.length), way, round(at)) for line, way, at in found]

    assert tried([path, ridge], [True, True], [False, True]) == [(60, 0, 100)], "its other end is too far from any way"
    assert tried([path, ridge], [True, True], [False, True], within=50) == []
    assert tried([path, road, ridge], [True, False, True], [False, False, True]) == [], "a road lies between"
    assert tried([path, road, ridge], [True, True, True], [False, False, True]) == [(40, 1, 100)], "the nearest one"
    assert tried([path, ridge], [True, True], [False, True], wild=lambda some: np.zeros(len(some))) == [], "a field"
    assert tried([path, ridge], [True, True], [False, True], barriers=STRtree([box(90, 20, 110, 30)])) == []


def test_a_ridge_is_not_led_back_to_where_it_came_from():
    """An end that is on a way needs no link, and the other one goes on to the next way, also if the first one is nearer. Until
    2026-12-25 one link in ten led back, and the ridge was a dead end."""
    path, ridge, ahead = (LineString(p) for p in ([(0, 0), (500, 0)], [(500, 0), (560, 30)], [(640, -100), (640, 100)]))
    long, two = LineString([(0, 0), (0, 300), (400, 300), (400, 100)]), LineString([(470, 0), (550, 30)])
    halves = LineString([(0, 0), (500, 0)]), LineString([(900, 0), (500, 0)])
    fine, nothing = lambda some: np.ones(len(some), bool), STRtree([Point(0, 900)])

    def tried(*ways):
        follows = np.arange(len(ways)) == 1
        found = land.lead_on(np.array(ways, dtype=object), follows, ~np.isin(ways, []), fine, nothing, fine, 150)
        return [line.coords[:] for line, _, _ in found]

    assert tried(path, ridge) == [] and tried(path, ridge, ahead) == [[(560, 30), (640, 30)]]
    assert tried(path, long) == [[(400, 100), (400, 0)]], "that one closes a ring of 1.4 km"
    for some in (halves, halves[::-1], (LineString([(0, 0), (900, 0)]),)):
        assert tried(some[0], two, *some[1:], ahead) == [[(550, 30), (640, 30)]], "nor if the path is drawn as two ways"


def test_lines_without_shapes():
    lines = np.array([LineString([(0, y), (100, y)]) for y in (0, 10, 200)], dtype=object)
    left = land.without(
        lines, shapely.box(-10, -10, 60, 50), np.array([shapely.box(20, 5, 40, 15), shapely.box(30, 5, 50, 15)])
    )
    assert [round(line.length) for line in left] == [60, 30], "cut at the edge of the area and at the shapes"


def test_hooks_at_the_end_of_a_ridge():
    hook = np.array([(4.3, -4.5), (0, 0), (21, -19), (40, -40), (60, -60)], dtype=float)
    assert land._no_hooks(hook).tolist() == [[4.3, -4.5], [21, -19], [40, -40], [60, -60]]
    assert land._no_hooks(hook[1:]).tolist() == hook[1:].tolist()


def test_jumps_over_ditches():
    many = [routes._jumps(at, 420.0) for at in ([], [50.0], [105.0, 115.0], [50.0, 170.0], [50.0, 170.0, 370.0])]
    assert many == [0, 1, 1, 2, 3]
    assert routes._jumps([2.0, 415.0], 420.0) == 1, "the same ditch at the start and the end"
    assert [routes._jumps([gap * k for k in range(4)], 6000.0) for gap in (40, 26, 24, 8)] == [4, 4, 2, 1]


def test_two_ditches_on_one_way_are_two_jumps():
    """Each is counted where it lies, whichever way one walks: 51 m apart is not one jump."""
    net = _grid([(0, 0), (100, 0), (200, 0)], [(0, 1), (2, 1)])
    net.ford, net.fords, net.grounds = np.array([2, 2]), [(20.0, 71.0), (10.0,)], np.zeros((2, 7))
    for nodes, at in (([0, 1, 2], [20, 71, 190]), ([2, 1, 0], [10, 129, 180])):
        found = routes.Facts(net, nodes).fords
        assert sorted(found) == pytest.approx(at) and routes._jumps(found, 1000.0) == 3


def test_side_slopes(monkeypatch):
    monkeypatch.setattr(park, "heights", lambda x, y: 0.6 * np.asarray(y))
    along, up = LineString([(0, 0), (80, 0)]), LineString([(0, 0), (0, 80)])
    assert park._side_slopes(np.array([along, up], dtype=object)) == pytest.approx([0.6, 0.0], abs=0.01)


# ------------------------------------------------------------------------------- what once went wrong


def _small_park(
    ways=(), kinds=(), streams=(), zones=(), crossings=(), places=(), water=(), fields=(), official=(), names=()
):
    """A park of a few straight ways, for the check."""
    lines = np.array([LineString(w) for w in ways] or [LineString([(0, 9e5), (9, 9e5)])], dtype=object)
    way = np.array([park.WAY_NAMES.index(k) for k in kinds] or [0])
    m = len(lines)
    net = SimpleNamespace(lines=lines, way=way, index=shapely.STRtree(lines), open=np.ones(m, bool))
    net.road = list(names) or [""] * m
    net.gravelled, net.good, net.official = np.zeros(m, bool), park.SOFT[way], np.array(official or [True] * m)
    net.marked, net.own = np.zeros(m), way == park.WAY_NAMES.index("own track")
    shapes = lambda some, values: park.Shapes(np.array(some or [Point(9e5, 9e5)], dtype=object), values or [""])  # noqa: E731
    return SimpleNamespace(
        network=net,
        streams=shapes([LineString(s) for s, _ in streams], [v for _, v in streams]),
        crossings=shapes([Point(c) for c in crossings], [""] * len(crossings)),
        water=shapes([shape for shape, _ in water], [name for _, name in water]),
        fields=shapes(list(fields), [""] * len(fields)),
        zones=[park.Zone(n, when, "", shape) for n, when, shape in zones],
        places=list(places),
    )


def test_a_stretch_that_is_walked_twice_counts_twice():
    there_and_back = LineString([(0, 0), (100, 0), (0, 0)])
    assert coords.passes(there_and_back, np.array([box(20, -5, 50, 5)])) == [(0, 20, 30), (0, 150, 30)]
    bent = LineString([(0, 0), (30, 0), (30, 0), (30, 20), (90, 20)])
    assert coords.passes(bent, np.array([box(10, -5, 40, 25)])) == [(0, 10, pytest.approx(50))], (
        "one stretch round a corner"
    )
    assert routes.walked_again(LineString([(0, 0), (500, 0)])) == 0
    for metres in (55, 150, 500):  # out and back: the half of it
        assert routes.walked_again(LineString([(0, 0), (metres, 0), (0, 0)])) == pytest.approx(0.5, abs=0.02)
    assert routes.walked_again(LineString([(0, 0), (90, 0)] * 4)) == pytest.approx(6 / 7, abs=0.02), (
        "one short way 7 times"
    )
    for ring in ([(0, 0), (300, 0), (300, 200), (0, 200), (0, 0)], [(0, 0), (300, 0), (150, 260), (0, 0)]):
        assert routes.walked_again(LineString(ring)) == 0, "where a loop closes nothing is walked twice"
    around = LineString([(0, 0), (300, 0), (300, 200), (0, 200), (0, 0), (100, 0)])
    assert routes.walked_again(around) == pytest.approx(100 / around.length, abs=0.01), "100 m further than once round"


def test_a_road_beside_a_ditch_is_no_bridge():
    wide, line = ([(50, -99), (50, 99)], ("ditch", 8)), LineString([(0, 0), (100, 0)])
    checked = lambda **more: checks._streams(_small_park(streams=[wide], **more), line)  # noqa: E731
    assert checked()[0] == 1 and len(checked()[1]) == 1
    assert len(checked(ways=[[(0, 8), (45, 8)]], kinds=["gravel road"])[1]) == 1, "it stops before the ditch"
    assert checked(ways=[[(0, 8), (99, 8)]], kinds=["gravel road"])[1] == [], "it leads over the ditch, 8 m away"
    assert len(checked(ways=[[(0, 8), (99, 8)]], kinds=["path"])[1]) == 1, "a path needs a bridge of its own"
    assert checked(crossings=[(50, 9)])[1] == []
    back = checks._streams(_small_park(streams=[wide]), LineString([(0, 0), (100, 0), (0, 0)]))
    assert back[0] == 2 and [at for at, *_ in back[1]] == [50, 150]


def test_nothing_found_is_not_everything():
    """If no address of that name is in the park, no other place near by is told in its stead."""
    here = SimpleNamespace(places=[park.Place("Koht", "sight", "x", 610_000, 6_600_000)])
    spot = park.Place("", "point", "point", 610_000, 6_600_000)
    assert places.around(here, spot, some=[]) == [] and len(places.around(here, spot)) == 1


def test_a_line_in_the_water():
    """Along in a river, as a receiver draws a walk on the bank, or straight over a pond; not on a bridge or a road."""
    river, line = (box(20, -5, 60, 5), "Loobu jõgi"), LineString([(0, 0), (100, 0)])
    told = lambda known=(), **more: checks._in_water(_small_park(water=[river], **more), line, list(known))  # noqa: E731
    assert told() == [(20, "40 m lie in the water on the map (Loobu jõgi): keep to the bank")]
    assert told(ways=[[(0, 0), (99, 0)]], kinds=["gravel road"]) == []
    assert told(crossings=[(40, 3)])[0][1].startswith("16 m lie"), "a bridge covers only what is right beside it"
    narrow = _small_park(water=[(box(30, -5, 50, 5), "Loobu jõgi")], crossings=[(40, 3)])
    assert checks._in_water(narrow, line, []) == []
    assert len(told(ways=[[(0, 0), (99, 0)]], kinds=["own track"])) == 1
    assert told(known=[41.0]) == [], "that crossing is in the list already"
    small = _small_park(water=[(box(30, -50, 40, 50), "Tiik")])
    assert checks._in_water(small, line, []) == [(30, "10 m lie in the water on the map (Tiik): keep to the bank")]


def test_roads_that_a_walk_meets():
    main, gravel = [(500, -400), (500, 400)], [(800, -400), (800, 0), (2000, 0)]
    here = _small_park([main, gravel], ["main road", "gravel road"])
    there = LineString([(0, 0), (1500, 0)])
    assert checks._roads(here, there, False) == (["km 0.5 main road"], ["km 0.8 to 1.5 along gravel road"])
    major, others = checks._roads(here, LineString([(0, 0), (700, 0), (0, 0)]), False)
    assert major == ["km 0.5 main road", "km 0.9 main road"] and others == [], "each time that one crosses it"
    ring = LineString([(500, 0), (600, 0), (600, 100), (400, 100), (400, 0), (500, 0)])
    assert checks._roads(here, ring, True)[0] == ["km 0.0 main road", "km 0.3 main road"], "start and end are one place"


def test_a_crossing_between_two_points_is_noticed():
    """The last leg crosses the first one just before it ends: no two points every 10 m lie close together."""
    line = LineString([(0, 0), (200, 0), (200, -99), (100, -99), (100, 1)])
    assert checks._own_path(line) == "km 0.1 meets km 0.5"
    assert checks._own_path(LineString([(0, 0), (200, 0), (200, 99), (0, 99), (0, 0)])) == "no"
    over_the_start = LineString([(0, 0), (100, 0), (100, -91), (5, -91), (5, 1)])
    assert checks._own_path(over_the_start) != "no", "the first and the last leg cross 5 m from the start"
    assert "is walked again about km" in checks._own_path(LineString([(0, 0), (150, 0), (0, 0)]))


@pytest.mark.parametrize(
    "parts, length",
    [
        ([[(59.5, 25.9), (59.501, 25.9)], [(59.5015, 25.9), (59.503, 25.9)]], 334),  # a pause
        ([[(59.5, 25.9), (59.501, 25.9)], [(59.56, 25.9), (59.561, 25.9)]], "2 parts, up to 6.6 km from each other"),
        ([[(59.5, 25.9), (59.5, 25.9)]], "of 50 m or more"),
        ([[(59.5, 25.9), (59.50001, 25.9)]], "of 50 m or more"),
        ([[(59.5, 25.9), (100, 25.9)]], "outside Estonia"),
        ([[(25.9, 59.5), (25.9, 59.6)]], "outside Estonia"),
        ([[(59.5, "x"), (59.6, 25.9)]], "a point without coordinates"),
    ],
)
def test_reading_a_gpx_file(tmp_path, parts, length):
    points = lambda some: "".join(f'<trkpt lat="{a}" lon="{o}"/>' for a, o in some)  # noqa: E731
    file = tmp_path / "x.gpx"
    file.write_text("<gpx><trk>" + "".join(f"<trkseg>{points(p)}</trkseg>" for p in parts) + "</trk></gpx>")
    if isinstance(length, str):
        with pytest.raises(routes.NoRoute, match=length):
            checks.from_gpx(str(file))
    else:
        assert checks.from_gpx(str(file)).line.length == pytest.approx(length, abs=2)


def test_only_the_tracks_of_a_gpx_file_count(tmp_path):
    """Not what a program has put into its extensions, however long that is. And a way on to a stop, as files of before 2026-12-25 have it,
    is a part of the route, so that the check tells what lies on it."""
    track = lambda tag, *some: "".join(f'<{tag} lat="{a}" lon="{o}"/>' for a, o in some)  # noqa: E731
    way = lambda name, *some: f"<trk><name>{name}</name><trkseg>{track('trkpt', *some)}</trkseg></trk>"  # noqa: E731
    more = f'<extensions><x:trk xmlns:x="urn:x"><x:trkseg>{track("x:trkpt", (59.5, 25.6), (59.6, 25.6))}</x:trkseg></x:trk></extensions>'
    file = tmp_path / "x.gpx"
    file.write_text(f"<gpx>{way('Mine', (59.5, 25.7), (59.503, 25.7))}{more}</gpx>")
    route = checks.from_gpx(str(file))
    assert route.name == "Mine" and route.line.length == pytest.approx(334, abs=2)
    ways = way("Mine", (59.5, 25.7), (59.503, 25.7)) + way("Way from the end to Seal", (59.503, 25.7), (59.51, 25.7))
    file.write_text(f"<gpx>{way('Way to the start from Siin', (59.49, 25.7), (59.5, 25.7))}{ways}</gpx>")
    route = checks.from_gpx(str(file))
    assert route.name == "Mine" and route.line.length == pytest.approx(1114, abs=5) and route.access["place"] == "Siin"


def test_a_server_that_repeats_a_page(monkeypatch):
    asked = []
    page = json.dumps({"features": [{"id": str(i)} for i in range(services.PAGE)], "numberMatched": services.PAGE})
    monkeypatch.setattr(services, "get", lambda *a, **k: asked.append(1) or page.encode())
    with pytest.raises(services.ServiceError, match="twice"):
        services.features("x", "y")
    assert len(asked) == 2


def test_files_are_written_one_at_a_time_and_for_the_owner(tmp_path):
    file = tmp_path / "same.json"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: park._write(file, b"%d" % i * 1000), range(64)))
    assert len(set(file.read_text())) <= 2 and list(tmp_path.iterdir()) == [file], "no half file, and no draft is left"
    assert file.stat().st_mode & 0o077 == 0
    park._write(file, b"x", private=False)
    assert file.stat().st_mode & 0o777 == 0o644, "what is exported may be read by others"


def _fresh(monkeypatch, tmp_path, builds):
    """A data folder with all layers, built today by this version."""
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "OWNER", tmp_path / "owner.json")
    monkeypatch.setattr(park, "_state", dict(park._state, park=None, stamp=None, error=""))
    monkeypatch.setattr(park, "renew", lambda **k: False)
    today = dt.date.today().isoformat()
    made = SimpleNamespace(date=today, complete=True)
    monkeypatch.setattr(park, "build", lambda: builds.append(1) or made)
    (tmp_path / "layers").mkdir()
    for n in park.LAYERS:
        (tmp_path / "layers" / f"{n}.geojson").write_text("{}")
    (tmp_path / "layers" / "osm.json").write_text("{}")
    (tmp_path / "layers" / "heights.npz").touch()
    index = {n: {"layer": v[0], "count": 1, "date": today} for n, v in park.LAYERS.items()} | {"osm": {"date": today}}
    (tmp_path / "layers" / "index.json").write_text(json.dumps(index))
    return made


def test_only_one_process_moves_to_a_new_version(monkeypatch, tmp_path):
    builds = []
    _fresh(monkeypatch, tmp_path, builds)
    (tmp_path / "park.pickle").write_bytes(pickle.dumps((1, "of an old version")))
    with park._alone(), pytest.raises(park.NotReady, match="Another process"):
        park.load()
    assert builds == []
    assert park.load().complete and builds == [1]
    assert pickle.loads((tmp_path / "park.pickle").read_bytes())[0] == park.FORMAT


def test_a_build_that_was_broken_off_is_made_up_for(monkeypatch, tmp_path):
    builds = []
    _fresh(monkeypatch, tmp_path, builds)
    park._save("built before the bans came in")
    monkeypatch.setattr(park, "_second_source", lambda *a: (False, {}))
    os.utime(tmp_path / "park.pickle", (1, 1))
    assert park._behind() and park.refresh() == {} and builds == [1]
    assert not park._behind() and park.refresh() == {} and builds == [1], "and only once"


def test_a_layer_that_got_lost_is_fetched_again(monkeypatch, tmp_path):
    asked = []
    _fresh(monkeypatch, tmp_path, [])
    park._save("x")
    (tmp_path / "layers" / "fields.geojson").unlink()
    monkeypatch.setattr(park, "_second_source", lambda *a: (False, {}))
    monkeypatch.setattr(park, "_download", lambda name, had: asked.append(name) or 1)
    park.refresh()
    assert asked == ["fields"]


def test_the_day_of_the_last_walk():
    """Walks of one day count together, those of different days do not; the last day counts, not the nearest line."""
    way = np.array([LineString([(0, 0), (300, 0)])], dtype=object)
    beside = lambda a, b, y: LineString([(a, y), (b, y)])  # noqa: E731
    day = lambda *walks: tracks.dates(way, [d for d, _ in walks], np.array([w for _, w in walks], dtype=object))[0]  # noqa: E731
    assert day(("2021-05-01", beside(0, 300, 0)), ("2026-02-01", beside(0, 300, 5))) == "2026-02-01"
    assert day(("2021-05-01", beside(0, 110, 0)), ("2026-02-01", beside(190, 300, 0))) == ""
    assert day(("2021-05-01", beside(0, 110, 0)), ("2021-05-01", beside(190, 300, 0))) == "2021-05-01"
    assert day(("", beside(0, 300, 0))) == tracks.UNDATED
    assert day(("", beside(0, 300, 0)), ("2021-05-01", beside(0, 300, 5))) == "2021-05-01"


def test_an_import_without_walks_is_refused(tmp_path):
    x, y, area = 610_000, 6_600_000, box(600_000, 6_590_000, 620_000, 6_610_000)
    walk = _gpx(tmp_path, ("2024-05-04T10:00:00", [(x + 10 * i, y, 8) for i in range(41)]))
    assert tracks.collect([walk], area)[1] == (1, pytest.approx(0.4, abs=0.01))
    planned = tmp_path / "planned.gpx"
    planned.write_text('<gpx><rte><rtept lat="59.501" lon="25.9"/><rtept lat="59.503" lon="25.9"/></rte></gpx>')
    with pytest.raises(ValueError, match="stay as they are"):
        tracks.collect([planned], area)


def test_a_map_is_asked_for_on_a_coarse_grid(monkeypatch):
    """The service does not learn the exact place, and the picture still shows it: here each pixel tells where it lies."""
    asked = []

    def picture(service, layer, area, width, height):
        asked.append(area)
        x = np.linspace(area[0], area[2], width, endpoint=False) - 600_000
        y = 6_600_000 - np.linspace(area[3], area[1], height, endpoint=False)
        red, green = np.meshgrid(x / 4, y / 4)
        return Image.fromarray(np.dstack([red, green, 0 * red]).astype(np.uint8))

    monkeypatch.setattr(services, "picture", picture)
    area = (600_123.4, 6_599_456.7, 600_343.4, 6_599_676.7)
    sheet = output._Sheet("photo", area, 500, 500)
    assert asked == [(600_100, 6_599_400, 600_400, 6_599_700)] and sheet.image.size == (500, 500)
    red, green, _ = sheet.image.getpixel((0, 0))
    assert red == pytest.approx(123.4 / 4, abs=1.5) and green == pytest.approx((6_600_000 - 6_599_676.7) / 4, abs=1.5)
    for wide, step in ((900, 100), (2500, 250), (9000, 500)):
        output._Sheet("photo", (600_001, 6_600_001, 600_001 + wide, 6_600_001 + wide), 700, 700)
        assert all(v % step == 0 for v in asked[-1])


def test_close_ups_show_closed_zones_and_know_the_length(monkeypatch):
    white = lambda service, layer, area, width, height: Image.new("RGB", (width, height), "white")  # noqa: E731
    monkeypatch.setattr(services, "picture", white)
    may, october = dt.date(2027, 5, 1), dt.date(2027, 10, 1)
    zone = ("Hara soo", [(201, 831)], box(610_400, 6_599_000, 611_000, 6_601_000))
    here = _small_park(zones=[zone])
    route = routes.Route("x", "x", ["x"], LineString([(610_000, 6_600_000), (611_000, 6_600_000)]))
    closed, open_ = (np.asarray(output.draw_spots(here, route, "photo", [0.7], day)) for day in (may, october))
    reddish = lambda picture: int((picture[..., 0].astype(int) - picture[..., 1] > 25).sum())  # noqa: E731
    assert reddish(closed) > 50_000 > reddish(open_)
    for km in ([100], [-0.2], [0.5, 1.2], [1.02]):
        with pytest.raises(routes.NoRoute, match="is not on the route, which is 1.0 km long"):
            output.draw_spots(here, route, "photo", km, None)


def test_a_gpx_file_tells_the_closures_but_not_when_the_owner_walked(monkeypatch, tmp_path):
    monkeypatch.setattr(park, "heights", lambda x, y: np.zeros(len(x)))
    way = {"place": "bus stop Koht", "metres": 500, "points": [(609_500, 6_600_000), (610_000, 6_600_000)]}
    route = routes.Route("x", "x", ["x"], LineString([(610_000, 6_600_000), (611_000, 6_600_000)]), way)
    zone = {
        "zone": "Hara soo",
        "closed": "1 Feb to 31 Aug",
        "metres_inside": 300,
        "from_km": [0.4],
        "closed_that_day": True,
    }
    there = {
        "closed_zones_on_the_route": [zone | {"from_km": [0.1]}],
        "closed_zones_at_its_edge": [],
        "major_asphalt_roads_crossed": ["km 0.25 main road Tallinna-Narva"],
        "look_at_on_site": ["km 0.3: 40 m over a field, with no road or path on the official map"],
    }
    facts = {
        "km": 1.0,
        "date": "2027-05-01",
        "data_date": "2026-12-22",
        "sights": [],
        "camp_sites_within_500_m": [],
        "closed_zones_on_the_route": [zone],
        "closed_zones_at_its_edge": [],
        "major_asphalt_roads_crossed": "none",
        "the_way_to_the_start": there,
        "look_at_on_site": [
            "km 0.1 to 0.3: on no map, but in your own track of 2025-01-03; that was in winter, and without frost a bog may stop you",
            "km 0.5 to 0.6: on no map, but in a track of yours that has no date",
        ],
    }
    words = output.gpx(route, facts)
    assert words.count("Hara soo: closed 1 Feb to 31 Aug, also on") >= 3 and "the way to the start" in words
    assert "2025" not in words and "your" not in words and words.count("walked before") == 2 and "in winter" in words
    spots = {
        p.find("./{*}desc").text: p
        for p in ET.fromstring(words.encode()).iter("{http://www.topografix.com/GPX/1/1}wpt")
    }
    for text, east in (("Tallinna-Narva", 609_750), ("over a field", 609_800)):  # on the way there, not on the route
        point = next(p for d, p in spots.items() if text in d)
        assert coords.x_y(float(point.get("lat")), float(point.get("lon")))[0] == pytest.approx(east, abs=2)
        assert "on the way to the start" in point.find("./{*}name").text
    file = tmp_path / "x.gpx"
    file.write_text(words)
    back = checks.from_gpx(str(file))
    assert back.line.length == pytest.approx(1000, abs=1) and back.access["place"] == "bus stop Koht"
    assert back.access["points"][0] == pytest.approx((609_500, 6_600_000), abs=0.1), "the check of the file sees it too"


def test_an_address_near_a_place(monkeypatch):
    here = _small_park(places=[park.Place("Koht", "sight", "x", 610_000, 6_600_000)])
    here.covered = box(600_000, 6_590_000, 620_000, 6_610_000)
    monkeypatch.setattr(server.parks, "load", lambda: here)
    two = [
        *((f"Metsa tee, far away {i}", 650_000, 6_600_000) for i in range(6)),  # the service knows all of Estonia
        ("Metsa tee 1", 610_500, 6_600_000),
        ("Metsa tee 2", 610_100, 6_600_000),
        ("Metsa tee 3", 617_000, 6_600_000),
    ]
    monkeypatch.setattr(services, "addresses", lambda words, most: two[:most])
    names = lambda **more: [p["name"] for p in server.find_place(name="Metsa tee", **more)["places"]]  # noqa: E731
    assert names(near="Koht") == ["Metsa tee 2", "Metsa tee 1"], "the nearest first, and none too far away"
    assert names(near="Koht", limit=1) == ["Metsa tee 2"] and len(names(limit=2)) == 2


def test_the_car_belongs_to_a_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "DATA", tmp_path)
    line = LineString([(610_000, 6_600_000), (611_000, 6_600_000)])
    plain, *cars = (
        routes.save(routes.Route("", "x", ["x"], line, access, car)).id
        for access, car in ((None, None), (None, (1.0, 2.0)), ({"place": "a", "points": [(1, 2)]}, (1.0, 2.0)))
    )
    assert len({plain, *cars}) == 3 and routes.read(plain).car is None
    assert plain == "x-1km-" + hashlib.sha1(b"[[610000.0, 6600000.0], [611000.0, 6600000.0]]").hexdigest()[:5]


def test_what_a_tool_may_do():
    """An agent's program asks the user before a tool that is not only for reading, or that sends requests out."""
    hints = {t.name: t.annotations for t in asyncio.run(server.mcp.list_tools())}
    asks = {"find_place", "search_routes", "plot_route", "draw_map", "park_data"}  # a place may be a street address
    assert {n for n, a in hints.items() if a.open_world_hint} == asks
    assert {n for n, a in hints.items() if not a.read_only_hint} == {"draw_map", "export_gpx", "park_data"}


def _walk(start, *points, x=610_000, y=6_600_000):
    """Points of a recorded walk: metres from a corner, and the seconds since the point before."""
    return start, [(x + a, y + b, s) for a, b, s in points]


def test_a_walk_with_few_points_is_no_scribble(tmp_path):
    """Once round a square of 200 m with a point every 100 m: it is back at the start, but after 800 m."""
    corners = [(0, 0), (100, 0), (200, 0), (200, 100), (200, 200), (100, 200), (0, 200), (0, 100), (0, 0)]
    ((_, line),) = tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *((a, b, 80) for a, b in corners))))
    assert line.length == pytest.approx(800, abs=1)


def test_each_walk_has_its_own_day(tmp_path):
    """One part of a file can hold two walks; the day is that of Estonia, not of Greenwich."""
    first = [(10 * i, 0, 8) for i in range(20)]
    second = [(700, 0, 86_400), *((700 + 10 * i, 0, 8) for i in range(1, 20))]
    found = tracks.read(_gpx(tmp_path, _walk("2024-05-04T21:30:00", *first, *second)))
    assert [day for day, _ in found] == ["2024-05-05", "2024-05-06"], (
        "half past nine in Greenwich is past midnight here"
    )
    ride = tracks.read(
        _gpx(
            tmp_path,
            _walk("2024-05-04T10:00:00", *first, (300, 0, 3600), *((300 + 10 * i, 0, 8) for i in range(1, 20))),
        )
    )
    assert len(ride) == 2, "nobody knows how one got on in that hour"


def test_a_clock_that_stands_still_shows_no_walk(tmp_path):
    for step in (0, -1):
        assert tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *((20 * i, 0, step) for i in range(12))))) == []


def test_the_receiver_leaps(tmp_path):
    """90 m in a second: two walks, and none over the ground between them."""
    points = [(20 * i, 0, 15) for i in range(9)] + [(250, 0, 1)] + [(250 + 20 * i, 0, 15) for i in range(1, 9)]
    walks = [line for _, line in tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *points)))]
    assert [round(line.length, -1) for line in walks] == [160, 160]


def test_a_walk_that_enters_the_area(tmp_path):
    """A long straight stretch has points only at its ends: it is cut at the edge, not left out."""
    area = box(600_000, 6_591_000, 620_000, 6_610_000)
    line = LineString([(610_000, 6_590_000), (610_000, 6_592_000)])
    (inside,) = tracks._within(line, area)
    assert inside.length == pytest.approx(1000, abs=0.1) and len(inside.coords) == 2
    twice = LineString([(610_000, 6_590_900), (610_000, 6_591_106), (610_020, 6_591_106), (610_020, 6_590_900)])
    assert [round(p.length) for p in tracks._within(twice, area)] == [232], "106 m in, 20 along, 106 out"
    assert tracks._within(LineString([(0, 0), (1, 1)]), area) == []


@pytest.mark.parametrize(
    "bad", ["<extensions/>", '<trkpt lat="59.5"/>', '<trkpt lat="59.5" lon="25.9"><time>SECRET</time></trkpt>']
)
def test_a_broken_file_is_named_but_not_quoted(tmp_path, bad):
    file = _gpx(tmp_path, _walk("2024-05-04T10:00:00", *((10 * i, 0, 8) for i in range(20))))
    file.write_text(file.read_text().replace("</trkseg>", bad + "</trkseg>"))
    if "extensions" in bad:
        assert len(tracks.read(file)) == 1
        return
    with pytest.raises(ValueError, match="track part 1, point 21") as told:
        tracks.read(file)
    assert "SECRET" not in str(told.value)


def test_a_line_and_its_reverse_have_the_same_points():
    for metres in (4.0, 87.0, 95.0, 104.0):
        line = np.array([LineString([(0, 0), (metres, 0)])], dtype=object)
        a, b = (tracks._points(v)[1] for v in (line, shapely.reverse(line)))
        assert a == pytest.approx(np.sort(metres - b)) and np.diff(a, prepend=0).max(initial=0) < 16


def test_tracks_and_network_change_together(monkeypatch, tmp_path):
    """Whatever goes wrong on the way, the old walks and the network made with them stay, and no draft is left."""
    x, y = 610_000, 6_600_000
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "_read", lambda name: ([box(x, y - 5000, x + 5000, y + 5000)], [{}]))
    (tmp_path / "park.pickle").touch()
    file = lambda day: _gpx(tmp_path, _walk(f"{day}T10:00:00", *((100 + 10 * i, 0, 8) for i in range(30))))  # noqa: E731
    days = lambda: (tracks.load(tmp_path / "tracks.geojson")[0], park._saved(tmp_path / "park.pickle")[1])  # noqa: E731
    monkeypatch.setattr(park, "build", lambda walks: tracks.load(walks)[0])
    park.take_tracks([file("2024-05-04")])
    assert days() == (["2024-05-04"], ["2024-05-04"])

    def no_room(*a):
        raise OSError("no room")

    draft = park._draft
    for name, broken in (
        ("build", no_room),
        ("_draft", lambda path, *a: no_room() if path.name == "park.pickle" else draft(path, *a)),
    ):
        with monkeypatch.context() as m, pytest.raises(OSError):
            m.setattr(park, name, broken)
            park.take_tracks([file("2025-06-05")])
        assert days() == (["2024-05-04"], ["2024-05-04"]) and not list(tmp_path.glob("*.tmp")), name
    left = [
        tmp_path / name for name in ("tracks.geojson.abc.tmp", "layers/roads.geojson.abc.tmp", "layers/heights.tmp.npz")
    ]
    for draft in (*left, tmp_path / "trees" / "1_2.png.abc.tmp"):
        draft.parent.mkdir(exist_ok=True)
        draft.write_text("left by a process that was stopped")
    park.take_tracks([file("2025-06-05")])
    assert days() == (["2025-06-05"], ["2025-06-05"]) and not list(tmp_path.rglob("*.tmp*"))


def test_an_own_track_is_no_dotted_path():
    """It may be walked, but it does not count towards the half on paths, and earns no more than an earth road."""
    net = _grid([(0, 0), (100, 0), (200, 0)], [(0, 1), (1, 2)])
    net.way = np.array([park.WAY_NAMES.index("own track"), 0])
    net.walked = np.array(["2024-05-04", "2024-05-04"])
    net.surfaced = net.alone = np.zeros(2, bool)
    net.marked, net.sure = np.zeros(2), np.full(2, 2)
    assert routes.Facts(net, [0, 1, 2]).on.soft == 100 and "own track" not in park.WILD
    assert park.WAYS["own track"] >= park.WAYS["earth road"]


def test_own_tracks_are_not_drawn_as_marked_trails(monkeypatch):
    here = _small_park([[(10, 50), (90, 50)], [(10, 20), (90, 20)]], ["path", "own track"])
    here.network.marked, here.network.own = np.ones(2), np.array([False, True])
    monkeypatch.setattr(services, "picture", lambda s, l, a, w, h: Image.new("RGB", (w, h), "white"))
    sheet = output._Sheet("map", (0, 0, 100, 100), 100, 100)
    output._marked(sheet, here)
    assert sheet.image.getpixel((50, 50)) == output.TRAIL and sheet.image.getpixel((50, 80)) == (255, 255, 255)


# ------------------------------------------------------------------------------------- what its second round found


def test_the_way_there_goes_through_the_same_check(monkeypatch):
    """A yard, a field, a lake, a state road and the edge of a closed zone on the way from the stop: each is told, in the
    check and in the answer of a search."""
    monkeypatch.setattr(park, "heights", lambda x, y: np.zeros(len(np.atleast_1d(x))))
    x, y = 610_000, 6_600_000
    at = lambda a, b, c, d: box(x + a, y + b, x + c, y + d)  # noqa: E731
    here = _small_park(
        [[(x - 1000, y), (x, y)], [(x, y), (x + 900, y)], [(x - 700, y - 200), (x - 700, y + 200)]],
        ["path", "path", "main road"],
        zones=[("Hara soo", [(201, 831)], at(-990, 5, -720, 300))],
        water=[(at(-600, -50, -500, 50), "Kahala järv")],
        fields=[at(-400, -50, -300, 50)],
        places=[park.Place("Koht", "bus stop", "x", x - 1000, y), park.Place("Kivi", "sight", "boulder", x, y + 500)],
        official=[False, True, True],
        names=["", "", "Tallinna-Narva"],
    )
    net, m = here.network, 3
    for name in ("broken", "linked", "island"):
        setattr(net, name, np.zeros(m, bool))
    net.sure, net.graded, net.high, net.walked = np.full(m, 2), np.zeros(m), np.zeros(m), np.full(m, "")
    empty = park.Shapes(np.array([Point(0, 0)], dtype=object), [("state", "0")])
    here.yards = park.Shapes(np.array([at(-200, -50, -180, 50)], dtype=object), [""])
    here.parcels = here.wetlands = here.barriers = empty
    here.walks = park.Shapes(np.array([], dtype=object), [])
    here.woods = park.Woods(np.full((1200, 150), 255, np.uint8), x - 6000, y + 6000)
    here.covered, here.date, here.complete = at(-5000, -5000, 5000, 5000), "2026-12-22", True
    here.beyond_a_river = lambda a, b: False
    net.nodes, here.from_road = (
        np.array([(x + 900.0, y)]),
        (np.array([np.inf]), np.array([-1])),
    )  # no way leads there from a road
    way = {"place": "bus stop Koht", "metres": 1000, "off_forest_ways": 0, "points": [(x - 1000, y), (x, y)]}
    loop = LineString([(x, y), (x + 900, y)])
    full = checks.check(here, routes.Route("x", "x", ["x"], loop, way), dt.date(2027, 5, 1))
    assert not full["look_at_on_site"] and checks.zones_in_words(full)[0].startswith("Hara soo: closed 1 Feb to 31 Aug")
    beside = "also on that day; the way to the start is outside, but runs along its edge for 290 m"
    assert beside in checks.zones_in_words(full)[0]
    told = " ".join(checks.summary(full)["the_way_to_the_start"])
    for words in ("main road Tallinna-Narva", "Kahala järv", "over a field", "through a yard"):
        assert words in told
    alone = checks.check(here, routes.Route("x", "x", ["x"], loop), None)
    assert "the_way_to_the_start" not in checks.summary(alone) and checks.zones_in_words(alone) == "none"


def test_a_bridge_far_along_does_not_hide_the_water():
    """115 m through a lake, with a culvert near one end."""
    lake, line = (box(20, -90, 135, 90), "Kahala järv"), LineString([(0, 0), (160, 0)])
    ((at, words),) = checks._in_water(_small_park(water=[lake], crossings=[(15, 0)]), line, [])
    assert at == 20 and int(words.split()[0]) == pytest.approx(108, abs=3) and "Kahala järv" in words


def test_a_field_without_a_road_is_told():
    """Whether the way is a clearing, a marked trail or one that only OpenStreetMap has; a road of the official map is fine."""
    line, field = LineString([(0, 0), (200, 0)]), box(50, -90, 150, 90)
    told = lambda official: checks._over_fields(  # noqa: E731
        _small_park([[(0, 0), (200, 0)]], ["earth road"], fields=[field], official=[official]), line
    )
    assert told(True) == [] and told(False) == [(50, "100 m over a field, with no road or path on the official map")]


def test_two_ditches_28_m_apart_are_two():
    """Even if both lie at "km 0.03" and "km 0.05" after rounding."""
    ditches = [([(x, -9), (x, 9)], ("ditch", 2)) for x in (26.26, 54.6)]
    count, found = checks._streams(_small_park(streams=ditches), LineString([(0, 0), (90, 0)]))
    assert count == 2 and [round(at, 1) for at, *_ in found] == [26.3, 54.6]
    for spots in (
        (20, 39, 58, 77),
        (26.26, 54.6),
        (30, 40),
        (10, 34, 36, 60, 62),
        (),
    ):  # the search counts as the check does, on a loop whose other side is dry
        some = [([(x, -9), (x, 9)], ("ditch", 2)) for x in spots]
        count, found = checks._streams(_small_park(streams=some), LineString([(0, 0), (90, 0)]))
        assert count == len(found) == routes._jumps(list(spots), 500.0), spots
    ditches[1] = ([(36, -9), (36, 9)], ("ditch", 2))
    count, found = checks._streams(_small_park(streams=ditches), LineString([(0, 0), (90, 0)]))
    assert count == len(found) == 1, "one jump gets over two that meet, and it is told as one"


def test_two_roads_have_two_names():
    ways = [[(0, 0), (72, 0)], [(72, 0), (72, 91)]]
    here = _small_park(ways, ["gravel road"] * 2, names=["Männi", "Kelluka tee"])
    _, others = checks._roads(here, LineString([(0, 0), (72, 0), (72, 91)]), False)
    assert others == ["km 0.0 to 0.07 along gravel road Männi", "km 0.07 to 0.16 along gravel road Kelluka tee"]


def test_an_own_track_in_a_closed_zone_is_off_the_roads():
    """The ban counts off the roads, and what only the owner's track shows is no road."""
    here = _small_park([[(0, 0), (100, 0)]], ["own track"], zones=[("Hara soo", [(201, 831)], box(0, -9, 100, 9))])
    line = LineString([(0, 0), (100, 0)])
    points, edges = checks.ground(here, line)
    ways = [park.WAY_NAMES[here.network.way[e]] for e in edges]
    (zone,) = checks._closed(here, line, None, points, ways)
    assert zone["metres_off_the_roads"] == zone["metres_inside"] == 100


def test_a_part_of_one_point_is_no_walk(tmp_path):
    """Two of them, 150 m from each other, are no walk of 150 m. A gap within a walk is told."""
    file = tmp_path / "x.gpx"
    points = lambda *lats: "<trkseg>" + "".join(f'<trkpt lat="{a}" lon="25.9"/>' for a in lats) + "</trkseg>"  # noqa: E731
    file.write_text(f"<gpx><trk>{points(59.5)}{points(59.5014)}</trk></gpx>")
    with pytest.raises(routes.NoRoute, match="no track or route of 50 m"):
        checks.from_gpx(str(file))
    file.write_text(
        f"<gpx><trk>{points(59.5, 59.503)}{points(59.504, 59.506)}</trk><trk>{points(59.6, 59.601)}</trk></gpx>"
    )
    told = checks.from_gpx(str(file)).remark
    assert (
        "km 0.33 (111 m): the recording has a gap" in told and "more tracks, which were not checked: x (0.1 km)" in told
    )


@pytest.mark.parametrize("head", ['<?xml version="1.0" encoding="SECRET"?>', "", "<!DOCTYPE x>"])
def test_a_file_that_is_no_xml_is_not_quoted(tmp_path, head):
    file = tmp_path / "x.gpx"
    file.write_text(head + ("<gpx/>" if head.startswith("<?") else "<gpx>&SECRET;</gpx>"))
    for reading, error in ((tracks.read, ValueError), (lambda f: checks.from_gpx(str(f)), routes.NoRoute)):
        with pytest.raises(error, match="x.gpx.* no GPX file") as told:
            reading(file)
        assert "SECRET" not in str(told.value)


@pytest.mark.parametrize("bad", ['lat="NaN" lon="25.9"', 'lat="59.5" lon="inf"', 'lat="259.5" lon="25.9"'])
def test_a_point_that_is_nowhere_stops_the_import(tmp_path, bad):
    """Else every point after it would be dropped, and with them the walk."""
    file = _gpx(tmp_path, _walk("2024-05-04T10:00:00", *((10 * i, 0, 8) for i in range(20))))
    first = file.read_text().index("<trkpt")
    file.write_text(file.read_text()[:first] + f"<trkpt {bad}/>" + file.read_text()[first:])
    with pytest.raises(ValueError, match="track part 1, point 1: no coordinates"):
        tracks.collect([file], box(600_000, 6_590_000, 620_000, 6_610_000))


def test_a_leap_of_the_receiver_is_no_walk(tmp_path):
    """Two stretches of 150 m, 145 m from each other, with one time at the end of the first and the start of the second: nobody
    walked between them. Nor over 35 m in a night."""
    first, second = [(10 * i, 0, 8) for i in range(16)], [(295 + 10 * i, 0, 8) for i in range(1, 16)]
    walks = tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *first, (295, 0, 0), *second)))
    assert [line.length for _, line in walks] == pytest.approx([150, 150], abs=11), (
        "with a point kept every 12 m or more"
    )
    night = [(150 + 35 + 10 * i, 0, 8) for i in range(1, 16)]
    walks = tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *first, (185, 0, 86_400), *night)))
    assert [day for day, _ in walks] == ["2024-05-04", "2024-05-05"]
    rest = tracks.read(_gpx(tmp_path, _walk("2024-05-04T10:00:00", *first, (170, 0, 3600), *night)))
    assert len(rest) == 1, "a rest of an hour does not end a walk"


def test_a_walk_beside_a_way_counts_wherever_it_comes_near():
    """It crosses the way at x = 25 first, or later, and runs beside it for 50 m: both are looked at."""
    way = np.array([LineString([(0, 0), (50, 0)])], dtype=object)
    winding = np.array([LineString([(-100, 15), (150, 15), (150, 70), (25, 70), (25, -80)])], dtype=object)
    assert tracks.dates(way, ["2024-01-01"], winding)[0] == "2024-01-01"
    assert (tracks.follow(way, np.array([], dtype=object), 20)[2] == -1).all(), "no walks at all"
    before = np.array([LineString([(-100, 0), (0, 0)])], dtype=object)
    assert tracks.dates(np.array([LineString([(0, 0), (30, 0)])], dtype=object), ["2024-01-01"], before)[0] == ""


def test_what_others_could_read_is_closed_to_them(monkeypatch, tmp_path):
    """By an older version, the walks and routes were left open to every user of the computer."""
    _fresh(monkeypatch, tmp_path, [])
    monkeypatch.setattr(park, "HOME", tmp_path / "home")
    (tmp_path / "park.pickle").write_bytes(pickle.dumps((1, "of an old version")))
    old = [tmp_path / "tracks.geojson", tmp_path / "routes" / "a.json", tmp_path / "home" / "routes" / "a.jpg"]
    exported = tmp_path / "home" / "routes" / "a.gpx"
    for file in (*old, exported):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
        file.chmod(0o664)
    park.load()
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in (*old, tmp_path / "park.pickle"))
    assert exported.stat().st_mode & 0o777 == 0o664, "made to be passed on"


def test_a_version_that_changes_while_one_waits(monkeypatch, tmp_path):
    """Another process puts a network of an old version there just before the lock is ours: it is built again. One that comes
    right after it is read by the next call."""
    builds = []
    made = _fresh(monkeypatch, tmp_path, builds)
    file, alone = tmp_path / "park.pickle", park._alone
    file.write_bytes(pickle.dumps((1, "old")))

    def late():
        file.write_bytes(pickle.dumps((park.FORMAT - 1, "newer, but old")))
        return alone()

    monkeypatch.setattr(park, "_alone", late)
    assert park.load() is made and builds == [1]
    later = SimpleNamespace(date=made.date, complete=True, later=True)
    file.write_bytes(pickle.dumps((park.FORMAT, later)))
    os.utime(file, ns=(1, park._state["stamp"] + 1000))
    assert park.load().later


def test_every_input_that_came_in_later_is_noticed(monkeypatch, tmp_path):
    _fresh(monkeypatch, tmp_path, [])
    park._save("x")
    (tmp_path / "trees").mkdir()
    built = (tmp_path / "park.pickle").stat().st_mtime_ns
    layers = "layers/osm.json", "layers/heights.npz", "layers/roads.geojson"
    for name in ("trees/1_2.png", *layers, "tracks.geojson"):
        (tmp_path / name).touch()
        os.utime(tmp_path / name, ns=(built + 9, built + 9))
        assert park._behind(), name
        os.utime(tmp_path / name, ns=(built - 9, built - 9))
    assert not park._behind()


def test_what_the_owner_knows_counts_from_then_on(monkeypatch, tmp_path):
    """Whether they write a road down, change it, or take it back; but not if the file was only copied."""
    _fresh(monkeypatch, tmp_path, [])
    for known in (None, '{"earth": [1]}', '{"earth": [2]}', None):
        if known:
            park.OWNER.write_text(known)
        else:
            park.OWNER.unlink(missing_ok=True)
        assert park._behind() if (tmp_path / "park.pickle").exists() else True, known
        park._save(SimpleNamespace(owner=known or ""))
        assert not park._behind(), known
        if known:
            os.utime(park.OWNER, (2e9, 2e9))
            assert not park._behind(), "it says what it said before"


def test_openstreetmap_and_heights_that_got_lost(monkeypatch, tmp_path):
    """The index alone does not show that the file is there."""
    builds = []
    _fresh(monkeypatch, tmp_path, builds)
    assert "osm" in park._index()
    (tmp_path / "layers" / "osm.json").unlink()
    assert "osm" not in park._index() and "roads" in park._index()
    (tmp_path / "layers" / "heights.npz").unlink()
    (tmp_path / "park.pickle").write_bytes(pickle.dumps((1, "old")))
    with pytest.raises(park.NotReady, match="missing and are being downloaded: heights.npz"):
        park.load()
    assert builds == []


def test_which_bridges_lead_over_broad_water():
    """The culvert of a ditch 4 m beside a river does not; a bridge that is drawn as a point may stand some metres off."""
    lines = [[(-5, 50), (25, 50)], [(22, 50), (22, 60)], [(24, 50), (24, 60)]]
    some = np.array([*map(LineString, lines), Point(30, 50), Point(33, 50)], dtype=object)
    assert park.leads_over(some, STRtree([box(0, 0, 20, 100)])).tolist() == [True, True, False, True, False]


def test_a_bridge_counts_for_the_stream_that_it_crosses():
    """A walk over a ditch 12 m from a river opens the ditch, not the river."""
    streams = park.Shapes(
        np.array([LineString([(0, -99), (0, 99)]), LineString([(12, -99), (12, 99)])], dtype=object),
        [("river", 8), ("ditch", 2)],
    )
    walk = np.array([LineString([(8, 5), (40, 5)])], dtype=object)
    spots, which = np.array([Point(0, 0), Point(12, 0), Point(12, 60)]), np.array([0, 1, 1])
    assert park._got_over(walk, streams, spots, which).tolist() == [False, True, False]
    assert park._got_over(np.array([], dtype=object), streams, spots, which).tolist() == [False] * 3
    beside = np.array([Point(0, 5 + metres) for metres in (24, 26)])
    straight = np.array([LineString([(-40, 5), (4, 5)])], dtype=object)
    assert park._got_over(straight, streams, beside, np.array([0, 0])).tolist() == [True, False], (
        "that far along the river"
    )


def test_loose_ends_know_which_way_they_lead_on():
    """The last metres of an official road are official too; those of an own track nobody walked."""
    ways = [LineString([(0, 0), (100, 0)]), LineString([(50, 5), (50, 90)])]
    kinds, cuts = ["earth road", "path"], {}
    assert park._join_loose_ends(ways, kinds, cuts, 10, STRtree([box(900, 900, 901, 901)])) == [1]
    assert kinds == ["earth road", "path", "path"] and ways[2].length == pytest.approx(5)
    roads, joints = [LineString([(0, 0), (100, 0)])], []
    park._add_ways(np.array([LineString([(50, 20), (50, 200)])]), roads, {}, beside=4, joints=joints)
    assert [round(w.length) for w in roads] == [100, 180] and [round(j.length) for j in joints] == [20]


def test_a_tall_map_lies_right(monkeypatch):
    """262 by 1500 pixels do not have the shape of the land: each axis has a scale of its own."""
    line = 6_597_000

    def picture(service, layer, area, width, height):
        rows = np.linspace(area[3], area[1], height, endpoint=False)
        return Image.fromarray(
            np.repeat(np.where(np.abs(rows - line) < 40, 0, 255)[:, None], width, 1).astype(np.uint8)
        )

    monkeypatch.setattr(services, "picture", picture)
    sheet = output._Sheet("photo", (600_000, 6_596_700, 603_500, 6_616_700), 262, 1500)
    dark = np.flatnonzero(np.asarray(sheet.image)[:, 130] < 128)
    assert dark.mean() == pytest.approx(sheet.at(600_000, line)[1], abs=1)


def test_close_ups_show_marked_trails_and_the_true_km(monkeypatch):
    monkeypatch.setattr(services, "picture", lambda s, l, a, w, h: Image.new("RGB", (w, h), "white"))
    x, y, said = 610_000, 6_600_000, []
    here = _small_park([[(x, y + 40), (x + 1000, y + 40)]], ["path"])
    here.network.marked[:] = 1
    monkeypatch.setattr(output.ImageDraw.ImageDraw, "text", lambda self, at, words, *a, **k: said.append(words))
    route = routes.Route("x", "x", ["x"], LineString([(x, y), (x + 996, y)]))
    picture = np.asarray(output.draw_spots(here, route, "photo", [0.5, 1.0], None))
    for half in np.split(picture, 2, axis=1):
        assert (half == output.TRAIL).all(-1).sum() > 100
    assert sorted(w for w in said if "across" in w) == ["km 0.5, 260 m across", "km 1, 260 m across"]


def test_a_route_of_a_few_metres_is_none():
    net = _grid([(0, 0), (4, 0), (4, 300)], [(0, 1), (1, 2)])
    use = np.ones(2, bool)
    here = SimpleNamespace(network=net, zones=[], drive=np.zeros(3, bool), outline=box(-9e6, -9e6, 9e6, 9e6))
    graph = routes.Graph(net, use, net.length)
    ends = [park.Place(str(k), "point", "point", x, 0.0) for k, x in enumerate((0.0, 4.0))]
    with pytest.MonkeyPatch.context() as m, pytest.raises(routes.NoRoute, match="only 4 m apart"):
        m.setattr(routes, "graph", lambda *a, **k: graph)
        routes.plot(here, ends)


def test_a_knot_is_no_crossing():
    """Points of two saved loops, a few cm apart: rounded to 10 cm their lines cross themselves there, one at its start."""
    knot = [(-1.7, 9.2), (0, 0), (-2.0, -0.5), (-1.9, -0.4), (-1.7, -2.3), (0.3, -2.0)]
    line = LineString([*knot, (300, -300), (300, 300), (-1.7, 9.2)])
    turned = LineString([*line.coords[2:], *line.coords[1:3]])  # the same loop, begun in the knot
    for some in (line, turned):
        assert not some.is_simple and routes.meets_itself(some) == []
    small = LineString([(0, 0), (100, 0), (103, 3), (103, -3), (100, 0.5), (99, 100), (0, 100), (0, 0)])
    assert len(routes.meets_itself(small)) == 1, "a real crossing, however small, is one"
