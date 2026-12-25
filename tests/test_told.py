"""What the owner and the agents are told, on land that is made up, so that each answer is known beforehand; and the review page in a
real browser. Offline, and without the downloaded park."""

import asyncio
import contextlib
import datetime as dt
import http.client
import inspect
import itertools
import json
import multiprocessing
import os
import re
import resource
import select
import shutil
import socket
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import LineString, Point, box

from estonian_hiking_trails_mcp import checks, coords, output, review, routes, server, services
from estonian_hiking_trails_mcp import park as parks

EAST, NORTH = 610_000, 6_600_000  # the corner of the made-up land: all places below are metres from here
MAY, OCTOBER = dt.date(2027, 5, 1), dt.date(2027, 10, 1)


def here(*points):
    return [(EAST + x, NORTH + y) for x, y in points]


def spot(x, y):
    """As the check writes a place."""
    return coords.text(EAST + x, NORTH + y)


def area(x0, y0, x1, y1):
    return box(EAST + x0, NORTH + y0, EAST + x1, NORTH + y1)


PLACES = [("Koht", "bus stop", "bus stop", -80, 0), ("Suur kivi", "sight", "boulder", 800, -50)]


def land(ways, **more):
    """A park of a few ways, each (kind, name, points, what else is known of it), with a point every 100 m; made of the same classes as the
    real one."""
    lines, kinds, names, known = [], [], [], []
    for kind, name, points, about in ways:
        for a, b in zip(points, points[1:]):
            n = max(1, round(np.hypot(b[0] - a[0], b[1] - a[1]) / 100))
            some = np.linspace(a, b, n + 1)
            lines += [LineString(here(*pair)) for pair in zip(some, some[1:])]
            kinds, names, known = kinds + [kind] * n, names + [name] * n, known + [about] * n
    number, m = {}, len(lines)
    ends = np.array([[number.setdefault(tuple(np.round(c, 1)), len(number)) for c in line.coords] for line in lines])
    usual = {
        "open": True, "behind": False, "needed": False, "yard": 0.0, "numbered": False, "zones": 0, "marked": 0.0, "private": 0.0,
        "wet": 0.0, "bare": 0.0, "field": 0.0, "forest": 1.0, "ford": 0, "known": 1.0, "hard": 0.0, "gap": 0.5, "alone": False,
        "official": True, "linked": False, "graded": 0.0, "grade": 0.0, "broken": False, "walked": "", "own": False, "high": 0.0,
        "island": False,
    }  # fmt: skip
    facts = {k: np.array([one.get(k, v) for one in known]) for k, v in usual.items()}
    net = parks.Network(
        nodes=np.array(list(number)), ends=ends, lines=np.array(lines, dtype=object), fords=[()] * m, sights=[()] * m,
        way=np.array([parks.WAY_NAMES.index(k) for k in kinds]), road=names, **facts,
    )  # fmt: skip

    def shapes(name, none=""):
        some = more.get(name) or [(Point(0, 0), none)]
        return parks.Shapes(np.array([s for s, _ in some], dtype=object), [v for _, v in some])

    woods = parks.Woods(np.full((1200, 150), 255, np.uint8), EAST - 6000, NORTH + 6000)
    walks = more.get("walks", [])
    return parks.Park(
        dates={"roads": "2026-12-22", "osm": "2026-12-23"}, outline=more.get("outline", area(-5000, -5000, 5000, 5000)),
        zones=[parks.Zone(n, when, words, shape) for n, when, words, shape in more.get("zones", [])],
        places=[parks.Place(n, kind, what, EAST + x, NORTH + y) for n, kind, what, x, y in more.get("places", PLACES)],
        network=net, woods=woods, walks=parks.Shapes(np.array([s for s, _ in walks], dtype=object), [v for _, v in walks]),
        **{k: shapes(k) for k in ("yards", "wetlands", "streams", "crossings", "barriers", "water", "fields")},
        parcels=shapes("parcels", ("state", "0")),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------------ one walk that meets everything


def ground_height(x, y):
    """Level, but 16 m up within 40 m at km 1.6, and 10 m down within 20 m at km 1.9."""
    return np.interp(np.asarray(x) - EAST, [0, 1600, 1640, 1900, 1920, 2000], [10, 10, 26, 26, 16, 16])


@pytest.fixture
def walk(monkeypatch):
    """2 km due east over all kinds of ground, and what lies on and beside them."""
    monkeypatch.setattr(parks, "heights", ground_height)
    ways = [
        ("path", "", [(0, 0), (500, 0)], {"marked": 1.0}),
        ("earth road", "Metsa tee", [(500, 0), (900, 0)], {"graded": 1.0}),
        ("gravel road", "Liiva tee", [(900, 0), (1000, 0)], {}),
        (
            "forest ride",
            "",
            [(1000, 0), (1302, 0)],
            {"known": 0.0, "gap": 0.0},
        ),  # no way is mapped from here to km 1.44
        ("ridge", "", [(1438, 0), (1700, 0)], {"high": 1.0, "official": False}),
        ("no path", "", [(1700, 0), (1840, 0)], {"official": False}),
        ("path", "", [(1840, 0), (2000, 0)], {"forest": 0.0, "official": False}),
        ("main road", "Tallinna-Narva", [(250, -300), (250, 300)], {}),
        ("gravel road", "Kelluka tee", [(700, -300), (700, 300)], {}),
    ]
    triangle = shapely.Polygon(here((1550, 10), (1450, 100), (1650, 100)))
    park = land(
        ways,
        zones=[
            ("Suursoo", [(201, 630)], "01.02-30.06 keeld", area(100, -50, 200, 50)),
            ("Esku", parks.ALL_YEAR, "aastaringne keeld", area(520, -50, 580, 50)),
            ("Hara soo", [(201, 831)], "01.02-31.08 keeld", triangle),
            ("Laviku", [(201, 630)], "", area(300, 150, 400, 250).difference(area(330, 180, 370, 220))),
        ],
        yards=[(area(600, -20, 640, 20), ""), (area(950, -20, 980, 20), "")],
        streams=[
            (LineString(here((350, -99), (350, 99))), ("ditch", 2)), (LineString(here((362, -99), (362, 99))), ("stream", 4)),
            (LineString(here((450, -99), (450, 99))), ("river", 8)), (LineString(here((320, -99), (320, -20))), ("ditch", 1)),
        ],
        crossings=[(Point(*here((450, 5))), ""), (Point(*here((350, 30))), "")],  # the second one is too far away to help
        wetlands=[(area(1100, -20, 1200, 20), ""), (area(930, -20, 980, 20), "")],
        water=[(area(1500, -20, 1540, 5), "Kahala järv")],
        fields=[(area(1880, -50, 1960, 50), ""), (area(20, -50, 90, 50), "")],
        barriers=[(Point(*here((910, 2))), "")],
        parcels=[
            (area(0, -99, 500, 99), ("private", "1")), (area(500, -99, 1003, 99), ("private", "2")),
            (area(1003, -99, 2000, 99), ("state", "3")),
        ],
        walks=[(LineString(here((0, 3), (200, 3))), "2024-05-04")],
        places=[
            ("Koht", "bus stop", "bus stop", -80, 0), ("Mujal", "bus stop", "bus stop", 2600, 0),
            ("Suur kivi", "sight", "boulder", 800, 50), ("Kauge kivi", "sight", "boulder", 800, 90),
            ("Metsaonn", "camp site", "hut", 1200, 300), ("Rand", "camp site", "hut", 1200, 600),
        ],
    )  # fmt: skip
    return park, routes.Route("x-2km-00000", "A walk", ["x"], LineString(here((0, 0), (2000, 0))))


def test_everything_that_a_walk_meets_is_told(walk):
    """Each closed zone with its season, state road, yard, field and water without a bridge, where they are and how long; and nothing
    that is not so: neither the bridged river, nor the field with a road, nor the bog beside the gravel."""
    full = checks.check(*walk, MAY)
    facts = ("zone", "closed", "closed_that_day", "metres_inside", "metres_off_the_roads", "from_km")
    assert [tuple(zone[k] for k in facts) for zone in full["closed_zones_on_the_route"]] == [
        ("Suursoo", "1 Feb to 30 Jun", True, 100, 100, [0.1]),
        ("Esku", "all year", True, 60, 0, [0.52]),
    ]
    (beside,) = full["closed_zones_at_its_edge"]
    facts = ("zone", "closed", "closed_that_day", "metres_away", "metres_along", "km")
    assert tuple(beside[k] for k in facts) == ("Hara soo", "1 Feb to 31 Aug", True, 10, 20, 1.55)
    assert full["major_asphalt_roads_crossed"] == ["km 0.25 main road Tallinna-Narva"]
    assert full["other_roads_crossed"] == [
        "km 0.7 gravel road Kelluka tee",
        "km 0.9 to 1.0 along gravel road Liiva tee",
    ]
    assert full["ground"] == {
        "path": 0.33, "earth road": 0.2, "forest ride": 0.16, "gravel road": 0.05, "ridge": 0.14, "no path": 0.07, "no way mapped": 0.05,
    }  # fmt: skip
    assert full["off_forest_ways"] == [
        {"from_km": 0.9, "to_km": 1.0, "ground": "gravel road Liiva tee"},
        {"from_km": 1.32, "to_km": 1.42, "ground": "no way mapped"},
        {"from_km": 1.84, "to_km": 2.0, "ground": "path outside the forest"},
    ]
    assert full["look_at_on_site"] == [
        f"km 0.35: ditch, 2-4 m wide, no bridge or culvert mapped ({spot(350, 0)})",
        f"km 0.36: stream, 4-6 m wide, no bridge or culvert mapped ({spot(362, 0)})",
        "km 1.32 to 1.42: no way is mapped here",
        "km 1.7 to 1.84: no path, straight on to the next way",
        "km 1.42 to 1.7: no path on the map, along a ridge or the edge of a terrace",
        "km 1.0 to 1.32: only one map shows a way here, the other and the trees do not; look at the backgrounds relief "
        "and trees",
        "km 1.0 to 1.32: along forest rides, cleared lines that may be overgrown or wet",
        "km 0.5 to 0.9: earth in the official map, but a good track in OpenStreetMap: perhaps gravel",
        "km 1.61: steep, 40% up over 20 m",
        "km 1.91: steep, 50% down over 20 m",
        "km 1.1: 100 m in a wetland",
        "km 1.5: 40 m lie in the water on the map (Kahala järv): keep to the bank",
        "km 1.88: 80 m over a field, with no road or path on the official map",
        "km 0.6 (40 m), 0.95 (30 m): through a yard; if the road there is private, it is closed unless the owner agrees",
        "km 0.91: a barrier for vehicles",
        "km 1.55: the edge of Hara soo is 10 m away, closed off the road 1 Feb to 31 Aug; stay on the way",
    ]
    known = {
        "km": 2.0, "loop": False, "crosses_itself": "no", "walking_hours": 0.5, "climb_m": 16, "lowest_m": 10, "highest_m": 26,
        "km_off_forest_ways": 0.36, "km_unconfirmed": 0.32, "along_ridges": 0.14, "on_marked_trails": 0.25, "walked_before": 0.1,
        "walked_twice": 0, "forest": 1.0, "private_parcels": 2, "land_km": {"private": 1.0, "state": 1.0},
        "streams": "3 crossed, 2 of them with no bridge or culvert mapped", "date": "2027-05-01", "data_date": "2026-12-22",
        "start": spot(0, 0), "start_place": "at bus stop Koht", "end": spot(2000, 0),
        "end_place": "1000 m from a gravel road Liiva tee; the nearest bus stop is Mujal, 600 m away, both in a straight line",
    }  # fmt: skip
    assert {k: full[k] for k in known} == known
    seen = [(s["name"], s["km"], s["metres_away"], s["at"]) for s in full["sights"] + full["camp_sites_within_500_m"]]
    assert seen == [("Suur kivi", 0.8, 50, spot(800, 50)), ("Metsaonn", 1.2, 300, spot(1200, 300))]


def test_every_kind_of_land_without_a_path_is_told_and_drawn():
    line = LineString([(0, 0), (100, 0)])
    for kind in parks.WILD:
        (words,) = checks._with_no_path([kind] * 10, [""] * 10, line)
        assert words.startswith("km 0.0 to 0.1: no path") and kind in output.GROUND, kind


def test_the_short_answer_says_what_the_long_one_says(walk):
    """What a search answers for each route: the closed zones in words, for the day that was asked, and how much there is to look at."""
    for day, that_day in ((MAY, ", also on that day"), (OCTOBER, ", but not on that day"), (None, "")):
        full = checks.check(*walk, day)
        short = checks.summary(full)
        always = that_day and ", also on that day"
        assert short["closed_zones"] == [
            f"Suursoo: closed 1 Feb to 30 Jun{that_day}; 100 m of the route, from km 0.1",
            f"Esku: closed all year{always}; 60 m of the route, from km 0.52",
            f"Hara soo: closed 1 Feb to 31 Aug{that_day}; the route is outside, but runs along its edge for 20 m at km 1.55",
        ]
        assert short["things_to_look_at_on_site"] == 16 and short["sights"] == ["Suur kivi"]
        same = "route name km loop crosses_itself major_asphalt_roads_crossed other_roads_crossed walking_hours start start_place"
        same += " end end_place ground along_ridges km_off_forest_ways km_unconfirmed on_marked_trails walked_before climb_m"
        same += " private_parcels"
        assert {k: short[k] for k in same.split()} == {k: full[k] for k in same.split()}
    park, route = walk
    way = {"place": "bus stop Koht", "metres": 402, "points": here((400, -50), (300, -50), (0, 0))}
    there = checks.summary(checks.check(park, routes.replace(route, access=way), None))["the_way_to_the_start"]
    ditches = [words.split(",")[1] for words in there if "no bridge" in words]
    assert ditches == [" 4-6 m wide", " 2-4 m wide"], (
        "of the way to the start too, but not the ditch of 1 m that one steps over"
    )


def test_a_gpx_file_has_all_that_the_check_found(walk):
    """The way with the height of the ground at each point; and a point for each closed zone, sight, camp site, the car and all that is
    to be looked at, right where it is."""
    park, route = walk
    bent = LineString(here((0, 0), (500, 0), (1640, 0), (1890, 3), (2000, 0)))
    route = routes.replace(route, line=bent, car=here((300, -200))[0])
    full = checks.check(park, route, MAY)
    root = ET.fromstring(output.gpx(route, full).encode())

    def at(point):
        x, y = coords.x_y(float(point.get("lat")), float(point.get("lon")))
        return round(x - EAST), round(y - NORTH)

    track = root.findall("./{*}trk/{*}trkseg/{*}trkpt")
    assert [at(p) for p in track] == [(0, 0), (1640, 0), (1890, 3), (2000, 0)], "a point where the way bends"
    assert [float(p.find("{*}ele").text) for p in track] == [10, 26, 26, 16], "the ground there, in metres"
    points = [(p.find("{*}name").text, p.find("{*}desc").text, at(p)) for p in root.findall("{*}wpt")]
    where = {(name, words.split(":")[0]): spot for name, words, spot in points}
    assert where["Closed zone", "Suursoo"] == (100, 0) and where["Closed zone", "Esku"] == (520, 0)
    assert where["Suur kivi", "boulder"] == (800, 50) and where["Metsaonn", "hut"] == (1200, 300)
    assert where["Look here", "km 0.25 main road Tallinna-Narva"] == (250, 0)
    ((_, words, there),) = [p for p in points if p[0] == "Car"]
    assert there == (300, -200) and "on a main road Tallinna-Narva" in words
    looks = [(words, spot) for name, words, spot in points if name == "Look here"]
    for note in full["look_at_on_site"]:
        where, _, what = note.partition(": ")
        for part in where.removeprefix("km ").split(", ") if where.startswith("km ") else ():
            there = [spot for words, spot in looks if f"km {part}: {what}".startswith(words)]
            assert any(spot == pytest.approx((1000 * float(part.split()[0]), 0), abs=6) for spot in there), (note, part)
    assert len([words for words, _ in looks if "through a yard" in words]) == 2, "each yard has a point of its own"
    about = root.find("./{*}metadata/{*}desc").text
    assert "not tried out" in about and "Date checked: 2027-05-01" in about and "Maa- ja Ruumiamet" in about
    assert (
        "Suursoo: closed 1 Feb to 30 Jun, also on that day" in about
        and "OpenStreetMap contributors, 2026-12-22" in about
    )


def test_the_way_to_the_start_is_looked_at_too(walk):
    """A zone that is closed all year on the last 400 m to it is told in the check, in the short answer and on the phone; and each place
    where one enters a zone gets a point there, with what is so on that day."""
    park, route = walk
    zones = [
        parks.Zone("Eraldi", parks.ALL_YEAR, "", area(-300, -100, -200, 100)),
        parks.Zone("Kaks korda", [(201, 630)], "", shapely.union_all([area(100, -9, 200, 9), area(300, -9, 400, 9)])),
    ]
    park = routes.replace(park, zones=zones)
    way = {"place": "bus stop Mujal", "metres": 400, "off_forest_ways": 0, "points": here((-400, 0), (0, 0))}
    full = checks.check(park, routes.replace(route, access=way), OCTOBER)
    (closed,) = full["the_way_to_the_start"]["closed_zones_on_the_route"]
    assert (closed["zone"], closed["metres_inside"], closed["closed_that_day"]) == ("Eraldi", 100, True)
    assert any(words.startswith("Eraldi: closed all year") for words in checks.summary(full)["closed_zones"])
    root = ET.fromstring(output.gpx(routes.replace(route, access=way), full).encode())
    points = []
    for p in root.findall("{*}wpt"):
        x, y = coords.x_y(float(p.get("lat")), float(p.get("lon")))
        if p.find("{*}name").text.startswith("Closed zone"):
            points.append((round(x - EAST), p.find("{*}desc").text))
    assert sorted(points) == [
        (-300, "Eraldi: closed all year, also on 2027-10-01"),
        (100, "Kaks korda: closed 1 Feb to 30 Jun, but not on 2027-10-01"),
        (300, "Kaks korda: closed 1 Feb to 30 Jun, but not on 2027-10-01"),
    ]


@pytest.fixture
def white(monkeypatch):
    """A map service that sends white pictures, and the words that are written on them: (place on the picture, words)."""
    written = []
    monkeypatch.setattr(services, "picture", lambda s, l, a, w, h: Image.new("RGB", (w, h), "white"))
    monkeypatch.setattr(
        output.ImageDraw.ImageDraw, "text", lambda self, at, words, *a, **k: written.append((at, words))
    )
    return written


def test_a_map_of_a_route_shows_what_it_says(walk, white):
    """Each kind of ground in the colour that the foot of the map names, dashes where there is no path, zones that are closed on that day
    in red, and the source."""
    park, route = walk
    x0, y1, scale = -300, 300, 1500 / 2600

    def picture(day):
        drawn = np.asarray(output.draw_route(park, route, "map", day)).astype(int)
        return lambda x, y: drawn[round((y1 - y) * scale), round((x - x0) * scale)].tolist()

    may, october = picture(MAY), picture(OCTOBER)
    for x, kind in ((450, "path"), (850, "earth road"), (950, "hard"), (1200, "forest ride"), (1900, "path")):
        assert may(x, 0) == list(output.GROUND[kind][0]), kind
    dashes = [may(x, 0) for x in range(1450, 1690, 2)]
    assert dashes.count(list(output.GROUND["ridge"][0])) > 40 and dashes.count([255, 255, 255]) > 20
    red = lambda pixel: pixel[0] - pixel[1] > 25  # noqa: E731
    assert red(may(150, 40)) and not red(october(150, 40)), "Suursoo is closed in spring"
    assert red(may(550, 40)) and red(october(550, 40)) and not red(may(450, 40)), "Esku is closed all year"
    assert red(may(310, 200)) and may(350, 200) == [255, 255, 255], "one may be in the hole of a zone"
    foot = " ".join(words for at, words in white if at[1] > 600 * scale)  # below the map
    assert foot.startswith("A walk, 2.0 km")
    for words in (
        "Magenta: path 33%",
        "brown: earth road 20%",
        "violet: along a ridge 14%",
        "grey: asphalt or gravel 5%",
    ):
        assert words in foot, words
    assert "S" in [w for _, w in white]
    kilometres = {w: at for at, w in white if w in ("1", "2")}
    assert kilometres["1"] == pytest.approx((1300 * scale, 300 * scale), abs=1)
    assert any("Maa- ja Ruumiamet" in w and "not tried out" in w for _, w in white)


@pytest.mark.parametrize("width", [1500, 1080, 500, 120])
def test_what_stands_below_a_picture_fits(walk, white, width):
    """All of it, in as many lines as it takes, and none of it on the map. A loop on many kinds of ground, or a single close-up of the tree
    heights, once lost the end of its line: other colours and the source of the map."""
    route, credit = (
        "A loop by the sea, 12.0 km. " + ", ".join(f"{words} 9%" for _, words in output.GROUND.values()),
        output._credit("trees"),
    )
    drawn = Image.new("RGB", (width, 60), "red")
    whole = output._with_foot(drawn, route, credit)
    long, lines = output._font(14).getlength, [words for _, words in white]
    assert " ".join(lines) == f"{route} {credit}" and max(map(long, lines)) <= width - 10
    assert [at for at, _ in white] == [
        (10, 60 + 20 * k) for k in range(1, len(lines) + 1)
    ] and whole.height == 70 + 20 * len(lines)
    assert whole.crop((0, 0, width, 60)).tobytes() == drawn.tobytes(), "the map is as it was"
    if width >= 500:  # no item is torn in two
        assert all(words.endswith((",", ".")) for words in lines if words != lines[-1] and not route.endswith(words))
    white.clear()
    park, there = walk
    assert output.draw_spots(park, there, "trees", [0.5], None).height > 500 + 40, (
        "two lines or more below a single close-up"
    )
    assert " ".join(words for at, words in white if at[1] > 500) == credit


def test_a_saved_walk_to_another_stop(walk, monkeypatch, tmp_path):
    """Until 2026-12-25 a route could end elsewhere, with a way on to a stop. What lies on that is still told."""
    park, route = walk
    monkeypatch.setattr(routes, "DATA", tmp_path)
    park = routes.replace(park, zones=[parks.Zone("Eraldi", parks.ALL_YEAR, "", area(2200, -100, 2300, 100))])
    saved = routes.save(route)
    file = tmp_path / "routes" / f"{saved.id}.json"
    leave = {"place": "bus stop Mujal", "metres": 400, "points": here((2000, 0), (2400, 0))}
    file.write_text(json.dumps(json.loads(file.read_text()) | {"leave": leave}))
    old = routes.read(saved.id)
    assert old.line.length == pytest.approx(route.line.length + 400, abs=1)
    (closed,) = checks.check(park, old, OCTOBER)["closed_zones_on_the_route"]
    assert (closed["zone"], closed["metres_inside"], closed["closed_that_day"]) == ("Eraldi", 100, True)


def test_stretches_of_just_the_least_length():
    """They are told whatever the last digit of the computer: 0.3 - 0.25 is a little less than 0.05, and 0.2 - 0.15 a little more."""
    line = LineString([(0, 0), (1000, 0)])
    for a in range(0, 95, 5):
        flags = [a <= k < a + 5 for k in range(100)]
        assert checks._where(flags, line, 0.05) and not checks._where(flags, line, 0.06), a


def test_the_road_that_is_named_at_a_junction(walk):
    """Of a start on foot the nearest one, though a smaller one begins there too; of the car the smaller one, where it stands better."""
    park = land(
        [
            ("public road", "Suur tee", [(0, 0), (500, 0)], {}),
            ("gravel road", "Väike tee", [(100, 0.6), (100, 300)], {}),
        ]
    )
    spot = (EAST + 100, NORTH)
    assert "0 m from a public road Suur tee" in checks._arrive(park, spot, None)
    assert "on a gravel road Väike tee" in checks._parking(park, spot)[0]


def test_a_map_shows_the_way_to_the_start(walk, white, monkeypatch):
    park, route = walk
    way, drawn, line = {"place": "x", "metres": 200, "points": here((0, -200), (0, 0))}, [], output._Sheet.line
    monkeypatch.setattr(
        output._Sheet, "line", lambda self, shape, *a, **k: drawn.append(shape) or line(self, shape, *a, **k)
    )
    output.draw_route(park, routes.replace(route, access=way), "map", None)
    assert sum(shape.equals(LineString(way["points"])) for shape in drawn) == 1


def test_points_can_be_read_from_a_map_of_a_place(walk, white):
    """Agents choose the points for a route by the numbers of the grid: each stands at its own latitude or longitude."""
    park, _ = walk
    place = parks.Place("Koht", "point", "point", EAST + 1000, NORTH)
    picture = np.asarray(output.draw_place(park, place, "photo", 3, MAY)).astype(int)
    grid = [(at, float(words)) for at, words in white if re.fullmatch(r"\d\d\.\d{3}", words)]
    assert len({v for _, v in grid if v > 50}) >= 4 and len({v for _, v in grid if v < 50}) >= 3
    for (u, v), value in grid:
        lat, lon = coords.lat_lon(EAST - 500 + max(u, 0) / 1400 * 3000, NORTH + 1500 - max(v, 0) / 1400 * 3000)
        true, off = (lat, 0.0004) if value > 50 else (lon, 0.0004)
        assert value == pytest.approx(true, abs=off)
    pixel = lambda x, y: picture[round((1500 - y) / 3000 * 1400), round((x + 500) / 3000 * 1400)].tolist()  # noqa: E731
    assert pixel(150, 40)[1] < 230 and pixel(-300, 40) == [255, 255, 255], (
        "closed zones, and nothing where there are none"
    )
    assert {"Koht [bus]", "Suur kivi", "Metsaonn"} <= {w for _, w in white}


# ------------------------------------------------------------------------------------------------ what the tools pass on


def test_a_search_is_asked_what_the_agent_asked(walk, monkeypatch):
    """Every wish of the agent arrives at the search, by its name, and the answer is for the day that was asked."""
    park, route = walk
    how, asked = inspect.signature(routes.search), []
    monkeypatch.setattr(parks, "load", lambda: park)
    monkeypatch.setattr(routes, "search", lambda *a, **k: asked.append(how.bind(*a, **k)) or ([route], "tried"))
    wishes = {
        "max_marked": 0.11, "max_unconfirmed": 0.12, "max_other_km": 1.3, "min_paths": 0.64, "count": 1, "avoid_closed_zones": True,
        "mapped_ways_only": True, "date": "2027-05-01", "near": spot(1000, 0), "area": "west of 26.5",
    }  # fmt: skip
    out = server.search_routes(6, 9, **wishes)
    asked[0].apply_defaults()
    got = asked[0].arguments
    known = {
        "day": MAY, "starts": [], "shortest": 6, "longest": 9, "max_marked": 0.11, "max_other": 1.3, "count": 1, "car": False,
        "max_doubt": 0.12, "min_soft": 0.64, "wild": False, "avoid_closed": True, "store": True,
    }  # fmt: skip
    assert {k: got[k] for k in known} == known
    assert (got["near"].x, got["near"].y) == pytest.approx((EAST + 1000, NORTH), abs=1) and got["area"].east == 26.5
    assert out["routes"] == [checks.summary(checks.check(park, route, MAY))] and out["tried"] == "tried"
    assert out["area"] == "west of 26.5000" and out["data_date"] == "2026-12-22"
    server.search_routes(6, 9, start="Koht")
    asked[1].apply_defaults()
    got = asked[1].arguments
    assert [p.name for p in got["starts"]] == ["Koht"] and got["car"] is False
    assert got["wild"] is True and got["avoid_closed"] is False, "as the owner likes it, unless it is said"
    server.search_routes(6, 9, parking="Koht")
    asked[2].apply_defaults()
    assert asked[2].arguments["car"] is True and [p.name for p in asked[2].arguments["starts"]] == ["Koht"]


@pytest.mark.connects
def test_the_map_stays_while_a_tool_works(walk, monkeypatch):
    """A server that nobody asks gives its memory back, see `park.in_use`; every tool has to tell that it is at work."""
    park, _ = walk
    seen, asks = [], {
        "find_place": {"name": "Koht"}, "search_routes": {"min_km": 5, "max_km": 9}, "plot_route": {"points": ["Koht", "Koht"]},
        "check_route": {"route": "x-1km-00000"}, "draw_map": {"subject": "x-1km-00000"}, "export_gpx": {"route": "x-1km-00000"}, "park_data": {},
    }  # fmt: skip

    def load():
        seen.append(parks._state["users"])
        raise routes.NoRoute("enough")

    monkeypatch.setattr(parks, "load", load)
    monkeypatch.setitem(parks._state, "users", 0)
    tools = [tool.name for tool in asyncio.run(server.mcp.list_tools())]
    assert sorted(asks) == sorted(tools)
    for name in tools:
        with pytest.raises(server.ToolError, match="enough"):
            asyncio.run(server.mcp.call_tool(name, asks[name]))
    assert seen == [1] * len(tools) and parks._state["users"] == 0


def test_what_a_search_is_asked_if_the_agent_says_no_more(walk, monkeypatch):
    """The limits that the owner agreed to. If nothing fits, the answer says so, and nothing else is looked for."""
    park, route = walk
    how, asked = inspect.signature(routes.search), []
    monkeypatch.setattr(parks, "load", lambda: park)
    monkeypatch.setattr(routes, "search", lambda *a, **k: asked.append(how.bind(*a, **k)) or ([], "tried"))
    out = server.search_routes(5, 9)
    (one,) = asked
    one.apply_defaults()
    limits = {
        "max_marked": 0.25, "max_doubt": 0.25, "min_soft": 0.5, "max_other": 0, "avoid_closed": False, "wild": True, "car": False,
        "starts": [], "near": None, "area": None, "day": None, "count": 4,
    }  # fmt: skip
    assert {k: one.arguments[k] for k in limits} == limits
    assert out["routes"] == [] and out["tried"] == "tried" and "Nothing fits" in out["hint"] and len(out) == 4


def test_the_other_tools_pass_on_the_day_and_the_wishes(walk, white, monkeypatch, tmp_path):
    """The day decides what is said of a closed zone, in the check, on the map and in the GPX file; and a map or a file is for the owner."""
    park, route = walk
    monkeypatch.setattr(parks, "load", lambda: park)
    monkeypatch.setattr(routes, "DATA", tmp_path)
    monkeypatch.setattr(server, "HOME", tmp_path)
    route = routes.save(route)
    for day, closed in (("2027-05-01", True), ("2027-10-01", False)):
        assert server.check_route(route.id, day)["closed_zones_on_the_route"][0]["closed_that_day"] is closed
        words = server.export_gpx(route.id, day)
        file = tmp_path / "routes" / f"{route.id}.gpx"
        assert words == f"Saved as {file}" and f"Date checked: {day}" in file.read_text()
        assert (", also on that day" if closed else ", but not on that day") in file.read_text()
    drawn = []
    for name in ("draw_route", "draw_spots", "draw_place"):
        monkeypatch.setattr(
            output, name, lambda *a, name=name: drawn.append((name, *a[1:])) or Image.new("RGB", (9, 9))
        )
    (_, saved) = server.draw_map(route.id, "relief", date="2027-05-01")
    server.draw_map(route.id, "trees", [0.5, 1.2], date="2027-05-01")
    server.draw_map("Koht", "photo", width_km=2, date="2027-05-01")
    assert [(name, *[getattr(v, "id", getattr(v, "name", v)) for v in rest]) for name, *rest in drawn] == [
        ("draw_route", route.id, "relief", MAY), ("draw_spots", route.id, "trees", [0.5, 1.2], MAY),
        ("draw_place", "Koht", "photo", 2, MAY),
    ]  # fmt: skip
    picture = tmp_path / "routes" / f"{route.id}-relief.jpg"
    assert saved == f"Saved as {picture}" and picture.stat().st_mode & 0o077 == 0, (
        "a route may follow the owner's own tracks"
    )


def test_the_car_and_the_end_of_the_data(walk):
    """Where the car stands on private land or a main road, that is told; and how much of a walk lies outside the land that was looked at."""
    park, route = walk

    def told(x, y):
        full = checks.check(park, routes.replace(route, car=here((x, y))[0]), None)
        return full["parking"], [note for note in full["look_at_on_site"] if note.startswith("the car")]

    private = "the car: it stands on private land, where it needs the owner's permission"
    main = "the car: this is a main road, so leave it well off the carriageway"
    assert told(250, 10) == (f"{spot(250, 10)}, on a main road Tallinna-Narva", [private, main])
    assert told(700, 200) == (f"{spot(700, 200)}, on a gravel road Kelluka tee", [])
    small = routes.replace(park, outline=area(-500, -500, 400, 500))
    look = checks.check(small, route, None)["look_at_on_site"]
    assert "0.6 km lie more than 1000 m outside the park: nothing was checked there" in look


def test_what_is_told_of_the_data(monkeypatch):
    """Every closed zone with its season, and how far the ways can be trusted: here 3 km on two maps, 2 km with a gap in the trees, 4 km of
    tracks that only OpenStreetMap has, and 5 km that may be gone."""
    kinds = [
        (3, "path", {}), (2, "forest ride", {"known": 0.0}), (4, "earth road", {"alone": True, "gap": 0.0}),
        (5, "forest ride", {"known": 0.0, "gap": 0.0}), (1, "ridge", {"official": False}),
    ]  # fmt: skip
    ways = [(kind, "", [(0, 500 * k), (1000 * km, 500 * k)], about) for k, (km, kind, about) in enumerate(kinds)]
    zones = [("Suursoo", [(201, 630)], "", area(0, 0, 9, 9)), ("Esku", parks.ALL_YEAR, "", area(0, 0, 9, 9))]
    park, begun = land(ways, zones=zones), []
    monkeypatch.setattr(parks, "load", lambda: park)
    monkeypatch.setattr(parks, "renew", lambda everything=False, pause=0: begun.append(everything) or True)
    told = server.park_data()
    assert list(told["km_of_forest_ways"].values()) == [3, 2, 4, 5] and told["km_of_ways"]["forest ride"] == 7
    assert told["closed_zones"] == ["Suursoo: 1 Feb to 30 Jun", "Esku: all year"]
    assert told["data_date"] == "2026-12-22" and told["older_layers"] == {"roads": "2026-12-22"}
    assert "refresh" not in told and not begun, "it downloads only if told to"
    assert "Started" in server.park_data(refresh=True)["refresh"] and begun == [True]


@pytest.mark.connects
def test_a_failure_reaches_the_agent_as_text(monkeypatch):
    """What to do now is in the words of the error; the SDK hides all that is not told as an error of the tool."""
    for error in (routes.NoRoute, parks.NotReady, services.ServiceError):

        def fail(error=error):
            raise error("call again in two minutes")

        monkeypatch.setattr(parks, "load", fail)
        with pytest.raises(server.ToolError, match="call again in two minutes"):
            asyncio.run(server.mcp.call_tool("check_route", {"route": "x-1km-00000"}))


# ------------------------------------------------------------------------------------------------ the loops of the page


RING = [(0, 0), (1000, 0), (1000, 400), (0, 400), (0, 0)]
TWO, ALONE = [(x + 1000, y) for x, y in RING], [(0, 1000), (900, 1000), (900, 1500), (0, 1500), (0, 1000)]
LONG = [(0, 0), (2000, 0), (2000, 400), (0, 400), (0, 0)]
SPANS = (((2, 3),), ((4, 5),))


@pytest.fixture
def loops_there(monkeypatch, tmp_path):
    """A land with three short loops, two of them side by side, and a long one round both; and what writes them down for the page."""
    monkeypatch.setattr(parks, "heights", lambda x, y: np.zeros(np.shape(x)))
    monkeypatch.setattr(routes, "DATA", tmp_path)
    monkeypatch.setattr(review, "_folder", lambda words: tmp_path / words)
    same = SimpleNamespace(map=lambda work, some, chunksize=1: [work(one) for one in some])
    monkeypatch.setattr(review, "_workers", lambda: contextlib.nullcontext(same))
    ways = [("path", "", RING[:3], {}), ("forest ride", "", RING[2:], {}), ("path", "", TWO[:4], {})]
    ways += [("earth road", "", ALONE[:4], {}), ("no path", "", ALONE[3:], {"official": False})]
    ways.append(("gravel road", "Kelluka tee", [(500, -300), (500, 0)], {}))
    zone = ("Lahemaa RP, Suursoo skv", [(201, 630)], "", area(100, -50, 200, 50))
    park = land(ways, zones=[zone])
    monkeypatch.setattr(parks, "load", lambda: park)

    def loop(name, points, score=1.0, was=""):
        route = routes.save(routes.Route("", name, [name], LineString(here(*points))))
        return routes.replace(route, score=score, was=was)

    return SimpleNamespace(park=park, folder=tmp_path / "west", loop=loop)


def told(folder):
    """The loops of the page by their number, and those that have gone."""
    data = json.loads((folder / "loops.json").read_text())
    return {v["n"]: v for v in data["loops"]}, {v["n"]: v["id"] for v in data["before"]}


def test_numbers_and_words_over_many_rebuilds(loops_there):
    """A loop keeps its number, also when it is mended or comes back; no other one gets it, however long it has gone; and what was said of
    it can still be read, with its name."""
    loop, folder = loops_there.loop, loops_there.folder
    one, two, alone = loop("One", RING), loop("Two", TWO), loop("Alone", ALONE)
    review.describe("west", [[one, two, alone], []], SPANS)
    first, _ = told(folder)
    number = {v["id"]: n for n, v in first.items()}
    review.Remarks(folder).put(two.id, {"verdict": "no", "comment": "wet"})
    review.Remarks(folder).put(alone.id, {"verdict": "good", "comment": "over the ridge"})
    review.describe("west", [[one], []], SPANS)
    longer = loop("Alone", [(0, 1000), (900, 1000), (900, 1600), (0, 1500), (0, 1000)], was=alone.id)
    review.describe("west", [[one, longer], []], SPANS)
    now, gone = told(folder)
    mended = now[number[alone.id]]
    assert mended["was"]["verdict"] == "good"
    assert mended["id"] == longer.id and mended["was"]["id"] == alone.id, "mended: the same number"
    assert gone[number[two.id]] == two.id, "two rebuilds after it has gone"
    new = loop("New", LONG)
    review.describe("west", [[one, longer], [new]], SPANS)
    now, gone = told(folder)
    assert set(now) == {number[one.id], number[alone.id], 4} and now[4]["id"] == new.id, "a new one gets a new number"
    mine = review.Remarks(folder)
    assert [(v["n"], v["name"], v["comment"]) for v in mine.table()] == sorted(
        [(number[two.id], "Two", "wet"), (number[alone.id], "Alone", "over the ridge")]
    )
    assert mine.last(longer.id)["verdict"] == "good" and mine.last(one.id) is None
    assert [line.equals(two.line) for line in review._refused(folder)] == [True], (
        "refused for ever, though not on the page"
    )
    review.describe("west", [[one, longer, two], [new]], SPANS)
    assert told(folder)[0][number[two.id]]["id"] == two.id
    review.Remarks(folder).put(
        longer.id, {"comment": "a bit to the west"}
    )  # they like it still, and say so of nothing but a detail
    west = loop("Alone", [(0, 1000), (800, 1000), (900, 1600), (0, 1500), (0, 1000)], was=longer.id)
    review.describe("west", [[one, west], [new]], SPANS)
    last = review.Remarks(folder).last(west.id)
    assert (last["verdict"], last["comment"]) == ("good", "a bit to the west"), "mended twice"
    assert told(folder)[0][number[alone.id]]["was"]["verdict"] == "good"


def test_a_mended_loop_that_was_gone_for_a_while(loops_there):
    """It is back with its number and the verdict on what it had been. And one that is mended back to what it once was is that loop again:
    asked for the words on it, the page once went round and round between the two."""
    loop, folder = loops_there.loop, loops_there.folder
    alone, one = loop("Alone", ALONE), loop("One", RING)
    review.describe("west", [[one, alone], []], SPANS)
    number = {v["id"]: n for n, v in told(folder)[0].items()}
    review.Remarks(folder).put(alone.id, {"verdict": "maybe", "comment": "wet"})
    longer = loop("Alone", [(0, 1000), (900, 1000), (900, 1600), (0, 1500), (0, 1000)], was=alone.id)
    review.describe("west", [[one, longer], []], SPANS)
    review.describe("west", [[one], []], SPANS)
    review.describe("west", [[one, routes.replace(longer, was="")], []], SPANS)
    back = told(folder)[0][number[alone.id]]
    assert back["id"] == longer.id and (back["was"]["id"], back["was"]["verdict"]) == (alone.id, "maybe")
    assert review.Remarks(folder).last(longer.id)["comment"] == "wet"
    review.Remarks(folder).put(alone.id, {"verdict": ""})
    review.describe("west", [[one, routes.replace(alone, was=longer.id)], []], SPANS)
    again = told(folder)[0][number[alone.id]]
    assert again["id"] == alone.id and "was" not in again and review.Remarks(folder).last(alone.id)["comment"] == "wet"
    data = json.loads((folder / "loops.json").read_text())
    for v in data["loops"]:  # as an earlier version may have written it
        v["was"] = {"id": v["id"]}
    (folder / "loops.json").write_text(json.dumps(data))
    assert review.Remarks(folder).last(alone.id)["comment"] == "wet"


def test_a_loop_that_is_found_again_is_the_same_loop(loops_there, monkeypatch):
    """Also if it is led the other way round now, or was not on the page the last time: with its number, its name and what was said. And
    one page is made with one map, though a newer one may come in meanwhile."""
    loop, folder, park = loops_there.loop, loops_there.folder, loops_there.park
    one, two = loop("One", RING), loop("Two", TWO)
    review.describe("west", [[one, two], []], SPANS)
    review.Remarks(folder).put(two.id, {"comment": "wet"})
    monkeypatch.setattr(review.places, "part", lambda *_: coords.Bounds())
    maps = iter([park, None])
    monkeypatch.setattr(parks, "load", lambda: next(maps))
    found = []
    monkeypatch.setattr(review, "one_set", lambda land, spans, *_: found.pop(0))
    new = lambda points: routes.Route("", "New", ["New"], LineString(here(*points)), score=2.0)  # noqa: E731
    found += [[new(RING)], []]
    review.build("west", SPANS)
    assert [(v["n"], v["id"]) for v in told(folder)[0].values()] == [(1, one.id)] and told(folder)[1] == {2: two.id}
    maps = iter([park])
    found += [[new(RING[::-1]), new(TWO[::-1])], [new(LONG)]]
    review.build("west", SPANS)
    now, _ = told(folder)
    assert (now[1]["id"], now[2]["id"], now[2]["name"]) == (one.id, two.id, "Two") and set(now) == {1, 2, 3}
    assert review.Remarks(folder).last(two.id)["comment"] == "wet" and not review._now, (
        "nothing holds the map any longer"
    )


def test_a_page_waits_for_a_renewal_of_the_map(loops_there, monkeypatch):
    """The processes that search are copies of this one: a lock that the renewal holds at that moment would stay shut in them for ever."""
    monkeypatch.setattr(review.places, "part", lambda *_: coords.Bounds())
    monkeypatch.setattr(review, "_kept", lambda *_: [([], [])] * 2)
    done, said, loop = threading.Event(), [], loops_there.loop("One", RING)
    renewal = threading.Thread(target=done.wait)
    renewal.start()
    monkeypatch.setitem(parks._state, "thread", renewal)
    monkeypatch.setattr(
        review, "one_set", lambda land, spans, *_: [loop] if not renewal.is_alive() else pytest.fail("too early")
    )
    threading.Timer(0.3, done.set).start()
    review.build("west", SPANS, said.append)
    assert "First the map is renewed" in said[0]


def _dies(*_):
    os._exit(51)


def test_a_process_that_dies_is_told(monkeypatch):
    """When the computer runs out of memory it stops one of them. The page then waited for its answer for ever."""
    with pytest.raises(BrokenProcessPool), review._workers() as workers:
        list(workers.map(_dies, range(3)))
    monkeypatch.setattr(review, "_solved", _dies)
    with pytest.raises(BrokenProcessPool):
        review.choose(np.zeros((1, 1)), np.full(1, 1000.0), np.ones(1))


def test_the_loop_that_goes_is_one_of_the_two_that_share_too_much():
    """Three that the owner likes: B shares 23 % with A, and C more metres, but no more than it may."""
    some = [
        routes.Route("", n, [n], LineString([(0, 0), (m, 0)]), score=s)
        for n, m, s in (("A", 12_000, 3), ("B", 5000, 2), ("C", 12_000, 1))
    ]
    shares = {("A", "B"): 1150, ("A", "C"): 1600}

    class Told:  # as `Shared`, for ways that are not drawn
        net = SimpleNamespace(length=np.ones(1))
        number = np.zeros(1, int)
        followed = lambda self, some: np.zeros((1, len(some)))  # noqa: E731

        def common(self, some, followed=None):
            return np.array(
                [[shares.get((a.name, b.name), shares.get((b.name, a.name), 0)) for b in some] for a in some], float
            )

    review._part(Told(), some, lambda route, fits: None)
    assert [r.name for r in some] == ["A", "C"]


def test_the_roads_that_the_owner_saw_on_a_loop_may_stay(loops_there, monkeypatch):
    """A loop that they like is compared with what the page showed them of it, not with what the map has now."""
    loop, folder, jobs = loops_there.loop, loops_there.folder, []
    one = loop("One", RING)
    review.describe("west", [[one], []], SPANS)
    data = json.loads((folder / "loops.json").read_text())
    (shown,) = data["loops"]
    shown["parts"] = [
        ["hard", here((0, 0), (300, 0))],
        ["path", here((300, 0), (1000, 0))],
        ["hard", here((1000, 0), (1000, 50))],
    ]
    (folder / "loops.json").write_text(json.dumps(data))
    review.Remarks(folder).put(one.id, {"verdict": "good"})
    monkeypatch.setattr(review.places, "part", lambda *_: None)
    monkeypatch.setattr(review, "_mend", lambda job, fits=None: jobs.append(job))
    review._kept(SimpleNamespace(park=loops_there.park, shared=None), folder, SPANS, lambda words: None)
    (job,) = jobs
    assert job[0] == one.id and job[4] is True and job[-1] == pytest.approx(350)


def test_the_loops_are_written_down_with_their_links(loops_there, monkeypatch):
    """`build` keeps the links without a path that the loops use, so that the next network has them too, and writes for each loop the
    ground, the season of a closed zone and the roads that it crosses."""
    loop, folder = loops_there.loop, loops_there.folder
    found = {(2, 3): [loop("One", RING, 2.0), loop("Alone", ALONE)], (4, 5): [loop("Long", LONG)]}
    monkeypatch.setattr(review, "Land", lambda park, words: SimpleNamespace(park=park, net=park.network, shared=None))
    monkeypatch.setattr(review, "one_set", lambda land, spans, *_: found[spans[0]])
    folder.mkdir()
    assert review.build("west", SPANS) == folder
    links = json.loads((folder / "links.geojson").read_text())["features"]
    drawn = [np.subtract(one["geometry"]["coordinates"], (EAST, NORTH)).tolist() for one in links]
    ends = [sorted(points)[:: len(points) - 1] for points in drawn]
    assert ends == [[[0, 1000], [0, 1500]]], "the one side with no path, and nothing else"
    one = next(v for v in told(folder)[0].values() if v["name"] == "One")
    parts = [(ground, np.subtract([points[0], points[-1]], (EAST, NORTH)).tolist()) for ground, points in one["parts"]]
    assert parts == [("path", [[0, 0], [1000, 400]]), ("forest ride", [[1000, 400], [0, 0]])]
    assert {"on": [[0.5, 0.5]], "words": "crosses a gravel road Kelluka tee"} in one["notes"]
    assert one["zones"] == [{"name": "Suursoo skv", "closed": "1 Feb to 30 Jun", "metres": 100, "on": [0.1]}]


def test_all_parts_of_a_closed_zone_are_on_the_map(loops_there):
    """And the hole in one of them."""
    two = shapely.union_all([area(0, 0, 90, 90), area(600, 600, 800, 800).difference(area(650, 650, 700, 700))])
    loops_there.park.zones[:] = [parks.Zone("Lahemaa RP, Kaks", parks.ALL_YEAR, "", two)]
    review.describe("west", [[loops_there.loop("One", RING)], []], SPANS)
    (zone,) = json.loads((loops_there.folder / "loops.json").read_text())["zones"]
    corners = sorted(np.subtract(ring, (EAST, NORTH)).min(0).tolist() for ring in zone["rings"])
    assert corners == [[0, 0], [600, 600], [650, 650]] and (zone["name"], zone["closed"]) == ("Kaks", "all year")


def test_a_route_through_points_that_an_agent_chose(loops_there, monkeypatch):
    """The tool goes through them in their order, names the closed zone on the way, says how far from it a point lies, and keeps to mapped
    ways if it is asked to."""
    ring = [spot(*p) for p in ((0, 0), (500, 100), (1000, 400), (0, 400), (0, 0))]
    out = server.plot_route(ring, date="2027-05-01", name="Minu ring")
    assert (out["name"], out["km"], out["loop"], out["crosses_itself"]) == ("Minu ring", 2.8, True, "no")
    zone = "Lahemaa RP, Suursoo skv: closed 1 Feb to 30 Jun, also on that day; 100 m of the route, from km 0.1"
    assert out["closed_zones"] == [zone]
    assert out["points_off_the_route"] == [f"{spot(500, 100)}: 100 m"]
    ways = [
        ("path", "", RING[:4], {}),
        ("no path", "", RING[3:], {"official": False}),
        ("gravel road", "", [(0, 0), (-90, 0)], {}),
    ]
    small = land(ways)
    monkeypatch.setattr(parks, "load", lambda: small)
    ends = [spot(0, 0), spot(0, 400)]  # along the side that has no path, or round by the other three
    assert server.plot_route(ends)["km"] == 0.4 and server.plot_route(ends, mapped_ways_only=True)["km"] == 2.4
    with pytest.raises(routes.NoRoute, match="Name the place for the car"):
        server.plot_route(ends, parking="any")


def _allowed(some, metres, long, there):
    """Whether loops may be chosen together, by the words of the rules: no two share over a fifth of the shorter one, and half of each is on
    no other. For what is `there` already only what is new counts."""
    for a, b in itertools.combinations(some, 2):
        short, other = sorted((a, b), key=lambda k: long[k])
        if max(a, b) >= there and metres[short, other] > 0.2 * long[short]:
            return False
    for k in some:
        before, now = metres[k, :there].sum(), metres[k, some].sum()
        if now > 0.5 * long[k] and (k >= there or now > before):
            return False
    return set(range(there)) <= set(some)


def test_no_other_choice_is_better():
    """On pools so small that every choice can be tried."""
    rng, none = np.random.default_rng(5), 0
    for turn in range(100):
        there = int(rng.integers(0, 5))
        n = there + int(rng.integers(3, 6))
        long, value = rng.uniform(5000, 9000, n), rng.uniform(1, 20, n)
        metres = np.where(rng.random((n, n)) < 0.8, rng.uniform(500, 1500, (n, n)), 0)
        metres = np.where((metres > 0) & (metres.T > 0), metres, 0) * (1 - np.eye(n))
        every = [some for k in range(n + 1) for some in itertools.combinations(range(n), k)]
        best = max(value[list(some)].sum() for some in every if _allowed(list(some), metres, long, there))
        chosen = review.choose(metres, long, value, there)
        assert _allowed(chosen, metres, long, there) and value[chosen].sum() == pytest.approx(best), turn
        none += len(chosen) == there
    assert none < 40


def test_a_choice_from_many():
    """More than the solver gets to the end with: it is still better than what one finds by taking the best one that fits, again and again."""
    rng, n = np.random.default_rng(3), 300
    at, long, value = rng.uniform(0, 12_000, (n, 2)), rng.uniform(5000, 13_000, n), rng.uniform(5, 30, n)
    metres = np.maximum(2600 - np.hypot(*(at[:, None] - at).transpose(2, 0, 1)), 0) * (1 - np.eye(n))
    simple = []
    for k in np.argsort(-value):
        if _allowed([*simple, int(k)], metres, long, 0):
            simple.append(int(k))
    chosen = review.choose(metres, long, value)
    assert _allowed(chosen, metres, long, 0) and value[chosen].sum() > 1.02 * value[simple].sum()


def _solve_there(work, put):
    put.put(review.choose(*work))


def test_a_choice_leaves_the_process_as_it_was(capfd):
    """The solver starts threads: if it did so here, any copy of this process that has to choose as well would wait for ever, as the next
    search of a page did once. Nor does it write anything."""
    rng, n = np.random.default_rng(1), 80  # with only a few loops it would start none
    metres = np.where(rng.random((n, n)) < 0.1, 1500.0, 0)
    some, threads = (
        (np.maximum(metres, metres.T), np.full(n, 6000.0), rng.random(n)),
        lambda: os.listdir("/proc/self/task"),
    )
    before = threads()
    best = review.choose(*some)
    assert len(best) > 10 and threads() == before
    fork = multiprocessing.get_context("fork")
    copy = fork.Process(target=_solve_there, args=(some, answer := fork.SimpleQueue()))
    copy.start()
    copy.join(20)
    copy.kill()
    assert copy.exitcode == 0 and answer.get() == best and not any(capfd.readouterr())


def test_the_choice_that_there_is_stays_unless_another_is_better(monkeypatch):
    """Else a search could go to and fro between two that are worth the same. It stays too if the solver finds none in time."""
    one, two = (routes.Route("", name, [name], LineString([(0, 0), (1000, 0)]), score=1.0) for name in "ab")
    shared = SimpleNamespace(common=lambda some: 900 * (1 - np.eye(len(some))))
    best = lambda begin, there=[]: review._best(shared, there, [one, two], begin)  # noqa: E731
    assert best([one]) == [one] and best([two]) == [two] and len(best([])) == 1
    two.score = 1.1
    assert best([one]) == [two] and best([], [two]) == []
    monkeypatch.setattr(review, "milp", lambda *_, **more: SimpleNamespace(x=None))
    assert best([one]) == [one] and best([]) == []


def test_the_limits_for_a_page_of_loops():
    """Loops of 5 to 15 km in two sets; two of them share at most a fifth of the shorter one, and half of each is on no other."""
    assert [(min(a for a, _ in some), max(b for _, b in some)) for some in review.SETS] == [(5, 13), (13, 15)]
    assert (review.SHARED, review.OWN, review.LEAST) == (0.2, 0.5, 0.3)


@pytest.mark.connects
def test_the_command_searches_again_if_told_to(monkeypatch, tmp_path, capsys):
    """And it opens the page to the Wi-Fi only if told to."""
    built, there = [], tmp_path / "review" / "west-of-vosu"
    there.mkdir(parents=True)
    (there / "loops.json").write_text(json.dumps({"area": "west of Võsu", "loops": []}))
    monkeypatch.setattr(parks, "DATA", tmp_path)
    monkeypatch.setattr(review, "build", lambda words, say: built.append(words))
    monkeypatch.setattr(review._Server, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    review.main(["--port=0"])
    assert built == []
    review.main(["--again", "--port=0"])
    assert built == ["west of Võsu"] and "Wi-Fi" not in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ what is said


@pytest.fixture
def two_loops(tmp_path):
    parts = [["path", [[600_000, 6_600_000], [603_000, 6_600_000]]]]
    some = [{"n": n, "id": k, "name": k, "km": 3.0, "metres": 3000.0, "parts": parts} for n, k in ((1, "a"), (2, "b"))]
    (tmp_path / "loops.json").write_text(json.dumps({"area": "here", "loops": some}))
    return tmp_path


@contextlib.contextmanager
def room_for(file, more):
    """The disk takes only so many bytes more of a file: the last row is cut in the middle, as on a full disk."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (file.stat().st_size + more, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def test_what_could_not_be_written_is_not_taken_for_said(two_loops):
    """Else another window would show it, though it is on no disk."""
    mine = review.Remarks(two_loops)
    mine.put("a", {"comment": "first"})
    with room_for(two_loops / "remarks.log", 40), pytest.raises(OSError):
        mine.put("b", {"comment": "second"})
    assert set(mine.said) == {"a"}


def test_what_several_windows_say_is_put_together(two_loops):
    """Each tells only what was changed in it. What was typed earlier than something that was said meanwhile is written down, and does
    not count; also after a new start. An older page sends all that it knows."""
    mine, spots = review.Remarks(two_loops), [{"x": 600_100, "y": 6_600_000, "words": "a fence"}]
    mine.put("a", {"comment": "over the ridge"})
    mine.put("a", {"verdict": "good"})
    one = mine.put("a", {"spots": spots, "ago": 300})
    assert (one["verdict"], one["comment"], [s["words"] for s in one["spots"]]) == (
        "good",
        "over the ridge",
        ["a fence"],
    )
    for again in (mine, review.Remarks(two_loops)):
        one = again.put("a", {"comment": "typed an hour ago", "verdict": "no", "ago": 3_600_000})
        assert (one["verdict"], one["comment"]) == ("good", "over the ridge")
        assert again.put("b", {"comment": "nothing newer here", "ago": 3_600_000})["comment"] == "nothing newer here"
    late = [row["late"] for row in log(two_loops) if "late" in row]
    assert late == [{"verdict": "no", "comment": "typed an hour ago"}] * 2, "every version is in the log"
    ahead = dt.datetime.now() + dt.timedelta(hours=2)  # and an older row, that does not tell in which part of the world
    old = {"route": "b", "verdict": "", "comment": "before the clock was set back", "spots": [], "changed": ahead}
    with open(two_loops / "remarks.log", "a") as file:
        file.write(json.dumps(old, default=lambda day: day.isoformat(timespec="seconds")) + "\n")
    mine = review.Remarks(two_loops)
    assert mine.said["b"]["comment"] == "before the clock was set back"
    assert mine.put("b", {"comment": "typed now"})["comment"] == "typed now"
    assert mine.put("a", {"verdict": "", "comment": "", "spots": []})["comment"] == "", "all is taken back"
    assert mine.put("a", {"verdict": "maybe", "comment": "all", "spots": spots, "area": "here"})["comment"] == "all"
    for wrong in (
        {"verdict": "bad"},
        {"comment": 3},
        {"spots": "here"},
        {"spots": [{"x": 1, "y": 2}]},
        {"comment": None},
    ):
        with pytest.raises(ValueError):
            mine.put("a", wrong)
    assert mine.said["a"]["comment"] == "all" and review.Remarks(two_loops).said == mine.said


def test_each_part_counts_by_when_it_was_typed(two_loops, monkeypatch):
    """Not by when it arrives, also in the same second, and the same after a new start; and a failure leaves what was said before."""
    noon = dt.datetime(2027, 5, 1, 12).astimezone()

    class Clock(dt.datetime):
        at = noon

        @classmethod
        def now(cls, zone=None):
            return cls.at

    monkeypatch.setattr(review.dt, "datetime", Clock)
    mine, minute = review.Remarks(two_loops), 60_000
    mine.put("a", {"comment": "at 11:59", "ago": minute})
    mine.put("a", {"verdict": "good", "ago": 5 * minute})
    for again in (mine, review.Remarks(two_loops)):
        one = again.put(
            "a", {"verdict": "maybe", "comment": "at 11:57", "ago": {"verdict": 4 * minute, "comment": 3 * minute}}
        )
        assert (one["verdict"], one["comment"]) == ("maybe", "at 11:59"), "each part by its own time"
        assert again.put("a", {"verdict": "good", "ago": 6 * minute})["verdict"] == "maybe"
    mine.put("b", {"comment": "a tenth of a second ago", "ago": 100})
    assert mine.put("b", {"comment": "eight tenths ago", "ago": 800})["comment"] == "a tenth of a second ago"
    again = review.Remarks(two_loops)
    assert again.put("b", {"comment": "seven tenths ago", "ago": 700})["comment"] == "a tenth of a second ago", (
        "nor then"
    )
    mine = review.Remarks(two_loops)
    Clock.at = noon - dt.timedelta(hours=2)  # the clock was set back, or one has travelled west
    assert mine.put("b", {"comment": "typed now"})["comment"] == "typed now"
    said, add = dict(mine.said), review.Remarks._add
    monkeypatch.setattr(
        review.Remarks, "_add", lambda *_: (_ for _ in ()).throw(OSError(28, "No space left on device"))
    )
    with pytest.raises(OSError):
        mine.put("b", {"comment": "older", "ago": 9 * minute})
    monkeypatch.setattr(review.Remarks, "_add", add)
    assert review.Remarks(two_loops).said == mine.said == said


def test_a_window_that_asks_while_something_is_saved_hears_of_it_next_time(two_loops, monkeypatch):
    mine, add, asked = review.Remarks(two_loops), review.Remarks._add, []
    mark, body = mine.news(None)
    assert json.loads(body) == {} and mine.news(mark) == (mark, None)

    def slow(self, one):
        add(self, one)
        asked.append(threading.Thread(target=lambda: asked.append(mine.news(mark))))
        asked[0].start()
        time.sleep(0.2)  # it is in the log, but not yet in what is told

    monkeypatch.setattr(review.Remarks, "_add", slow)
    mine.put("a", {"comment": "a bog"})
    asked[0].join()
    seen, body = asked[1]
    assert body and json.loads(body)["a"]["comment"] == "a bog" and seen != mark and mine.news(seen) == (seen, None)


def test_two_windows_save_at_once(two_loops, monkeypatch):
    """The file for the agents ends with the words of both, though the first is slow to be written."""
    mine, write, calls = review.Remarks(two_loops), parks._write, []

    def slow(*args, **more):
        calls.append(1)
        time.sleep(0.4 if len(calls) == 1 else 0)
        write(*args, **more)

    monkeypatch.setattr(parks, "_write", slow)
    first = threading.Thread(target=mine.put, args=("a", {"comment": "one"}))
    first.start()
    while not calls:
        time.sleep(0.01)
    mine.put("b", {"comment": "two"})
    first.join()
    kept = json.loads((two_loops / "remarks.json").read_text())
    assert [v["comment"] for v in kept] == ["one", "two"], "in the order of the loops"


@pytest.mark.connects
def test_other_sites_and_other_computers(two_loops, monkeypatch):
    """The page is at one address of this computer. No other site can put it, or what it reads, into its own pages, and nothing of it stays
    in the store of a browser. On a Wi-Fi only computers of the same network are answered."""
    walls = {
        "Cross-Origin-Resource-Policy": "same-origin", "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
    }  # fmt: skip
    server = review._Server(two_loops, 0)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        line = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        for name in ("/", "/loops.json", "/remarks.json", "/none"):
            line.request("GET", name, headers={"Host": f"127.0.0.1:{server.server_port}"})
            reply = line.getresponse()
            reply.read()
            assert {k: reply.headers[k] for k in walls} == walls, name
            rules = reply.headers["Content-Security-Policy"]
            assert "default-src 'self'" in rules and "frame-ancestors 'none'" in rules, name
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.shutdown()
        server.server_close()
    card = json.dumps([{"addr_info": [{"local": "192.168.1.23", "prefixlen": 24}]}])
    with monkeypatch.context() as m:
        m.setattr(review, "Path", lambda at: SimpleNamespace(glob=lambda what: [Path(at) / "wlan7" / "wireless"]))
        m.setattr(
            review.subprocess, "run", lambda words, **_: SimpleNamespace(stdout=card if words[-1] == "wlan7" else "")
        )
        assert review._wlan() == ("192.168.1.23", 24)
    seen, done = [], threading.Event()

    def forever(server):
        seen.append(str(server.near))
        if server.server_address[0] == "127.0.0.1":
            assert done.wait(5)
            raise KeyboardInterrupt
        done.set()

    monkeypatch.setattr(review, "_wlan", lambda: ("127.0.0.2", 24))
    monkeypatch.setattr(review, "_folder", lambda words: two_loops)
    monkeypatch.setattr(review._Server, "serve_forever", forever)
    review.main(["here", "--wlan", "--port=0"])
    assert sorted(seen) == ["127.0.0.0/24", "127.0.0.0/8"], "of a Wi-Fi only its own network is answered"


# ------------------------------------------------------------------------------------------------ the page, in a real browser


CHROME = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
in_chrome = pytest.mark.skipif(not CHROME, reason="no Chrome or Chromium on this computer")


class Chrome:
    """A browser without a window, told what to do over two pipes, as its own tools do: so the project needs no other program for it. It
    knows no address but this computer: no tile is asked for."""

    def __init__(self, folder):
        to, back = os.pipe(), os.pipe()
        flags = (
            "--headless=new --remote-debugging-pipe --no-first-run --no-default-browser-check --disable-gpu --disable-sync "
            "--disable-background-networking --disable-component-update --disable-background-timer-throttling "
            "--disable-renderer-backgrounding --disable-backgrounding-occluded-windows --window-size=1400,900"
        ).split()
        flags += [
            f"--user-data-dir={folder}",
            "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
            "about:blank",
        ]
        # It reads commands from its file 3 and answers on 4.
        start = ["bash", "-c", f'exec "$@" 3<&{to[0]} 4>&{back[1]}', "-", CHROME, *flags]
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        self.program = subprocess.Popen(start, pass_fds=(to[0], back[1]), **quiet)
        os.close(to[0]), os.close(back[1])
        self.to, self.back, self.rest, self.number, self.faults = to[1], back[0], b"", 0, []

    def ask(self, method, session=None, **params):
        self.number += 1
        one = {"id": self.number, "method": method, "params": params} | ({"sessionId": session} if session else {})
        os.write(self.to, json.dumps(one).encode() + b"\0")
        until = time.monotonic() + 30
        while True:
            while b"\0" not in self.rest:
                assert select.select([self.back], [], [], max(0, until - time.monotonic()))[0], f"no answer to {method}"
                self.rest += os.read(self.back, 1 << 16) or pytest.fail("the browser is gone")
            words, self.rest = self.rest.split(b"\0", 1)
            told = json.loads(words)
            if told.get("method") == "Runtime.exceptionThrown":
                self.faults.append(told["params"]["exceptionDetails"])
            if told.get("id") == self.number:
                assert "error" not in told, f"{method}: {told}"
                return told["result"]

    def close(self):
        with contextlib.suppress(Exception):
            self.ask("Browser.close")
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.program.wait(10)
        self.program.kill()
        os.close(self.to), os.close(self.back)


class Window:
    """A tab with the page in it. What is typed and clicked goes in as if by hand."""

    def __init__(self, chrome, address, beside=False):
        """`beside` the others, as on a second screen or a phone; else a tab in front of them, which hides them."""
        self.chrome, self.id = (
            chrome,
            chrome.ask("Target.createTarget", url="about:blank", newWindow=beside)["targetId"],
        )
        self.session = chrome.ask("Target.attachToTarget", targetId=self.id, flatten=True)["sessionId"]
        self.ask("Runtime.enable"), self.ask("Page.enable")
        self.ask("Page.navigate", url=address)
        self.until("document.querySelector('.row')")

    def ask(self, method, **params):
        return self.chrome.ask(method, self.session, **params)

    def __call__(self, script):
        told = self.ask("Runtime.evaluate", expression=script, returnByValue=True, awaitPromise=True)
        assert "exceptionDetails" not in told, told["exceptionDetails"]
        return told["result"].get("value")

    def until(self, script, seconds=10):
        end = time.monotonic() + seconds
        while not (found := self(f"Boolean({script})")):
            assert time.monotonic() < end, (
                f"never so: {script}. The page: {self('document.body.innerText.slice(-600)')!r}"
            )
            time.sleep(0.03)
        return found

    def type(self, words, where=None):
        if where:
            self(f"document.querySelector({where!r}).focus()")
        self.ask("Input.insertText", text=words)

    def press(self, key):
        named = {"Enter": (13, "\r"), "Escape": (27, ""), "ArrowRight": (39, "")}
        code, text = named.get(key, (ord(key.upper()[0]), key))
        for kind in ("keyDown", "keyUp"):
            more = {"text": text} if text and kind == "keyDown" else {}
            self.ask("Input.dispatchKeyEvent", type=kind, key=key, windowsVirtualKeyCode=code, **more)

    def click(self, x, y):
        """On the map, at a place of the land."""
        script = f"map.latLngToContainerPoint(at([{EAST + x}, {NORTH + y}])).add(L.point(map.getContainer().getBoundingClientRect()))"
        there = self(f"(({{ x, y }}) => ({{ x, y }}))({script})")
        for kind in ("mousePressed", "mouseReleased"):
            self.ask("Input.dispatchMouseEvent", type=kind, **there, button="left", clickCount=1)

    def front(self):
        """Go to this window: those behind it are hidden, as tabs are."""
        self.ask("Page.bringToFront")

    def close(self):
        self.chrome.ask("Target.closeTarget", targetId=self.id)


class Program:
    """The program behind the page. It can be stopped, so that every line to it is dead, and started again at the same address, also with
    another part of the park."""

    def __init__(self, folder):
        self.port = 0
        self.start(folder)

    def start(self, folder):
        self.server, self.lines = review._Server(folder, self.port), []
        self.port, accept = self.server.server_port, self.server.get_request

        def get_request():
            line, where = accept()
            self.lines.append(line)
            return line, where

        self.server.get_request = get_request
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        for line in self.lines:
            with contextlib.suppress(OSError):
                line.shutdown(socket.SHUT_RDWR)


@pytest.fixture(scope="module")
def chrome(tmp_path_factory):
    browser = Chrome(tmp_path_factory.mktemp("chrome"))
    yield browser
    browser.close()


@pytest.fixture
def page(loops_there, chrome):
    """The page with the loops of the land above, and a way to open windows on it."""
    loop, folder = loops_there.loop, loops_there.folder
    found = [[loop("One", RING, 3.0), loop("Two", TWO, 2.0), loop("Alone", ALONE)], [loop("Long", LONG)]]
    review.describe("west", found, SPANS)
    program, windows = Program(folder), []

    number, ids = ({v["name"]: v[k] for v in told(folder)[0].values()} for k in ("n", "id"))

    def open_(name="", beside=False):
        windows.append(Window(chrome, f"http://127.0.0.1:{program.port}/#{number.get(name, '')}", beside))
        return windows[-1]

    yield SimpleNamespace(program=program, open=open_, folder=folder, n=number, id=ids, loop=loop)
    for window in windows:
        with contextlib.suppress(AssertionError):
            window.close()
    program.stop()
    faults, chrome.faults = chrome.faults, []
    assert faults == [], "an error in the page"


def log(folder):
    return [json.loads(row) for row in (folder / "remarks.log").read_text().splitlines()]


SAVED = "document.querySelector('#state').textContent.startsWith('Saved')"
ONE = "loops.find((l) => l.name === 'One')"
TO_DO = "document.querySelector('#which button').innerText"
UNSENT = "Object.keys(localStorage).filter((k) => k.startsWith('unsent')).length"


@in_chrome
def test_what_is_typed_and_clicked_is_kept_for_the_right_loop(page):
    """A comment, a verdict by key, and spots on the map with the place that was clicked, on a loop and beside all of them."""
    window = page.open("One")
    assert window("document.querySelector('#loop h2').textContent") == f"{page.n['One']} One"
    window.type("märg õõtsik 🐻", "#comment")
    window.until(SAVED)
    window.press("Escape")
    window.press("1")
    window.until("!waiting.size && " + SAVED)
    window.click(300, 0)
    window.until("document.querySelector('.popup input')")
    window.type("a fence", ".popup input")
    window.press("Enter")
    window.until("!waiting.size && " + SAVED)
    window.press("ArrowRight")
    window.until("now.name === 'Two'")
    window.press("3")
    window.until("!waiting.size && " + SAVED)
    window.press("Escape")  # back to all loops
    window.until("!now")
    window.click(400, 700)  # between the loops
    window.until("document.querySelector('.popup input')")
    window.type("why is nothing here?", ".popup input")
    window.press("Enter")
    window.until("!waiting.size && " + SAVED)
    said = review.Remarks(page.folder).said
    one, two, other = said[page.id["One"]], said[page.id["Two"]], said[review.LAND]
    assert (one["verdict"], one["comment"], two["verdict"], other["verdict"]) == ("good", "märg õõtsik 🐻", "no", "")
    (fence,), (empty,) = one["spots"], other["spots"]
    assert (fence["words"], fence["km"]) == ("a fence", pytest.approx(0.3, abs=0.02))
    assert (fence["x"], fence["y"]) == pytest.approx((EAST + 300, NORTH), abs=4)
    assert empty["words"] == "why is nothing here?"
    assert (empty["x"], empty["y"]) == pytest.approx((EAST + 400, NORTH + 700), abs=8)
    assert window(UNSENT) == 0 and set(said) == {page.id["One"], page.id["Two"], review.LAND}
    again = page.open("One")
    assert again("document.querySelector('#comment').value") == "märg õõtsik 🐻"
    assert again("document.querySelector('.verdict .good').getAttribute('aria-pressed')") == "true"
    assert again(TO_DO) == "To do 1", "one of three is left"


@in_chrome
def test_what_is_typed_while_the_program_is_stopped_is_not_lost(page, tmp_path):
    """In three windows, two of them on one loop, that are closed before it runs again. Meanwhile it shows another part of the park at the
    same address, which gets none of it; the loops are searched anew, and one of them has gone; and of the other one something newer is
    said."""
    windows = [page.open(name) for name in ("One", "Two", "One")]
    page.program.stop()
    for window, words in zip(windows, ("first", "second", "third")):
        window.type(words, "#comment")
        window.until("!document.querySelector('#alarm').hidden")
        assert "Not saved" in window("document.querySelector('#alarm').textContent"), "it does not say that it is saved"
        window.close()
    other = tmp_path / "other"
    other.mkdir()
    (other / "loops.json").write_text(
        (page.folder / "loops.json").read_text().replace('"area":"west"', '"area":"other"')
    )
    page.program.start(other)
    window = page.open()
    window.until("!waiting.size && !sending")
    assert log(other) == [] and window(UNSENT) == 3, "the words wait for their own part of the park"
    page.program.stop()
    window.close()
    review.describe("west", [[page.loop("Two", TWO), page.loop("Alone", ALONE)], []], SPANS)
    time.sleep(1)  # when something was said is known to the second
    review.Remarks(page.folder).put(page.id["Two"], {"comment": "newer"})
    page.program.start(page.folder)
    window = page.open()
    window.until("!waiting.size && " + SAVED)
    words = [(v["route"], v["comment"]) for v in log(page.folder)]
    assert [w for k, w in words if k == page.id["One"]] == ["first", "third"], "both, though the loop has gone"
    late = [row["late"] for row in log(page.folder) if "late" in row]
    assert {w for k, w in words if k == page.id["Two"]} == {"newer"} and late == [{"comment": "second"}], (
        "all is kept, and the last word counts"
    )
    assert window(UNSENT) == 0 and window("said(loops.find((l) => l.name === 'Two')).comment") == "newer"


@in_chrome
def test_what_the_program_refuses_is_not_called_saved(page, monkeypatch):
    """The disk is full: the page says so, keeps the words, and saves them by itself as soon as there is room."""
    window, sync = page.open("One"), os.fsync
    monkeypatch.setattr(
        review.os, "fsync", lambda number: (_ for _ in ()).throw(OSError(28, "No space left on device"))
    )
    window.type("too wet", "#comment")
    window.until("!document.querySelector('#alarm').hidden")
    assert "No space left" in window("document.querySelector('#alarm').textContent") and window(UNSENT) == 1
    seen = window(
        "(({ width, height, top }) => [width, height, top])(document.querySelector('#alarm').getBoundingClientRect())"
    )
    assert seen[0] > 300 and seen[1] > 20 and seen[2] == 0, "right at the top, over all the rest"
    assert window("document.elementFromPoint(20, 5).id") == "alarm"
    assert not window(SAVED)
    monkeypatch.setattr(review.os, "fsync", sync)
    window.until("!waiting.size && " + SAVED)
    assert window("document.querySelector('#alarm').hidden") and window(UNSENT) == 0
    assert review.Remarks(page.folder).said[page.id["One"]]["comment"] == "too wet"


@in_chrome
def test_what_is_typed_while_it_is_being_saved(page, monkeypatch):
    """The program takes its time: the words that come meanwhile are sent too; also the longest comment, and the last word before the
    window is closed."""
    put, begun = review.Remarks.put, threading.Event()

    def slow(*args):
        begun.set()
        time.sleep(0.6)
        return put(*args)

    monkeypatch.setattr(review.Remarks, "put", slow)
    window, last = page.open("One"), lambda: log(page.folder)[-1]["comment"]  # noqa: E731
    window.type("no bridge", "#comment")
    assert begun.wait(5)
    window.type(", and a bull")
    window.until("!waiting.size && " + SAVED)
    assert last() == "no bridge, and a bull"
    window.type("õ" * 20_000)
    window.until("!waiting.size && " + SAVED)
    assert len(last()) == 20_000, "as much as the page lets one type"
    window("document.querySelector('#comment').value = ''")
    window.type("wet")
    window.close()
    until = time.monotonic() + 5
    while last() != "wet":
        assert time.monotonic() < until, "it was typed right before the window was closed"
        time.sleep(0.05)


@in_chrome
def test_two_windows_and_new_loops(page):
    """What is said in one window is seen in another when one comes back to it, and does not take the place of what is typed there. The page
    tells of new loops, and keeps what is typed about one that has gone meanwhile."""
    one, two = page.open("One"), page.open("Two")
    one.front()
    one.type("from one", "#comment")
    one.until(SAVED)
    assert one(TO_DO) == "To do 2", "a comment is enough"
    two.front()
    two.until(f"said({ONE}).comment === 'from one'")
    two(f"open({ONE})")
    assert two("document.querySelector('#comment').value") == "from one"
    two.press("2")
    two.until("!waiting.size && " + SAVED)
    kept = review.Remarks(page.folder).said[page.id["One"]]
    assert (kept["verdict"], kept["comment"]) == ("maybe", "from one")
    alone, loop = routes.read(page.id["Alone"]), page.loop
    review.describe("west", [[routes.replace(alone, score=1.0), loop("New", TWO[::-1])], []], SPANS)
    one.front()
    one.until("!document.querySelector('#news').hidden")
    one.type(", and more", "#comment")
    one.until("!waiting.size && " + SAVED)
    kept = {v["name"]: v for v in review.Remarks(page.folder).table()}
    assert kept["One"]["comment"] == "from one, and more" and kept["One"]["n"] == page.n["One"]
    assert "One" not in {v["name"] for v in told(page.folder)[0].values()}


@in_chrome
def test_the_page_shows_what_is_written_of_a_loop(page):
    """Its closed zone with the season, what it shares with others, each thing to look at and where that is; and the maps lie right under
    it: worked out here from the corner and the size of the tiles of Maa- ja Ruumiamet."""
    loops = {v["name"]: v for v in told(page.folder)[0].values()}
    window, one, text = page.open("One"), loops["One"], "document.querySelector('#loop').innerText"
    shown, zone = window(text), "Closed 1 Feb to 30 Jun: Suursoo skv, 100 m of the loop from km 0.1"
    for words in (zone, "2.8 km", one["start"], one["start_place"], "Suur kivi (boulder)"):
        assert words in shown, words
    assert int(re.search(rf"Shares (\d+) m with loop {page.n['Two']}\b", shown)[1]) == pytest.approx(400, abs=40)
    assert one["notes"] and all(note["words"] in shown for note in one["notes"])
    line = np.subtract(window(f"stretch({ONE}, 0.1, 1.2)"), (EAST, NORTH))
    assert LineString(line).equals_exact(LineString([(100, 0), (1000, 0), (1000, 200)]), 0.5), "where a remark is shown"
    x, y = EAST + 700, NORTH + 40
    for z in (6, 10):
        side = 1_024_000 / 2**z
        tile = f"{{ ...map.project(at([{x}, {y}]), {z}).divideBy(256).floor(), z: {z} }}"
        column, row = int((x - 40_500) // side), int((y - 5_993_000) // side)  # counted from the south-west corner
        assert window(f"bases.map.getTileUrl({tile})").endswith(f"@LEST/{z}/{column}/{row}.png")
        bbox = re.search(r"bbox=([\d.,]+)", window(f"bases.trees.getTileUrl({tile})"))[1].split(",")
        west, south, east, north = map(float, bbox)
        assert west <= x <= east and south <= y <= north and east - west == side == north - south
    window("open(loops.find((l) => l.name === 'Long'))")
    uses = f"Uses 2.4 km of loop {page.n['One']}, 2.4 km of loop {page.n['Two']} in the set of 2–3 km"
    assert uses in window(text)
    body = window("fetch(document.querySelector('.foot a').href).then((r) => r.text())")
    assert len(ET.fromstring(body.encode()).findall("{*}trk")) == 1, "a file for the phone"


@in_chrome
def test_the_line_of_a_loop_and_its_spots_can_be_changed(page):
    """Dashes only where no way is mapped. A spot that is taken back is gone, and the other one stays."""
    window = page.open("Alone")
    styles = window(
        "drawn.loop.getLayers().filter((l) => l.options.pane === 'line' && l.options.color !== '#fff')"
        ".map((l) => [l.options.color, Boolean(l.options.dashArray)])"
    )
    colour = {kind: "#%02x%02x%02x" % output.GROUND[kind][0] for kind in ("earth road", "no path")}
    assert sorted(styles) == sorted([[colour["earth road"], False], [colour["no path"], True]])
    for x, words in ((100, "a fence"), (500, "a bull")):
        window.click(x, 1000)
        window.until("document.querySelector('.popup input')")
        window.type(words, ".popup input")
        window.press("Enter")
        window.until("!waiting.size && " + SAVED)
    window("document.querySelector('#spots .off').click()")
    window.until("!waiting.size && document.querySelectorAll('#spots input').length === 1")
    window.until(SAVED)
    kept = review.Remarks(page.folder).said[page.id["Alone"]]
    assert [s["words"] for s in kept["spots"]] == ["a bull"]
    assert window("document.querySelector('#spots input').value") == "a bull"


@in_chrome
def test_a_loop_is_found_by_a_word(page):
    """Of its name, or of what was said of it, in any set; or by its number."""
    page.program.server.remarks.put(page.id["Long"], {"comment": "Üle raba"})
    window = page.open()
    names = "[...document.querySelectorAll('.row .name')].map((e) => e.title).sort().join()"
    assert window(names) == "Alone,One,Two"
    for words, found in (("alone", "Alone"), ("raba", "Long"), (str(page.n["Two"]), "Two"), ("nowhere", "")):
        window("document.querySelector('#find').value = ''")
        window.type(words, "#find")
        window("document.querySelector('#which button:last-child').click()")  # all of them, not only those to do
        assert window(names) == found, words


@in_chrome
def test_the_page_tells_what_has_come_of_the_wishes(page):
    """Of a mended loop: what it was, what was said of it then, and which of the wishes it meets."""
    away, old = here((900, 1500), (450, 1000)), page.id["Alone"]
    spots = [{"x": x, "y": y, "words": words} for (x, y), words in zip(away, ("not here", "nor here"))]
    page.program.server.remarks.put(old, {"verdict": "good", "comment": "over the ridge", "spots": spots})
    (page.folder / "wishes.json").write_text(json.dumps({old: {"away": away}}))
    new = page.loop("Alone", [(0, 1000), (900, 1000), (700, 1500), (0, 1500), (0, 1000)], was=old)
    review.describe("west", [[new], []], SPANS)
    window = page.open("Alone")
    shown = window("document.querySelector('.was').innerText")
    left = round(100 * told(page.folder)[0][page.n["Alone"]]["was"]["left"])
    assert 60 < left < 90 and f"it was 2.8 km, and {left} % of that is still the same" in shown
    assert "Then you said ✓ Good: “over the ridge”" in shown
    assert "not here ✓ done" in shown and "nor here ✗ not done" in shown


# ------------------------------------------------------------------------------------------------ what once went wrong


def test_a_disk_that_was_full_for_a_while(two_loops):
    """What is said once there is room again is there after a new start."""
    mine = review.Remarks(two_loops)
    mine.put("a", {"comment": "first"})
    with room_for(two_loops / "remarks.log", 40), pytest.raises(OSError):
        mine.put("b", {"comment": "second"})
    mine.put("b", {"comment": "second"})  # the page tries again
    assert {k: v["comment"] for k, v in review.Remarks(two_loops).said.items()} == {"a": "first", "b": "second"}


@in_chrome
def test_a_verdict_in_one_window_keeps_the_comment_of_another(page):
    """The page is open on the laptop and on the phone. A comment is typed on one, and then a verdict is given on the other."""
    one, two = page.open("One"), page.open("Two", beside=True)
    one.type("a long comment about the bog", "#comment")
    one.until(SAVED)
    two(f"open({ONE})")
    two.press("1")
    two.until("!waiting.size && " + SAVED)
    (kept,) = json.loads((page.folder / "remarks.json").read_text())
    assert (kept["verdict"], kept["comment"]) == ("good", "a long comment about the bog")


@in_chrome
def test_a_window_hears_of_what_is_said_in_another(page):
    """By itself, also where the cursor stands: else one would go on with the old text, and that would take the place of the new one."""
    one, two = page.open("One"), page.open("One", beside=True)
    two("document.querySelector('#comment').focus()")
    one.type("a bog", "#comment")
    one.press("Escape")
    one.press("2")
    one.until(SAVED)
    two.until("document.querySelector('#comment').value === 'a bog'")
    assert two("document.querySelector('.verdict .maybe').getAttribute('aria-pressed')") == "true"
    two.type(" with a bridge")
    two.until("!waiting.size && " + SAVED)
    one.until("document.querySelector('#comment').value === 'a bog with a bridge'")
    say = "say({0}, {{ spots: [...said({0}).spots, {{ x: {1}, y: {2}, words: {3!r} }}] }})"
    one(say.format(ONE, EAST + 300, NORTH, "a fence"))
    two.until("document.querySelectorAll('#spots input').length === 1")
    two("document.querySelector('#spots input').focus()")
    one(say.format(ONE, EAST + 600, NORTH, "a bull"))
    two.until("document.querySelectorAll('#spots input').length === 2")
    two.type(", broken")
    two.until("!waiting.size && " + SAVED)
    kept = review.Remarks(page.folder).said[page.id["One"]]
    assert (kept["verdict"], kept["comment"]) == ("maybe", "a bog with a bridge")
    assert [s["words"] for s in kept["spots"]] == ["a fence, broken", "a bull"]


@in_chrome
def test_a_verdict_does_not_make_an_older_comment_new(page):
    """A comment waits in one window, because the program does not run; then another one is typed on the phone, and then the first window
    gets a verdict."""
    window = page.open("One")
    page.program.stop()
    window.type("too wet", "#comment")
    window.until("!document.querySelector('#alarm').hidden")
    time.sleep(0.2)
    review.Remarks(page.folder).put(page.id["One"], {"comment": "dry in summer"})
    time.sleep(0.2)
    window.press("Escape")
    window.press("1")
    page.program.start(page.folder)
    window.until("!waiting.size && " + SAVED)
    kept = review.Remarks(page.folder).said[page.id["One"]]
    assert (kept["verdict"], kept["comment"]) == ("good", "dry in summer")
    assert window("document.querySelector('#comment').value") == "dry in summer"
    assert [row["late"] for row in log(page.folder) if "late" in row] == [{"comment": "too wet"}], (
        "it is not lost either"
    )


@in_chrome
def test_news_that_come_late_do_not_undo_what_was_typed_meanwhile(page, monkeypatch):
    """The program answers slowly what is said so far; before that arrives, a comment is typed and saved."""
    window, send, begun, go = page.open("One"), review._Page._send, threading.Event(), threading.Event()

    def slow(self, status, *args, **more):
        if (self.command, self.path, status) == ("GET", "/remarks.json", 200):
            begun.set()
            go.wait(5)
        send(self, status, *args, **more)

    monkeypatch.setattr(review._Page, "_send", slow)
    page.program.server.remarks.put(page.id["Two"], {"verdict": "no"})  # else there would be no news
    assert begun.wait(8), "the page asks by itself"
    window.type("a bog", "#comment")
    window.until("!waiting.size && " + SAVED)
    go.set()
    time.sleep(0.5)
    assert window("document.querySelector('#comment').value") == window(f"said({ONE}).comment") == "a bog"
    window.until("said(loops.find((l) => l.name === 'Two')).verdict === 'no'")


@in_chrome
def test_a_remark_that_is_very_long_or_refused_does_not_hold_up_the_others(page):
    """The browser would send only 64 KiB for a window that is closed. What the program refuses stays in the browser, and the page tells."""
    window = page.open("One")
    window(f"say({ONE}, {{ comment: 'õ'.repeat(50_000) }})")
    window.until("!waiting.size && " + SAVED)
    assert len(review.Remarks(page.folder).said[page.id["One"]]["comment"]) == 50_000
    window(f"say({ONE}, {{ comment: 'x'.repeat({review.LONGEST}) }})")
    window("say(loops.find((l) => l.name === 'Two'), { verdict: 'good' })")
    window.until("waiting.size === 1 && !document.querySelector('#alarm').hidden")
    assert "too long" in window("document.querySelector('#alarm').textContent") and window(UNSENT) == 1
    assert review.Remarks(page.folder).said[page.id["Two"]]["verdict"] == "good"


@in_chrome
def test_a_window_with_another_part_of_the_park(page, tmp_path):
    """It stays open while the program shows another part at the same address, and one goes on typing there. When its own part is back, what
    was said of it before is still so."""
    mine, other = page.program.server.remarks, tmp_path / "other"
    mine.put(review.LAND, {"spots": [{"x": EAST + 400, "y": NORTH + 700, "words": "why is nothing here?"}]})
    mine.put(page.id["One"], {"comment": "over the ridge"})
    window = page.open("One")
    other.mkdir()
    (other / "loops.json").write_text(
        (page.folder / "loops.json").read_text().replace('"area":"west"', '"area":"other"')
    )
    page.program.stop()
    page.program.start(other)
    page.open()  # another tab hides the first one; then one comes back to it
    window.front()
    window.until("!document.querySelector('#news').hidden")  # it has asked, and heard that there are other loops now
    assert window(f"[said({ONE}).comment, said(LAND).spots[0].words]") == ["over the ridge", "why is nothing here?"]
    window.press("1")
    window.until("!document.querySelector('#alarm').hidden")
    page.program.stop()
    page.program.start(page.folder)
    window.until("!waiting.size && " + SAVED)
    kept = review.Remarks(page.folder).said
    assert (kept[page.id["One"]]["verdict"], kept[page.id["One"]]["comment"]) == ("good", "over the ridge")


@in_chrome
def test_the_newest_word_counts_after_two_windows_were_closed(page):
    windows = page.open("One"), page.open("One")
    page.program.stop()
    for window, words in zip(windows, ("old", "older no more")):
        window.type(words, "#comment")
        window.until("!document.querySelector('#alarm').hidden")
        window.close()
    time.sleep(1)
    review.Remarks(page.folder).put(page.id["One"], {"comment": "newest, from the phone"})
    page.program.start(page.folder)
    page.open().until("!waiting.size && " + SAVED)
    assert review.Remarks(page.folder).said[page.id["One"]]["comment"] == "newest, from the phone"


def test_the_number_of_a_meridian_stands_at_its_line(walk, white):
    place = parks.Place("x", "point", "point", EAST, NORTH + 3000)
    picture = np.asarray(output.draw_place(walk[0], place, "map", 4, None)).astype(int)
    lines = np.flatnonzero((picture[12] == 90).all(-1))
    numbers = [at[0] for at, words in white if re.fullmatch(r"2\d\.\d{3}", words)]
    assert len(numbers) > 3 and all(np.abs(lines - u).min() <= 5 for u in numbers)
