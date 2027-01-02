"""What the owner and the agents are told, on land that is made up, so that each answer is known beforehand. Offline, and without the
downloaded park."""

import asyncio
import datetime as dt
import inspect
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import LineString, Point, box

from estonian_hiking_trails_mcp import checks, coords, output, routes, server, services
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


RAISED = "raised bog (raba)"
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
        "wet": 0.0, "fen": 0.0, "bare": 0.0, "field": 0.0, "forest": 1.0, "ford": 0, "known": 1.0, "hard": 0.0, "gap": 0.5, "alone": False,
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
        **{k: shapes(k) for k in ("yards", "wetlands", "crossings", "barriers", "water", "fields")},
        parcels=shapes("parcels", ("state", "0")), streams=shapes("streams", ("ditch", 1)),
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
        ("ridge", "", [(1438, 0), (1600, 0)], {"high": 1.0, "official": False}),
        ("ridge", "", [(1600, 0), (1700, 0)], {"high": 1.0, "official": False, "fen": 25.0}),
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
        wetlands=[
            (area(1100, -20, 1200, 20), RAISED), (area(930, -20, 980, 20), RAISED), (area(480, -20, 525, 20), "fen (madalsoo)"),
            (area(1303, -20, 1325, 20), RAISED), (area(1640, -20, 1665, 20), "wet ground (soovik)"), (area(1990, -9, 1998, 9), "fen (madalsoo)"),
        ],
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
    that is not so: neither the bridged river, nor the field with a road, nor the bog that the gravel road leads through."""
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
        {"from_km": 1.6, "to_km": 1.7, "ground": "ridge through a fen"},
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
        "km 0.48: 45 m of fen (madalsoo) on a road or path",
        "km 1.1: 100 m of raised bog (raba) with no road or path",
        "km 1.3: 22 m of raised bog (raba) with no road or path",
        "km 1.64: 25 m of wet ground (soovik) with no road or path",
        "km 1.5: 40 m lie in the water on the map (Kahala järv): keep to the bank",
        "km 1.88: 80 m over a field, with no road or path on the official map",
        "km 0.6 (40 m), 0.95 (30 m): through a yard; if the road there is private, it is closed unless the owner agrees",
        "km 0.91: a barrier for vehicles",
        "km 1.55: the edge of Hara soo is 10 m away, closed off the road 1 Feb to 31 Aug; stay on the way",
    ]
    known = {
        "km": 2.0, "loop": False, "crosses_itself": "no", "walking_hours": 0.7, "climb_m": 16, "lowest_m": 10, "highest_m": 26,
        "km_off_forest_ways": 0.46, "km_unconfirmed": 0.32, "along_ridges": 0.14, "on_marked_trails": 0.25, "walked_before": 0.1,
        "walked_twice": 0, "forest": 1.0, "private_parcels": 2, "land_km": {"private": 1.0, "state": 1.0},
        "streams": "3 crossed, 2 of them with no bridge or culvert mapped", "date": "2027-05-01", "data_date": "2026-12-22",
        "start": spot(0, 0), "start_place": "at bus stop Koht", "end": spot(2000, 0),
        "end_place": "1000 m from a gravel road Liiva tee; the nearest bus stop is Mujal, 600 m away, both in a straight line",
    }  # fmt: skip
    known["km_in_bogs"] = {
        "fen (madalsoo) on a road or path": 0.05, "raised bog (raba) with no road or path": 0.12, "wet ground (soovik) with no road or path": 0.03,
    }  # fmt: skip
    assert {k: full[k] for k in known} == known
    seen = [(s["name"], s["km"], s["metres_away"], s["at"]) for s in full["sights"] + full["camp_sites_within_500_m"]]
    assert seen == [("Suur kivi", 0.8, 50, spot(800, 50)), ("Metsaonn", 1.2, 300, spot(1200, 300))]


LEVEL = lambda x, y: np.full(np.shape(x), 10.0)  # noqa: E731
ROAD = ("gravel road", "", [(0, -2000), (100, -2000)], {})  # the nearest one is told with every start


@pytest.mark.parametrize(
    "kind, km_in_an_hour",
    [
        ("path", 3.7), ("earth road", 4.3), ("forest ride", 3.2), ("gravel road", 4.5), ("paved road", 4.5), ("main road", 4.5),
        ("power line", 3.2), ("beach", 3), ("shore", 3), ("ridge", 2), ("river bank", 2), ("ditch bank", 2), ("no path", 2), ("own track", 2),
        (None, 2),
    ],
)  # fmt: skip
def test_the_time_goes_by_the_ground(monkeypatch, kind, km_in_an_hour):
    """Two hours of level way on each kind of ground in the forest; where no map has a way, one climbs over fallen trees."""
    monkeypatch.setattr(parks, "heights", LEVEL)
    far = 2000 * km_in_an_hour
    park = land([ROAD, ("path", "", [(0, 900), (far, 900)], {}), *([(kind, "", [(0, 0), (far, 0)], {})] if kind else [])])
    route = routes.Route("x-2h-00000", "A walk", ["x"], LineString(here((0, 0), (far, 0))))
    assert checks.check(park, route, None)["walking_hours"] == 2


def test_with_no_way_the_land_makes_the_time(monkeypatch):
    """Over open land one is faster than among trees, but not through an open bog. On a path it makes no difference; and each
    stretch counts for itself, as does the climb."""
    monkeypatch.setattr(parks, "heights", LEVEL)
    trees = land([ROAD, ("path", "", [(0, 900), (3700, 900)], {})], wetlands=[(area(-9, -50, 6009, 50), RAISED)])
    bare = routes.replace(trees, woods=parks.Woods(np.zeros((1200, 150), np.uint8), EAST - 6000, NORTH + 6000))

    def hours(park, *points):
        return checks.check(park, routes.Route("x-1", "A walk", ["x"], LineString(here(*points))), None)["walking_hours"]

    beside, through, on_the_path = [(0, 300), (6000, 300)], [(0, 0), (6000, 0)], [(0, 900), (3700, 900)]
    assert [hours(park, *way) for way in (beside, through, on_the_path) for park in (trees, bare)] == [3, 2, 3, 3, 1, 1]
    assert hours(trees, (0, 900), (3700, 900), (5700, 900)) == 2, "an hour on the path, and another one from its end on"
    monkeypatch.setattr(parks, "heights", lambda x, y: (np.asarray(x) - EAST) / 20)
    assert hours(trees, *on_the_path) == 1.3, "185 m up take 18 minutes more"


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
        assert short["things_to_look_at_on_site"] == 19 and short["sights"] == ["Suur kivi"]
        same = "route name km loop crosses_itself major_asphalt_roads_crossed other_roads_crossed walking_hours start start_place"
        same += " end end_place ground along_ridges km_in_bogs km_off_forest_ways km_unconfirmed on_marked_trails walked_before climb_m"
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


RING = [(0, 0), (1000, 0), (1000, 400), (0, 400), (0, 0)]


@pytest.fixture
def ring(monkeypatch, tmp_path):
    """A land with one ring of ways, 2.8 km round, half of it a path and half a clearing; a gravel road leads to it, and 100 m of it are in a
    closed zone."""
    monkeypatch.setattr(parks, "heights", lambda x, y: np.zeros(np.shape(x)))
    monkeypatch.setattr(routes, "DATA", tmp_path)
    ways = [("path", "", RING[:3], {}), ("forest ride", "", RING[2:], {})]
    ways.append(("gravel road", "Kelluka tee", [(500, -300), (500, 0)], {}))
    park = land(ways, zones=[("Lahemaa RP, Suursoo skv", [(201, 630)], "", area(100, -50, 200, 50))])
    monkeypatch.setattr(parks, "load", lambda: park)


def test_a_route_through_points_that_an_agent_chose(ring, monkeypatch):
    """The tool goes through them in their order, names the closed zone on the way, says how far from it a point lies, and keeps to mapped
    ways if it is asked to."""
    points = [spot(*p) for p in ((0, 0), (500, 100), (1000, 400), (0, 400), (0, 0))]
    out = server.plot_route(points, date="2027-05-01", name="Minu ring")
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


def test_the_number_of_a_meridian_stands_at_its_line(walk, white):
    place = parks.Place("x", "point", "point", EAST, NORTH + 3000)
    picture = np.asarray(output.draw_place(walk[0], place, "map", 4, None)).astype(int)
    lines = np.flatnonzero((picture[12] == 90).all(-1))
    numbers = [at[0] for at, words in white if re.fullmatch(r"2\d\.\d{3}", words)]
    assert len(numbers) > 3 and all(np.abs(lines - u).min() <= 5 for u in numbers)


# ------------------------------------------------------------------------------------------------ a river before the start

RIVER = (LineString(here((-2000, -75), (3000, -75))), ("river", 2))  # narrow on the map, but a river
SQUARE = [(0, 0), (1000, 0), (1000, 800), (0, 800), (0, 0)]


def by_a_river(*more, **facts):
    """A loop with a gravel road 150 m south of it, beyond a river, and another one 600 m north of its far corner."""
    ways = [
        ("path", "", SQUARE, {}),
        ("gravel road", "Kauge tee", [(-500, -150), (1500, -150)], {}), ("public road", "Suur tee", [(-500, -150), (-500, -650)], {}),
        ("path", "", [(1000, 800), (1000, 1400)], {}),
        ("gravel road", "Kuiv tee", [(1000, 1400), (1500, 1400)], {}), ("public road", "Suur tee", [(1500, 1400), (1500, 1900)], {}),
        *more,
    ]  # fmt: skip
    return land(ways, **{"streams": [RIVER], **facts})


def begins(park):
    """Where the program lets the loop begin that is given from its south side on."""
    net = park.network
    at = lambda x, y: int(np.argmin(np.hypot(*(net.nodes - (EAST + x, NORTH + y)).T)))  # noqa: E731
    some = [at(x, 0) for x in range(500, 1000, 100)] + [at(1000, y) for y in range(0, 800, 100)]
    some += (
        [at(x, 800) for x in range(1000, 0, -100)]
        + [at(0, y) for y in range(800, 0, -100)]
        + [at(x, 0) for x in range(0, 501, 100)]
    )
    nodes = routes.begun(park, some)
    assert nodes[0] == nodes[-1] and set(nodes) == set(some) and len(nodes) == len(some)
    return tuple((net.nodes[nodes[0]] - (EAST, NORTH)).round().astype(int).tolist())


def test_a_loop_begins_where_one_gets_with_dry_feet():
    """Not where a road is near in a straight line, with a river between. A bridge makes that road the nearest one again; a way through the
    river does not, nor one through a fen, nor land without a way."""
    assert begins(by_a_river()) == (1000, 800)
    south = [(300, 0), (300, -150)]
    assert begins(by_a_river(("path", "", south, {}))) == (300, 0), "over a bridge"
    for kind, facts in (
        ("path", {"ford": 8}),
        ("path", {"ford": 4}),
        ("forest ride", {"fen": 30.0}),
        ("no path", {}),
        ("river bank", {}),
    ):
        assert begins(by_a_river((kind, "", south, facts))) == (1000, 800), (kind, facts)
    alone = land(
        [
            ("path", "", SQUARE, {}),
            ("gravel road", "", [(-90, -50), (1090, -50)], {}),
            ("public road", "", [(1090, -50), (1090, -950)], {}),
        ]
    )
    assert not np.isfinite(alone.from_road[0]).all() and begins(alone)[1] == 0, (
        "where no way leads to it, beside the nearest road"
    )


def test_the_way_to_the_start_in_words():
    """In a straight line only where nothing lies between; else on foot, by the ways of the map. Nobody is at a stop beyond a river."""
    stops = [("Kuiv", "bus stop", "bus stop", 1500, 1000), ("Kauge", "bus stop", "bus stop", 500, -95)]
    park = by_a_river(places=stops)
    told = lambda x, y, here=park: checks._arrive(here, (EAST + x, NORTH + y), None)  # noqa: E731
    assert (
        told(1000, 800)
        == "600 m from a gravel road Kuiv tee; the nearest bus stop is Kuiv, 539 m away, both in a straight line"
    )
    way = "1900 m on foot from a gravel road Kuiv tee, by the ways on the map"
    assert told(500, 0) == f"{way}; the nearest bus stop is Kauge, 95 m away in a straight line"
    assert told(500, 0, by_a_river(places=stops, streams=[])) == "at bus stop Kauge", "with no river"
    detour = by_a_river(("path", "", [(500, 800), (500, 900), (900, 900), (900, 1300), (1000, 1300)], {}))
    assert told(500, 900, detour).startswith("1000 m on foot from a gravel road Kuiv tee"), "no river, but a way round"
    shut = by_a_river(("gravel road", "Metsa tee", [(0, 840), (0, 1000)], {}), places=stops)
    assert told(0, 800, shut).startswith("40 m from a gravel road Metsa tee"), (
        "right at a road, though no car gets there"
    )
    cut = land(
        [("path", "", SQUARE, {}), ("gravel road", "Kauge tee", [(-500, -150), (1500, -150)], {})],
        streams=[RIVER],
        places=stops,
    )
    assert told(500, 0, cut).startswith(
        "150 m from a gravel road Kauge tee in a straight line, but beyond a river, and no way leads there"
    )


def test_no_route_goes_through_a_river():
    """Not even between two points that were asked for. Then it goes round by a bridge, or the answer says what is in the way."""
    ends = [
        parks.Place(name, "point", "", EAST + x, NORTH + y) for name, x, y in (("here", 300, 0), ("there", 300, -400))
    ]
    south = [("path", "", [(300, 0), (300, -150)], {"ford": 8}), ("path", "", [(300, -150), (300, -400)], {})]
    with pytest.raises(routes.NoRoute, match="The nearest open way is 400 m from there.*no river cuts off"):
        routes.plot(by_a_river(*south), ends)
    route, _ = routes.plot(by_a_river(*south, ("path", "", [(1000, 0), (1000, -150)], {})), ends)
    assert route.line.length == pytest.approx(700 + 150 + 700 + 250), "round by the bridge"
