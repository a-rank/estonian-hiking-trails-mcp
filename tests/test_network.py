"""The map data, the network made from it, and the owner's tracks. Offline.

A small land is drawn here, with one thing of each kind on it, so that it is known beforehand what its network has to be."""

import datetime as dt
import io
import itertools
import json
import os
import pickle
import tempfile
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, Point, Polygon, box

from estonian_hiking_trails_mcp import checks, coords, land, park, places, routes, services, tracks, witness

# The south-west corner of a tile of tree heights. All that is drawn here is in metres from it.
X, Y = 610_000, 6_600_000
KINDS = np.array(park.WAY_NAMES)


def _road(kind, surface, *points, **more):
    return LineString(points), {"tyyp_tekst": kind, "teekate_tekst": surface, "karto_nimi": None, "tee": None, **more}


def _water(kind, width, *points):
    return LineString(points), {"tyyp_tekst": kind, "laius_tekst": width}


def _kind(shape, kind, **more):
    return shape, {"tyyp_tekst": kind, **more}


def _land() -> dict[str, list]:
    """Forest up to the sea in the north, with ways and waters in it: for each layer the shapes, and what is known of
    each."""
    earth, gravel, path = ("Muu tee", "Pinnas"), ("Muu tee", "Kruuskate"), ("Rada", "Pinnas")
    sea = Polygon([(1500, 1800), (1650, 1800), (1650, 1900), (1500, 1900)]).exterior  # the shore of an island
    return {
        "outline": [(box(0, 0, 2000, 1900), {})],
        "roads": [
            _road("Põhimaantee", "Püsikate", (-1500, 100), (2000, 100), tee=1),  # from beyond the edge of the data
            _road("Kõrvalmaantee", "Püsikate", (100, 100), (100, 1600), tee=2),
            _road(*gravel, (100, 500), (1000, 500), tee=3, karto_nimi="Metsa tee"),
            _road(*gravel, (1000, 500), (1900, 500), tee=3, karto_nimi="Metsa tee"),
            _road(*earth, (100, 900), (1000, 900)),
            _road(*earth, (1000, 900), (1900, 900)),
            _road(*earth, (1850, 690), (1850, 1000)),  # over a bridge: the two have no point in common
            _road(*path, (1000.3, 500.2), (1000, 900)),  # drawn not quite to the same point
            _road(*path, (1000, 900), (1000, 1600)),
            _road(*path, (200, 906), (200, 1100)),  # stops 6 m before the road
            _road(*path, (250, 1360), (470, 1360)),  # over a field
            _road(*path, (1420, 1100), (1660, 1100)),  # through a closed zone
            _road(*path, (1660, 1000), (1760, 1000)),  # over the river, where the owner has walked
            _road(*path, (1660, 1250), (1760, 1250)),  # over the river, by a bridge that only OpenStreetMap has
            _road(*path, (1520, 1400), (1640, 1400)),  # through a bog
            _road(*path, (1520, 1850), (1630, 1850)),  # on an island
            _road(*path, (1250, 200), (1450, 200)),
            _road(*path, (1250, 350), (1450, 350)),  # 150 m from the one before, and no way between them
            _road(*path, (1500, 200), (1650, 200)),
            _road(*path, (1500, 350), (1650, 350)),  # here a broad ditch lies between
            _road(*earth, (100, 1500), (500, 1500)),
            _road(*gravel, (100, 1550), (300, 1550)),  # to a farm
            _road(*path, (-450, 750), (-330, 750)),  # over the broad river
            _road(*path, (1090, 1345), (1170, 1345)),  # drawn through the pond
            _road(*path, (-800, 1200), (-600, 1200)),  # over a large meadow
            _road(*path, (500, 245), (700, 245)),  # on the ridge
            _road(*path, (1010, 200), (1010, 300)),  # 60 m from where the ridge ends
            _road(*path, (1000, -420), (1300, -420)),
            _road(*path, (1000, -490), (1300, -490)),  # 70 m from the one before, and 35 m higher
            _road(*path, (2200, 900), (2500, 900)),  # through a fen
            _road(*path, (2200, 830), (2300, 830)),  # near where the strip under a power line ends at that fen
            _road(*path, (2500, 0), (2700, 0)),  # 100 m before the dry end of a river bank
            _road(*path, (2500, 520), (2700, 520)),  # and 120 m behind the place where it gets swampy
        ],
        "rides": [
            (LineString([(400, 520), (400, 880)]), {}),  # ends 20 m before a road on both sides
            (LineString([(600, 300), (600, 1200)]), {}),  # over the gravel road, and past a yard
            (LineString([(700, 1000), (700, 1200)]), {}),
            (LineString([(700, 1240), (700, 1400)]), {}),  # goes on after 40 m
            (LineString([(800, 1000), (800, 1200)]), {}),
            (LineString([(800, 1330), (800, 1500)]), {}),  # and after 130 m
            (LineString([(360, 1250), (360, 1470)]), {}),  # over a field
            (LineString([(1130, 1210), (1130, 1450)]), {}),  # through a pond
            (LineString([(650, 630), (850, 630)]), {}),  # through a quagmire
            (LineString([(-396, 580), (-396, 700)]), {}),  # along in the broad river
            (LineString([(2200, 1000), (2500, 1000)]), {}),  # through a fen
            (LineString([(2200, 1100), (2500, 1100)]), {}),  # over the tip of one
            (LineString([(2200, 1300), (2500, 1300)]), {}),  # over a raised bog
        ],
        "yards": [
            (box(560, 1050, 580, 1070), {}),
            (box(1030, 1200, 1050, 1220), {}),
            (box(1400, 880, 1440, 920), {}),  # the earth road leads through it
            (box(1500, 480, 1540, 520), {}),  # and a road with a number through this one
            (box(180, 1540, 220, 1560), {}),  # and one without through this one
            (box(1790, 555, 1810, 575), {}),  # under the power line, 75 m from where the strip is 20 m before the road
        ],
        "wetlands": [
            _kind(box(1500, 1300, 1650, 1500), "Raba", puis_tekst="Ei"),
            _kind(box(700, 600, 760, 660), "Õõtsik", puis_tekst="Ei"),
            _kind(box(2300, 850, 2340, 1050), "Madalsoo", puis_tekst="Ei"),
            _kind(box(2340, 850, 2345, 1050), "Soovik", puis_tekst="Ei"),
            _kind(box(2380, 1080, 2384, 1120), "Madalsoo", puis_tekst="Jah"),
            _kind(box(2200, 1250, 2450, 1500), "Raba", puis_tekst="Ei"),  # one bog, cut in two where trees begin
            _kind(box(2450, 1250, 2700, 1500), "Raba", puis_tekst="Jah"),
        ],
        "forests": [(box(-1100, -1100, 3100, 1690) - box(300, 1300, 420, 1420) - box(-900, 1000, -500, 1400), {})],
        "fields": [(box(300, 1300, 420, 1420), {})],
        "lakes": [(box(1100, 1300, 1160, 1360), {"nimetus": "Tiik"})],
        "streams": [
            _water("Kraav", "2-4 m", (1200, 700), (1200, 1100)),
            _water("Kraav", "2-4 m", (1300, 800), (1300, 1000)),
            _water("Kraav", "Torus", (1600, 800), (1600, 1000)),
            _water("Oja", "1-2 m", (540, 820), (540, 980)),
            _water("Jõgi", "4-6 m", (1700, 700), (1700, 1300)),
            _water("Kraav", "4-6 m", (1470, 275), (1700, 275)),
            _water("Oja", "1-2 m", (2595, 100), (2595, 700)),
            _water("Jõgi", "Telg", (-390, 600), (-390, 900)),  # the middle of a river that is drawn as an area
        ],
        "rivers": [(box(-400, 600, -380, 900), {"nimetus": "Lai jõgi"})],
        "culverts": [(LineString([(1300, 898), (1300, 902)]), {})],
        "structures": [
            _kind(LineString([(1000, 497), (1000, 503)]), "Sõidutakistus"),
            _kind(LineString([(535, 900), (545, 900)]), "Purre"),
        ],
        "shore": [
            _kind(LineString([(0, 1700), (1000, 1700)]), "Selge"),
            _kind(LineString([(1000, 1700), (2000, 1700)]), "Ebamäärane"),  # reeds
            _kind(LineString(sea.coords), "Selge"),
        ],
        "open": [_kind(box(0, 1640, 400, 1700), "Liivane ala")],
        "power": [
            (LineString([(1800, 150), (1800, 700)]), {"nimipinge": 10}),
            (LineString([(2320, 600), (2320, 1200)]), {"nimipinge": 10}),  # through the fen
        ],
        "bans": [(box(1500, 1000, 1640, 1200), {"id": 7, "tyyp": "x", "aeg": "01.02-31.08 keeld", "tapsustus": ""})],
        "zones-managed": [(box(1500, 1000, 1640, 1200), {"id": 7, "nimi": "Lahemaa RP, Hara soo skv."})],
        "parcels": [
            (box(-900, -900, 500, 2900), {"omvorm": "Eraomand", "tunnus": "1"}),
            (box(500, -900, 1200, 2900), {"omvorm": "Riigiomand", "tunnus": "2"}),
            (box(1200, -900, 2900, 2900), {"omvorm": "Munitsipaalomand", "tunnus": "3"}),
        ],
        "places": [
            _place("Suurkivi ehk Vahakivi", "kivi", Point(1010, 700)),
            _place("Suur rada", "RMK matkarada", LineString([(150, 1400), (150, 1200), (250, 1200)])),
            _place("Lühike rada", "RMK matkarada", LineString([(900, 440), (900, 500), (940, 500), (940, 560)])),
            _place("Koht", "bussipeatus", Point(95, 890)),
            _place("Koht", "bussipeatus", Point(105, 910)),  # on the other side of the road
        ],
        "nature": [(Point(1012, 704), {"tyyp": "Rändrahn, kivi", "nimi": "Suurkivi"})],  # the same boulder
        "monuments": [(box(x, 1600, x + 9, 1609), {"nimi": "Kivikalme"}) for x in (700, 730, 760, 1400)],
        "zones-strict": [(box(1900, 1000, 1910, 1010), {"id": 8, "nimi": "Lahemaa RP, Esku loodusres."})],
        "zones-wild": [(box(1900, 1100, 1910, 1110), {"id": 9, "nimi": "Lahemaa RP, Älvi skv."})],
        **{f"names-{name}": [(Point(1900, 1300), _name("x", "Kaugemaa"))] for name in park.NAMES},
        "names-maastiku_yksikelement": [(Point(1010, 900), _name("kaitstav", "Suurkivi"))],  # it again, 200 m away
        "names-ehitised": [
            (Point(1300, 1250), _name("hoone", "Kabel") | dict(zip(OTHER, ("Palvemaja", "Kabelimägi"))))
        ],
        "names-asustusyksused": [
            (box(0, 0, 1000, 1900), _name("küla", "metsaküla", "harju maakond, kuusalu vald, metsaküla")),
            (box(1000, 0, 2000, 1900), _name("küla", "rannaküla", "lääne-viru maakond, haljala vald, rannaküla")),
        ],
    }


OTHER = "mitteametlik_esinimi", "mitteametlik_muunimi"


def _name(kind, name, address=""):
    return {"nimeobjekt_liik": kind, "ametlik_nimi": name, "esindusaadress": address}


def _place(name, kind, shape):
    return shape, {"nimi": name, "tyypnimi": kind, "grupp": "", "ay": None}


# Ways of OpenStreetMap: tags and points.
OSM = [
    ({"highway": "track"}, [(100, 902), (1000, 902)]),
    ({"highway": "track", "surface": "gravel"}, [(1000, 902), (1180, 902)]),
    ({"highway": "track", "tracktype": "grade2"}, [(100, 1500), (250, 1500)]),
    ({"highway": "track", "surface": "gravel"}, [(300, 1500), (500, 1500)]),  # the owner knows better
    ({"highway": "path"}, [(1000, 1450), (850, 1450)]),
    ({"highway": "path"}, [(310, 1330), (470, 1330)]),  # over the field
    ({"highway": "path", "bridge": "yes"}, [(1665, 1250), (1755, 1250)]),
]
WALKS = [
    ("2025-07-09", [(1665, 1001), (1755, 1001)]),
    ("2024-05-04", [(1250, 1300), (1250, 1500), (1400, 1500), (1430, 1118)]),  # it ends 18 m before a path
]


def _write(folder, layers):
    """The land as the files that a download leaves."""
    (folder / "layers").mkdir(parents=True, exist_ok=True)
    moved = lambda shape: json.loads(shapely.to_geojson(shapely.transform(shape, lambda c: c + (X, Y))))  # noqa: E731
    for name in park.LAYERS:
        found = [{"type": "Feature", "geometry": moved(s), "properties": p} for s, p in layers.get(name, ())]
        (folder / "layers" / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": found}))
    index = {n: {"layer": v[0], "count": 1, "date": dt.date.today().isoformat()} for n, v in park.LAYERS.items()}
    (folder / "layers" / "index.json").write_text(json.dumps(index))
    lat_lon = lambda points: np.array(coords.lat_lon(*(np.array(points, dtype=float) + (X, Y)).T)).T.tolist()  # noqa: E731
    ways = [{"tags": tags, "geometry": [{"lat": a, "lon": b} for a, b in lat_lon(points)]} for tags, points in OSM]
    (folder / "layers" / "osm.json").write_text(json.dumps({"elements": ways}))
    row, column = np.mgrid[0:390, 0:400]
    x, y = (
        10 * column - 995,
        2895 - 10 * row,
    )  # low land with a ridge of 3 m; in the far south a steep slope and a terrace
    ground = 1.5 + 3 * np.exp(-(((y - 245) / 25) ** 2)) * ((x > 200) & (x < 950))
    ground += 0.5 * np.clip(-400 - y, 0, 100) + 5 / (1 + np.exp((y + 750) / 10))
    for row, west, east in ((1385, 2250, 2650), (-205, 200, 600)):  # two low ones, in the raised bog and in the forest
        ground += 0.8 * np.exp(-(((y - row) / 20) ** 2)) * ((x > west) & (x < east))
    # The rivers lie 1 m deep, but the northern half of a stream no lower than its banks.
    for middle, wide, south, end in ((1700, 8, 690, 1310), (-390, 12, 590, 910), (2595, 4, 90, 400)):
        ground -= (np.abs(x - middle) < wide) & (y > south) & (y < end)
    np.savez_compressed(
        folder / "layers" / "heights.npz", grid=np.round(10 * ground).astype(np.int16), west=X - 1000, north=Y + 2900
    )
    trees = np.full((2000, 2000), 7, dtype=np.uint8)  # all of one height, but for an open strip on the earth road
    trees[2000 - 903 : 2000 - 897, 100:1900] = 0
    picture = Image.fromarray(trees, mode="P")
    picture.putpalette([v for colour in witness.COLOURS for v in colour])
    (folder / "trees").mkdir(exist_ok=True)
    picture.save(folder / "trees" / f"{X}_{Y}.png")
    walks = [
        {"properties": {"date": day}, "geometry": {"coordinates": [[b, a] for a, b in lat_lon(p)]}} for day, p in WALKS
    ]
    (folder / "tracks.geojson").write_text(json.dumps({"features": walks}))
    links = [LineString([(1000, y), (1000 + long, y)]) for y, long in ((1550, 100), (1210, 60))]  # one through a yard
    (folder / "links").mkdir(exist_ok=True)
    kept = {"features": [{"geometry": moved(line)} for line in links]}
    (folder / "links" / "kept.geojson").write_text(json.dumps(kept))
    (folder / "owner.json").write_text(json.dumps({"earth": [{"line": lat_lon([(270, 1500), (510, 1500)])}]}))


class _Built:
    """A park, and questions about its network by places on the drawing."""

    def __init__(self, folder):
        self.park = park.build()
        self.net, self.folder = self.park.network, folder

    def at(self, x, y, kind=None) -> int:
        """The way at this place (of a kind, if two run there)."""
        net = self.net
        some = net.index.query(Point(X + x, Y + y), predicate="dwithin", distance=1)
        some = [e for e in some if kind in (None, KINDS[net.way[e]])]
        assert some, f"no {kind or 'way'} at {x}, {y}"
        return int(some[0])

    def kind(self, x, y) -> set[str]:
        return {str(KINDS[self.net.way[e]]) for e in self.net.index.query(Point(X + x, Y + y), "dwithin", 1)}

    def meets(self, x, y) -> list[str]:
        """The kinds of the ways that end at this place, together; without the links over land that has none."""
        near = np.flatnonzero(np.hypot(*(self.net.nodes - (X + x, Y + y)).T) < 0.7)
        assert len(near) <= 1, "two nodes in one place"
        some = [str(KINDS[self.net.way[e]]) for e in np.flatnonzero(np.isin(self.net.ends, near).any(1))]
        return sorted(k for k in some if k != "no path")

    def km(self, kind, x0=-999, y0=-999, x1=2999, y1=2999) -> float:
        """Metres of ways of a kind in a part of the drawing."""
        some = self.net.lines[self.net.way == park.WAY_NAMES.index(kind)]
        return float(shapely.length(shapely.intersection(some, box(X + x0, Y + y0, X + x1, Y + y1))).sum())


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("land")
    _write(folder, _land())
    with pytest.MonkeyPatch.context() as m:
        m.setattr(park, "DATA", folder)
        m.setattr(park, "OWNER", folder / "owner.json")
        m.setitem(park._state, "heights", None)
        yield _Built(folder)


def test_what_the_official_map_calls_a_road():
    """Each kind and surface that the layer has in the park. What counts as earth by mistake goes into the good half
    of a loop."""
    for kind, surface, way in (
        ("Põhimaantee", "Püsikate", "main road"),
        ("Tugimaantee", "Püsikate", "main road"),
        ("Ramp või ühendustee", "Püsikate", "main road"),
        ("Kõrvalmaantee", "Püsikate", "public road"),
        ("Muu tee", "Püsikate", "paved road"),
        ("Tänav", "Kivikate", "paved road"),
        ("Kergliiklustee", "Kivikate", "paved path"),
        ("Rada", "Püsikate", "paved path"),
        ("Rada", "Kruuskate", "gravel path"),
        ("Muu tee", "Kruuskate", "gravel road"),
        ("Tänav", "Kruuskate", "gravel road"),
        ("Muu tee", "Pinnas", "earth road"),
        ("Rada", "Pinnas", "path"),
        ("Rada", "Puit", "path"),  # duckboards
    ):
        assert park._way({"tyyp_tekst": kind, "teekate_tekst": surface}) == way, (kind, surface)
    assert set(KINDS[park.SOFT]) == {"path", "earth road", "own track", "forest ride", *park.WILD}
    assert set(KINDS[park.MAJOR]) == {"public road", "main road"}
    assert set(KINDS[park.ROADS]) == {"public road", "main road", "gravel road", "paved road"}, "where a car drives"


def test_ways_meet_where_they_meet_on_the_ground(made):
    """And nowhere else. A loop crosses a gravel road instead of walking along it, a clearing goes on after a gap and
    on to the road at its end, and nobody is led from a bridge down to the road under it."""
    assert made.meets(600, 500) == ["forest ride"] * 2 + ["gravel road"] * 2, "a clearing over a road"
    assert made.meets(400, 500) == ["forest ride", "gravel road", "gravel road"], "it ends 20 m before the road"
    assert made.meets(400, 900) == ["earth road", "earth road", "forest ride"]
    assert made.meets(1000, 900) == ["earth road", "earth road", "path", "path"]
    assert made.meets(1000, 500) == ["gravel road", "gravel road", "path"], "though it ends 40 cm beside"
    assert made.meets(200, 900) == ["earth road", "earth road", "path"], "though it stops 6 m before the road"
    assert made.meets(1000, 1450) == ["path"] * 3, "a path that only OpenStreetMap has"
    assert made.meets(360, 1360) == ["forest ride"] * 2 + ["path"] * 2
    assert len(made.meets(1850, 900)) < 3, "over a bridge"
    net, short, long = made.net, made.at(700, 1220), made.at(800, 1265)
    assert net.linked[short] and not net.broken[short], "40 m: a road or a power line lies between"
    assert net.linked[long] and net.broken[long], "130 m: that one is told"
    assert not net.linked[made.at(700, 1100)] and not net.broken[made.at(800, 1100)]
    assert net.length.max() <= 100.01
    assert made.km("main road") == pytest.approx(3000, abs=1), "a road that leads out of the data is cut at its edge"
    assert net.island[made.at(1530, 1850)] and net.island[made.at(1500, 1850)] and not net.island[made.at(700, 1700)]


def test_roads_for_a_car_and_the_major_ones(made):
    """A car comes from a state road as far as the barrier. What ends at a state road is no way for a loop, and how
    far it is to the asphalt is measured along the ways."""
    net, here = made.net, made.park
    car = lambda x, y: here.drive[net.ends[made.at(x, y)]].tolist()  # noqa: E731
    assert car(300, 500) == [True, True] and car(1300, 500) == [False, False] and sorted(car(400, 510)) == [False, True]
    assert car(290, 1550) == [False, False], "through a yard, on a road without a number"
    quiet = [bool(here.quiet[made.at(x, y)]) for x, y in ((150, 500), (350, 500), (100, 700), (300, 1500))]
    assert quiet == [False, True, False, True]
    assert sorted(here.asphalt[net.ends[made.at(150, 500)]].tolist()) == [0, 100]
    assert np.isinf(here.asphalt[net.ends[made.at(800, 900)]]).all(), "further than 300 m"
    assert [bool(here.within[made.at(x, y)]) for x, y in ((700, 1100), (-390, 750))] == [True, False], "of the park"


def test_yards_and_fields(made):
    """From the drawing: up to 75 m from a yard no clearing and no land without a path, but the paths and roads that
    are there; over a field only a path of the official map."""
    net, yards = made.net, shapely.union_all([yard for yard, _ in _land()["yards"]])
    gap = shapely.distance(net.lines, shapely.transform(yards, lambda c: c + (X, Y)))
    wild = np.isin(KINDS[net.way], [w for w in park.WILD if w not in ("beach", "shore")])
    assert gap[wild].min() > 74, "nor a link that the owner keeps, if a yard has come between"
    ride = KINDS[net.way] == "forest ride"
    assert (net.behind == (ride & (gap < 75))).all() and net.behind.sum() >= 2
    assert net.needed[made.at(1000, 1230)] and not net.needed[made.at(1000, 1000)], "there a loop may take some gravel"
    farm, numbered = made.at(1420, 900), made.at(1520, 500)
    assert round(net.yard[farm]) == round(net.yard[numbered]) == 40 and not net.open[farm] and net.open[numbered]
    over, meadow = made.at(400, 1360), made.at(-700, 1200)
    assert net.official[over] and net.good[over] and net.forest[over] == 1, "1.4 hectares are an opening in the forest"
    assert not net.good[meadow] and net.forest[meadow] == 0, "16 hectares are none"
    for x, y, what in ((360, 1330, "a clearing"), (400, 1330, "a path that only OpenStreetMap has")):
        e = made.at(x, y)
        assert net.field[e] > 0.3 and not net.good[e] and not net.official[e], what
    assert not net.official[made.at(700, 1100)] and net.good[made.at(700, 1100)]


def test_water_and_bridges(made):
    """What a walker meets: a ditch without a bridge, a culvert, a footbridge, a pipe, a river, a bridge that only
    OpenStreetMap has, a pond, a quagmire."""
    net = made.net
    widths = {
        (1200, 900): 2,  # a ditch of 2 to 4 m
        (1300, 900): 0,  # with a culvert
        (540, 900): 0,  # a stream with a footbridge
        (1600, 900): 0,  # in a pipe
        (1700, 900): 8,  # the river
        (1700, 1250): 0,  # a bridge
        (1700, 1000): 8,  # also where the owner has got over: that may have been at low water
        (1130, 1330): 8,  # through a pond
        (1110, 1345): 8,  # though the official map has a path there
        (730, 630): 8,  # through a quagmire
        (-390, 750): 8,  # over the broad river
        (-396, 650): 8,  # along in it, and not over the line in its middle
    }
    for (x, y), width in widths.items():
        assert net.ford[[made.at(x, y)]].tolist() == [width], (x, y)
    ditch = made.at(1200, 900)
    begins = shapely.get_coordinates(net.lines[ditch])[0, 0] - X
    assert net.fords[ditch] == pytest.approx((1200 - begins,)) and net.fords[made.at(1300, 900)] == ()
    line = LineString([(X + 650, Y + 630), (X + 850, Y + 630), (X + 1090, Y + 1330), (X + 1200, Y + 1330)])
    assert [name for _, _, name in made.park.water.along(line)] == ["a quagmire", "Tiik"], "what the check looks at"
    assert [v for v in made.park.streams.values if v[1] >= park.WADE] == [("river", 4), ("ditch", 4), ("river", 8)]


@pytest.fixture
def draw(monkeypatch, tmp_path):
    """Another land like it, with some things more."""
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "OWNER", tmp_path / "owner.json")
    monkeypatch.setitem(park._state, "heights", None)

    def one(land):
        _write(tmp_path, land)
        return _Built(tmp_path)

    return one


def test_a_path_that_nearly_reaches_the_road_leads_on_to_it(draw):
    """Whether it stops 20 cm before it or 6 m. Until 2026-12-25 two points 60 to 70 cm apart were not one, and nothing joined them."""
    land, gaps = _land(), {300 + 20 * k: gap for k, gap in enumerate((0.2, 0.55, 0.62, 0.65, 0.69, 0.75, 1.2, 6))}
    land["roads"] += [_road("Rada", "Pinnas", (x, 900 - gap), (x, 700)) for x, gap in gaps.items()]
    net = (made := draw(land)).net
    (a, b), n = net.ends.T, len(net.nodes)
    part = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]
    road = part[a[made.at(500, 900)]]
    assert [gap for x, gap in gaps.items() if part[a[made.at(x, 800, "path")]] != road] == []


def test_a_road_that_only_touches_the_edge_leaves_nothing(draw):
    """The service sends all that is up to 1000 m from the park. Here the round corners of that area are made of straight sides, so a road
    that comes less than a metre inside may lie beyond them. Until 2026-12-27 an empty line was left of it. All ways after it then
    went by the number of the one before them, and a clearing that stops 6 m before the next one was not led on."""
    land, middle = _land(), np.pi / 64  # of the first of the 16 sides of a corner
    land["rides"].append((LineString([(606, 1100), (694, 1100)]), {}))
    as_before = draw(land)
    road = _road("Muu tee", "Pinnas", *((2000 + r * np.cos(middle), 1900 + r * np.sin(middle)) for r in (999.5, 1200)))
    near, area = road[0].distance(land["outline"][0][0]), land["outline"][0][0].buffer(park.MARGIN)
    assert near < park.MARGIN and not road[0].intersects(area)
    land["roads"].append(road)
    made = draw(land)
    for x in (600, 700):
        assert as_before.meets(x, 1100) == made.meets(x, 1100) == ["forest ride"] * 3
    assert shapely.to_wkb(made.net.lines).tolist() == shapely.to_wkb(as_before.net.lines).tolist()


def test_water_that_the_map_says_little_of(draw):
    """A stream of a width that is not known counts as broad; and a ditch that is crossed on the same piece of a way does not make a river
    a ditch."""
    for x, south, north in itertools.product((1691, 1709), (750, 890), (930, 1170)):
        land = _land()
        land["streams"].append(_water("Kraav", "1-2 m", (x, south), (x, north)))
        land["streams"].append(_water("Oja", "teadmata", (1500, 850), (1500, 950)))
        made = draw(land)
        there = [made.net.index.query(Point(X + at, Y + 900), "dwithin", 1) for at in (1700, 1500)]
        assert {int(v) for some in there for v in made.net.ford[some]} == {8}, (x, south, north)


def test_a_bridge_over_a_ditch_is_none_over_the_river_beside_it(draw):
    """The ditch runs 10 m beside the river, with a culvert under the earth road, and into it. No map has a bridge over the river."""
    land = _land()
    land["streams"].append(_water("Kraav", "1-2 m", (1690, 750), (1690, 930), (1700, 940)))
    land["culverts"] += [(LineString([(1690, 898), (1690, 902)]), {}), (LineString([(-404, 748), (-404, 752)]), {})]
    made = draw(land)
    over = [made.at(1700, 900), made.at(-390, 750)]
    assert made.net.ford[over].tolist() == [8, 8] and not routes.graph(made.park, 0, "search").use[over].any()
    line = LineString([(X + 1660, Y + 900), (X + 1740, Y + 900)])
    crossed, open_streams = checks._streams(made.park, line)
    assert crossed == 2 and [words for _, words, _ in open_streams] == ["river, 4-6 m wide"]
    broad = LineString([(X - 450, Y + 750), (X - 330, Y + 750)])
    assert "Lai jõgi" in checks._in_water(made.park, broad, [])[0][1], (
        "nor is a culvert 4 m beside the broad river a way over that"
    )


def test_closed_zones(made):
    """The zone has the name of the rules, its season, and the path that leads through it."""
    (zone,) = made.park.zones
    assert zone.name == "Lahemaa RP, Hara soo skv." and zone.season == "1 Feb to 31 Aug"
    inside = shapely.length(shapely.intersection(made.net.lines, zone.shape)) > 1.5
    assert (made.net.zones == inside).all() and inside.sum() >= 2
    owners = [made.net.private[made.at(x, y)] for x, y in ((400, 700), (700, 1100), (1500, 900))]
    assert owners == [1, 0, 0], "private land, that of the state, and that of a town"


def test_land_without_a_path_is_there(made):
    """As much of each kind as was drawn: the loops keep every rule without it, but the owner is offered less."""
    drawn = {
        "beach": 415,  # the sand, and 15 m
        "shore": 585 + 500,  # up to the reeds, and round the island
        "ditch bank": 400,
        "river bank": 2 * 600,
        "power line": 330 + 50,  # up to 75 m from a yard, and from there on
        "ridge": 550,  # the rest of it has a path
    }
    for kind, metres in drawn.items():
        assert made.km(kind, x0=0, y0=0, x1=2100) == pytest.approx(metres, rel=0.1), kind
    assert made.km("ridge", y1=0) == pytest.approx(2 * 661 + 2000, rel=0.05), (
        "the edge of the terrace, up to 1 km from the park"
    )
    crest = shapely.get_coordinates(made.net.lines[KINDS[made.net.way] == "ridge"]) - (X, Y)
    x, y = max(crest[(crest[:, 1] > 0) & (crest[:, 0] < 2100)], key=lambda point: point[0])
    assert x > 930 and "no path" in made.kind((x + 1010) / 2, y), "from its end straight on to the next path"
    assert made.km("shore", 1010, 1650, 1990, 1750) == 0, "in the reeds"
    assert made.km("no path", 1250, 260, 1450, 290) == pytest.approx(30, abs=10), "one link, from path to path"
    assert made.km("no path", 1470, 270, 1700, 280) == 0, "not over a broad ditch"
    links = made.net.lines[KINDS[made.net.way] == "no path"]
    (_, low), (_, high) = (shapely.get_coordinates(shapely.get_point(links, k)).T - [[X], [Y]] for k in (0, -1))
    up = (np.minimum(low, high) > -500) & (np.maximum(low, high) < -400)  # there the ground rises by 50 % to the south
    assert up.any() and (0.5 * np.abs(high - low) / shapely.length(links))[up].max() < 0.36, "aslant, not straight up"
    assert made.km("no path", 1001, 1540, 1100, 1560) == pytest.approx(99, abs=2), "a link that the owner keeps"


def test_a_swampy_bank_is_no_way(made):
    """It ends where it lies no higher than the water, and no straight link leads on along the swamp to the next path. One leads on from its
    dry end."""
    banks = [made.km("river bank", 2550, a, 2650, b) for a, b in ((90, 400), (420, 710))]
    assert banks == [pytest.approx(300, abs=25), 0]
    assert made.km("no path", 2550, 2, 2650, 98) > 80 and made.km("no path", 2594, 405, 2612, 518) <= park.ACROSS


def test_through_a_fen_only_on_a_road_or_path(made):
    """And over a raised bog on whatever is there. A clearing may touch a fen, and what ends at one leads on from there."""
    net, fen = made.net, shapely.transform(box(2300, 850, 2345, 1050), lambda c: c + (X, Y))
    of = lambda *place: (bool(net.soaked[e := made.at(*place)]), bool(net.good[e]))  # noqa: E731
    assert of(2320, 900, "path") == (False, True) and of(2320, 1000, "forest ride") == (True, False)
    assert of(2382, 1100, "forest ride") == (False, True), "over 4 m of one"
    assert of(2350, 1300, "forest ride") == (False, True), "over a raised bog"
    wild = np.isin(KINDS[net.way], park.WILD)
    assert shapely.length(shapely.intersection(net.lines[wild], fen)).max() <= park.FEN, "nor on land without a path"
    strips = [made.km("power line", y0=a, x0=2310, y1=b, x1=2330) for a, b in ((590, 855), (855, 1045), (1045, 1210))]
    assert strips == pytest.approx([252, 0, 152], abs=6), "up to the fen, and from there on"
    assert "no path" in made.kind(2310, 841), "and from its edge to the next path"
    assert net.fen[made.at(2320, 900, "path")] > 40, "both kinds of wet ground together"
    kinds = [(kind, round(shape.area)) for kind, shape in zip(made.park.wetlands.values, made.park.wetlands.shapes)]
    assert ("raised bog (raba)", 125_000) in kinds and ("wet ground (soovik)", 1000) in kinds, (
        "a bog is one, whatever grows on it"
    )


def test_a_low_ridge_is_a_way_in_a_bog_only(made):
    assert made.km("ridge", 2200, 1340, 2700, 1420) == pytest.approx(400, abs=40)
    assert made.km("ridge", 100, -260, 700, -140) == 0
    assert made.net.high[made.at(2450, 1385, "ridge")] == 1


def test_hard_ground(made):
    """What OpenStreetMap calls gravel is gravel, unless the owner knows better; where it has only a grade, the
    official map decides. A trail that follows a gravel road for a while is that road."""
    net = made.net
    said = {
        (1100, 900): (1, 0, False),  # gravel
        (800, 900): (0, 0, True),
        (170, 1500): (0, 1, True),  # perhaps gravel, says the check
        (450, 1500): (0, 0, True),  # gravel, but the owner has been there
    }
    for (x, y), (hard, graded, good) in said.items():
        e = made.at(x, y)
        assert (round(net.hard[e]), round(net.graded[e]), bool(net.good[e])) == (hard, graded, good), (x, y)
    assert net.gravelled[made.at(1100, 900)] and net.surfaced[made.at(1100, 900)]
    assert made.kind(920, 500) == {"gravel road"} and made.kind(900, 470) == {"path"}


def test_the_second_source_is_asked(made):
    """OpenStreetMap, the trees and the marked trails, each for the way where it is."""
    net = made.net
    assert net.known[made.at(800, 900)] == 1 and net.known[made.at(1500, 900)] == 0
    assert net.gap[made.at(800, 900)] > 0.9 and net.gap[made.at(700, 1100)] == 0
    assert net.alone[made.at(900, 1450)] and not net.alone[made.at(800, 900)]
    assert net.marked[made.at(150, 1300)] == 1 and net.marked[made.at(700, 1100)] == 0
    sure = [int(net.sure[made.at(x, y)]) for x, y in ((800, 900), (1500, 900), (900, 1450), (700, 1100), (150, 1300))]
    assert sure == [2, 1, 0, 0, 2], "two maps, one and a gap, only OpenStreetMap, one map, a marked trail"
    assert net.sure[made.at(800, 1265)] == 0, "nothing shows the way where a clearing is broken off"


def test_the_owners_walks_in_the_network(made):
    """Where no map has a way there is one, with its day; a path that they walked keeps its kind; nothing else is
    walked."""
    net = made.net
    new, path = made.at(1250, 1400), made.at(1680, 1000)
    assert KINDS[net.way[new]] == "own track" and net.own[new] and net.walked[new] == "2024-05-04"
    assert KINDS[net.way[path]] == "path" and not net.own[path] and net.walked[path] == "2025-07-09"
    assert set(net.walked[[made.at(*p) for p in ((1000, 700), (1700, 1250), (1500, 900))]]) == {""}
    assert made.km("own track") == pytest.approx(733, abs=5) and made.park.walks.values == [day for day, _ in WALKS]
    assert made.kind(1430, 1109) == {"no path"}, "the last metres to the next path nobody walked"
    assert net.sure[new] == net.sure[path] == 2


def test_places_and_their_villages(made):
    """The registers overlap: one boulder is one place, but two stops of one name are two. Each place knows its
    village and its other names."""
    some = [(p.name, p.aka, p.what, p.village) for p in made.park.places if p.kind != "village"]
    assert some == [
        ("Suurkivi", "Vahakivi", "boulder", "Rannaküla"),
        ("Suur rada", "", "marked trail, 0.3 km here", "Metsaküla"),
        ("Lühike rada", "", "marked trail, 0.2 km here", "Metsaküla"),
        ("Koht", "", "bus stop", "Metsaküla"),
        ("Koht", "", "bus stop", "Metsaküla"),
        ("Kivikalme (3)", "", "ancient stone graves", "Metsaküla"),
        ("Kivikalme", "", "ancient stone graves", "Rannaküla"),
        ("Kabel", "Palvemaja, Kabelimägi", "church or chapel", "Rannaküla"),
    ]
    assert made.net.sights[made.at(1000, 650)] == (0,) and made.net.sights[made.at(1000, 1000)] == (), "up to 80 m away"
    counties = park.units()
    assert set(counties) == {"Harju maakond", "Kuusalu vald", "Lääne-Viru maakond", "Haljala vald"}
    assert counties["Harju maakond"].contains(Point(X + 500, Y + 900)) and counties["Haljala vald"].area == 1900 * 1000


def test_what_the_ways_cost(made):
    """Every kind of ground has a price for each metre: 1 for a path, 1.1 for an earth road, 1.35 for a
    clearing, 1.6 to 2 for ridges, shores and banks, 3 to 40 for gravel, asphalt and land without a path."""
    net = made.net
    price = lambda x, y, kind=None: float(net.cost[e := made.at(x, y, kind)] / net.length[e])  # noqa: E731
    for (x, y, kind), metre in {
        (1000, 750, "path"): 1,
        (800, 900, "earth road"): 1.1,
        (1250, 1400, "own track"): 1.2,
        (400, 700, "forest ride"): 1.35,
        (300, 500, "gravel road"): 4.5,
        (100, 700, "public road"): 10,
        (300, 100, "main road"): 40,
        (200, 1700, "beach"): 1.2,
        (700, 1700, "shore"): 1.6,
        (1800, 300, "power line"): 1.8,
        (1100, 900, "earth road"): 1.1 * 4.5,  # hard, says OpenStreetMap
        (1580, 1400, "path"): 1.5,  # through a bog
        (-700, 1200, "path"): 1.5,  # outside the forest
        (650, 245, "path"): 0.7,  # on a ridge
    }.items():
        assert price(x, y, kind) == pytest.approx(metre, rel=0.01), kind
    more = lambda x, y, metre: float(net.cost[e := made.at(x, y)] - metre * net.length[e])  # noqa: E731
    assert more(1420, 900, 1.1) == pytest.approx(80) and more(1520, 500, 4.5) == pytest.approx(8), "through a yard"
    assert more(1200, 900, 1.1) == pytest.approx(300), "over a ditch with no bridge"


def test_another_network_needs_another_number(made):
    """The saved park is built again only when FORMAT is raised. If that is forgotten, the tools and the tests on the
    park go on with the old network, and what the change does comes out a week later, with the next renewal. If these
    numbers are meant to change: raise FORMAT, then write the new ones down. They are metres of ways, each times what
    is known of it, and counts."""
    net, kinds = made.net, {k: made.km(k) for k in park.WAYS}
    known = {
        k: v for k, v in vars(net).items() if isinstance(v, np.ndarray) and len(v) == len(net.lines) and v.ndim == 1
    }
    of = {
        k: float(np.nansum(net.length * ((v != "") if v.dtype.kind == "U" else v)))
        for k, v in known.items()
        if v.dtype != object
    }
    counts = {k: len(v.values) for k, v in vars(made.park).items() if isinstance(v, park.Shapes)}
    counts |= {"nodes": len(net.nodes), "fords": sum(map(len, net.fords)), "sights": sum(map(len, net.sights))}
    found = {k: round(v) for k, v in (kinds | of | counts).items()}
    other = {k: (NUMBERS.get(k), v) for k, v in found.items() if NUMBERS.get(k) != v}
    assert not other or park.FORMAT != NUMBERS["FORMAT"], (
        f"another network under the same number (before, now): {other}"
    )
    assert found | {"FORMAT": park.FORMAT} == NUMBERS, "if that is meant, write the new numbers down"


NUMBERS = {
    "FORMAT": 38,
    "path": 5730,
    "earth road": 2510,
    "own track": 733,
    "forest ride": 3880,
    "gravel path": 0,
    "gravel road": 2000,
    "paved path": 0,
    "paved road": 0,
    "public road": 1500,
    "main road": 2999,
    "beach": 415,
    "shore": 1085,
    "ditch bank": 400,
    "river bank": 2177,
    "ridge": 4194,
    "power line": 785,
    "no path": 8163,
    "way": 314902,
    "open": 36273,
    "behind": 300,
    "needed": 2869,
    "yard": 11952,
    "numbered": 6300,
    "zones": 363,
    "marked": 644,
    "private": 9844,
    "wet": 1295,
    "fen": 9802,
    "bare": 461,
    "field": 335,
    "forest": 35762,
    "ford": 5448,
    "known": 1865,
    "hard": 195,
    "gap": 1752,
    "alone": 310,
    "official": 14010,
    "linked": 170,
    "graded": 160,
    "grade": 260,
    "broken": 130,
    "walked": 833,
    "own": 733,
    "high": 4394,
    "island": 610,
    "length": 3238844,
    "gravelled": 195,
    "surfaced": 6695,
    "good": 29197,
    "soaked": 100,
    "sure": 23773,
    "loud": 6303,
    "cost": 19437389,
    "parcels": 3,
    "yards": 6,
    "wetlands": 6,
    "streams": 7,
    "crossings": 3,
    "barriers": 1,
    "water": 3,
    "fields": 1,
    "walks": 2,
    "nodes": 412,
    "fords": 4,
    "sights": 9,
}


# --------------------------------------------------------------------------------------------------------- the download


@pytest.fixture
def empty(monkeypatch, tmp_path):
    """A data folder with nothing in it."""
    monkeypatch.setattr(park, "DATA", tmp_path)
    monkeypatch.setattr(park, "OWNER", tmp_path / "owner.json")
    monkeypatch.setitem(park._state, "heights", None)
    monkeypatch.setitem(park._state, "stamp", None)
    return tmp_path


def _services(monkeypatch, layers, lost=()):
    """Map services that answer with a drawn land, and what they were asked. Those in `lost` do not answer."""
    asked, drawn, answers = [], {}, _drawn(layers)
    for name, (layer, geometry, _) in park.LAYERS.items():
        monkeypatch.setitem(park.LAYERS, name, (layer, geometry, 0))  # the real ones have more
        drawn[layer] = answers[name]

    def answer(name, *question):
        asked.append((name, *question))
        if name in lost or question[0] in lost:
            raise services.ServiceError(f"{question[0]} does not answer")

    def features(layer, where):
        answer("features", layer, where)
        return drawn[layer]

    def heights(box, step=10):
        answer("heights", box)
        x0, y0, x1, y1 = box
        x, y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y1, y0, -step) - step / 2)
        return ((x - X) / 100 + (y - Y) / 1000).astype(np.float32)

    def osm_ways(ring):
        answer("osm", tuple(ring))
        return answers["osm"]

    def trees(box, size):
        answer("trees", box)
        return answers["trees"]

    for f in (features, heights, osm_ways, trees):
        monkeypatch.setattr(services, f.__name__, f)
    monkeypatch.setattr(witness, "FEWEST_WAYS", 0)
    return asked


def _drawn(layers) -> dict:
    """The answers of the services for a land: features of each layer, OpenStreetMap, a tile of trees."""
    with tempfile.TemporaryDirectory() as made:
        _write(Path(made), layers)
        read = lambda name: (Path(made) / name).read_bytes()  # noqa: E731
        found = {n: json.loads(read(f"layers/{n}.geojson"))["features"] for n in park.LAYERS}
        return found | {"osm": read("layers/osm.json"), "trees": read(f"trees/{X}_{Y}.png")}


def test_what_is_asked_for(monkeypatch, empty):
    """Of each layer the park and 1 km around it, and of three of them only a part: of the clearings those that are
    valid today, not every one that ever was."""
    asked = _services(monkeypatch, _land())
    for name in park.LAYERS:
        park._download(name, 0)
    where = {layer: words for _, layer, words in asked}
    for name, (layer, geometry, _) in park.LAYERS.items():
        near = f"DWITHIN({geometry}, querySingle('eelis:kr_kaitseala','shape','sys_id=784'), 1000, meters)"
        assert where[layer].startswith("sys_id=784" if name == "outline" else near), name
        assert (" AND " in where[layer]) == (name in ("rides", "shore", "open")), name
    assert "kuni > '9000" in where["etak_ajalugu:e_503_siht_j_h"] and "Merekallas" in where["etak:e_204_kaldajoon_j"]


def test_a_layer_that_shrank_is_refused(monkeypatch, empty):
    """These services answer some mistakes with "nothing found" and no error. OpenStreetMap too. The old copy stays."""
    yard = {"id": 1, "geometry": json.loads(shapely.to_geojson(box(X, Y, X + 9, Y + 9))), "properties": {}}
    monkeypatch.setattr(services, "features", lambda *a: [yard] * 1500)
    assert park._download("yards", 1800) == 1500
    before = (empty / "layers" / "yards.geojson").read_bytes()
    with pytest.raises(services.ServiceError, match="only 1500 features, expected at least 1600"):
        park._download("yards", 2000)
    with pytest.raises(services.ServiceError, match="expected at least 8000"):
        park._download("roads", 0)  # nor is a first copy that can't be all
    assert (empty / "layers" / "yards.geojson").read_bytes() == before
    monkeypatch.setattr(services, "osm_ways", lambda ring: json.dumps({"elements": [{}] * 4000}).encode())
    here = box(X, Y, X + 2000, Y + 2000)
    assert witness.fetch_ways(here, 4900)[1] == 4000
    for had in (5100, 0):
        if not had:
            monkeypatch.setattr(services, "osm_ways", lambda ring: b'{"elements": []}')
        with pytest.raises(services.ServiceError, match="OpenStreetMap: only"):
            witness.fetch_ways(here, had)


@pytest.mark.parametrize(
    "name", ["outline", "bans", "roads", "yards", "streams", "rivers", "lakes", "wetlands", "fields"]
)
def test_not_one_shape_may_be_missing(monkeypatch, empty, name):
    """A layer is refused in which a closed zone, a road, a yard, a field or a water comes without its proper shape."""
    lines = name in ("roads", "streams")
    shape = LineString([(X, Y), (X + 90, Y)]) if lines else box(X, Y, X + 90, Y + 90)
    good = {
        "id": 1,
        "geometry": json.loads(shapely.to_geojson(shape)),
        "properties": dict.fromkeys(("id", "tyyp", "aeg", "tapsustus"), ""),
    }
    thin = json.loads(shapely.to_geojson(Point(X, Y) if lines else LineString([(X, Y), (X + 90, Y)])))
    found = [good] * 9000
    monkeypatch.setattr(services, "features", lambda *a: found)
    assert park._download(name, 0) == 9000
    before = (empty / "layers" / f"{name}.geojson").read_bytes()
    for bad in (None, thin):  # a river that comes as a point would be none
        found[5000] = good | {"geometry": bad}
        with pytest.raises(services.ServiceError, match="1 of 9000 features came without a proper shape"):
            park._download(name, 0)
    if name == "bans":  # nor a zone without its season, which nobody would be told about
        found[5000] = good | {"properties": {"id": 1}}
        with pytest.raises(services.ServiceError, match="seasons"):
            park._download(name, 0)
    assert (empty / "layers" / f"{name}.geojson").read_bytes() == before, "the old copy stays"


def test_the_first_download_and_the_next_ones(monkeypatch, empty):
    """From an empty folder to a park that can be used. Then nothing is asked but what failed; after a week all of it
    again, once; and a layer that this version takes from another place."""
    asked = _services(monkeypatch, _land(), lost=("etak:e_302_ou_a", "osm"))
    with pytest.raises(park.NotReady, match="not complete. etak:e_302_ou_a does not answer"):
        park.refresh()
    assert not (empty / "park.pickle").exists(), "no park without the yards"
    built, build = [], park.build
    monkeypatch.setattr(park, "build", lambda: built.append((empty / "layers" / "osm.json").exists()) or build())
    asked = _services(monkeypatch, _land(), lost=("osm",))
    assert list(park.refresh()) == ["osm"] and [a[1] for a in asked if a[0] == "features"] == ["etak:e_302_ou_a"]
    assert [a[0] for a in asked].count("osm") == 1 and built[0] is False, "it can be used before OpenStreetMap answers"
    asked = _services(monkeypatch, _land())
    before = len(built)
    assert park.refresh() == {} and [a[0] for a in asked] == ["osm"] and built[before:] == [True]
    asked.clear()
    assert park.refresh() == {} and asked == [] and len(built) == before + 1, "all of it is there"
    index = empty / "layers" / "index.json"
    week = (dt.date.today() - dt.timedelta(days=7)).isoformat()
    index.write_text(json.dumps({n: v | {"date": week} for n, v in json.loads(index.read_text()).items()}))
    assert park.refresh() == {} and {a[1] for a in asked if a[0] == "features"} == {v[0] for v in park.LAYERS.values()}
    asked.clear()
    assert park.refresh() == {} and asked == [] and set(park.build().dates.values()) == {dt.date.today().isoformat()}
    monkeypatch.setitem(park.LAYERS, "fields", ("another:layer", "shape", 0))
    with pytest.raises(KeyError, match="another:layer"):  # these services do not know it
        park.refresh()
    assert len(asked) == 1


def test_the_requests_know_nothing_of_the_owners_tracks(monkeypatch, empty):
    """ "The tracks stay on this computer." The services are asked the same with them and without them: no tree heights
    for a place where only the owner has been."""
    asked, all_of = _services(monkeypatch, _land()), []
    walk = "2024-05-04", [(2300, 2300), (2700, 2700)]  # within 1 km of the park, in a tile without any other way
    for walks in ([], [walk]):
        for file in (*(empty / "layers").glob("*"), *(empty / "trees").glob("*"), empty / "park.pickle"):
            file.unlink(missing_ok=True)
        found = [
            {"properties": {"date": d}, "geometry": {"coordinates": [_lon_lat(*p) for p in points]}}
            for d, points in walks
        ]
        (empty / "tracks.geojson").write_text(json.dumps({"features": found}))
        park.refresh()
        all_of.append(sorted(map(repr, asked)))
        asked.clear()
    assert all_of[0] == all_of[1] and any("trees" in a for a in all_of[0])


def _lon_lat(x, y) -> list[float]:
    lat, lon = coords.lat_lon(X + x, Y + y)
    return [float(lon), float(lat)]


def test_openstreetmap_fails_and_the_old_copy_stays(monkeypatch, empty):
    """With its date, so that it is asked again; and the failure is told."""
    _services(monkeypatch, _land())
    park.refresh()
    index = json.loads((empty / "layers" / "index.json").read_text())
    index["osm"]["date"] = "2026-01-01"
    (empty / "layers" / "index.json").write_text(json.dumps(index))
    before, asked = (empty / "layers" / "osm.json").read_bytes(), _services(monkeypatch, _land(), lost=("osm",))
    assert park.refresh() == {"osm": f"{asked[0][1]} does not answer"} and len(asked) == 1
    assert (empty / "layers" / "osm.json").read_bytes() == before
    assert json.loads((empty / "layers" / "index.json").read_text())["osm"]["date"] == "2026-01-01"
    _services(monkeypatch, _land())
    assert park.refresh() == {} and park._index()["osm"]["date"] == dt.date.today().isoformat()


def test_heights_lie_where_they_belong(monkeypatch, empty):
    """They come in squares of 10 km, and each is laid into one grid with the north row first."""
    asked = _services(monkeypatch, _land())
    park._download_heights(box(X, Y, X + 14_000, Y + 11_000))
    assert len(asked) == 4
    x, y = np.array([5.0, 9_995, 13_995, 5, 13_995]), np.array([5.0, 5, 5, 10_995, 10_995])
    assert park.heights(X + x, Y + y) == pytest.approx(x / 100 + y / 1000, abs=0.06)
    grid, west, north = park._ground()
    assert (west, north) == (X - 1000, Y + 12_000) and grid[0, 0] == pytest.approx(-9.95 + 11.995, abs=0.06)


def test_a_grid_of_heights_from_another_place_is_refused(monkeypatch):
    """The service moves a box that does not fit its own grid, and says so only in the file."""
    where = SimpleNamespace(size=(100, 50), tag_v2={33922: (0, 0, 0, 600_000, 6_600_500, 0), 33550: (10, 10, 0)})
    monkeypatch.setattr(services, "_image", lambda *a: where)
    with pytest.raises(services.ServiceError, match="got .* from 600000, 6600500"):
        services.heights((600_000, 6_600_010, 601_000, 6_600_510))
    with pytest.raises(services.ServiceError, match="cells"):
        services.heights((600_000, 6_600_000, 602_000, 6_600_500))


def test_a_server_that_does_not_answer(monkeypatch):
    """It is asked once more if the network fails, but not if it refuses; and either way the failure is told."""
    answers, asked = [], []

    def urlopen(request, timeout):
        assert request.get_header("User-agent") == "gis-client/1.0", "nobody outside learns what this is for"
        asked.append(request.full_url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(services.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(services.time, "sleep", lambda s: None)
    refused = urllib.error.HTTPError("x", 400, "", {}, io.BytesIO(b"<ExceptionText>No such layer</ExceptionText>"))
    for some, count, words in (
        ([OSError("lost"), OSError("lost")], 2, "did not answer: lost"),
        ([refused], 1, "HTTP 400: No such layer"),
    ):
        asked.clear()
        answers[:] = some
        with pytest.raises(services.ServiceError, match=words):
            services.get("https://x.y/z", {"a": "b c"})
        assert asked == ["https://x.y/z?a=b+c"] * count
    answers[:] = [OSError("lost"), io.BytesIO(b"here")]
    assert services.get("https://x.y/z", {}) == b"here"
    answers[:] = [io.BytesIO(b'{"elements": []}')]
    services.osm_ways([(59.5, 25.9), (59.51, 25.9), (59.52, 25.8)])
    question = urllib.parse.parse_qs(urllib.parse.urlsplit(asked[-1]).query)["data"][0]
    assert '(poly:"59.5000 25.9000 59.5100 25.9000 59.5200 25.8000")' in question, "latitude first"


def test_tiles_of_tree_heights(monkeypatch, tmp_path):
    """Those that a way touches, also at a corner; none twice; and a picture in other colours is told and not kept."""
    ways = np.array(
        [LineString([(X + 100, Y + 100), (X + 3900, Y + 1990)]), LineString([(X - 10, Y + 500), (X + 50, Y + 500)])]
    )
    wanted = witness.corners(ways)
    assert sorted(wanted) == [(X - 2000, Y), (X, Y), (X + 2000, Y), (X + 2000, Y + 2000)]
    good, asked = _drawn(_land())["trees"], []
    wrong, out = Image.open(io.BytesIO(good)), io.BytesIO()
    wrong.putpalette([v for _ in range(256) for v in (1, 2, 3)])
    wrong.save(out, "PNG")
    monkeypatch.setattr(
        services, "trees", lambda box, size: asked.append(box) or (good if box[0] < X + 2000 else out.getvalue())
    )
    assert "100% of a tile has colours that are not in the key" in witness.fetch_tiles(tmp_path, wanted, park._write)
    assert len(asked) == 4 and witness.missing(tmp_path, wanted) == [(X + 2000, Y), (X + 2000, Y + 2000)]
    witness.fetch_tiles(tmp_path, wanted, park._write)
    assert len(asked) == 6, "only what is not there yet"


# ------------------------------------------------------------------------------------------ one folder, many programs


def test_the_park_renews_itself(monkeypatch, empty):
    """When a layer is a week old, when the second source is missing, or when a build broke off; and at no other
    time."""
    begun, day = [], lambda n: (dt.date.today() - dt.timedelta(days=n)).isoformat()  # noqa: E731
    monkeypatch.setattr(park, "renew", lambda **k: begun.append(k["pause"]))
    monkeypatch.setattr(park, "_behind", lambda: False)
    for age, complete, times in ((0, True, 0), (6, True, 0), (7, True, 1), (0, False, 1)):
        begun.clear()
        monkeypatch.setitem(park._state, "stamp", None)
        park._save(SimpleNamespace(date=day(age), complete=complete))
        park.load()
        assert begun == [park.RETRY_AFTER] * times, (age, complete)
    monkeypatch.setattr(park, "_behind", lambda: True)
    park._save(SimpleNamespace(date=day(0), complete=True))
    park.load()
    assert len(begun) == 2
    old = SimpleNamespace(dates={"roads": day(0), "bans": day(9)})
    assert park.Park.date.fget(old) == day(9), "as old as its oldest layer"


def test_a_server_that_nobody_asks_gives_its_memory_back(monkeypatch, empty):
    """Some time after the last question or renewal, but not while another one is still at work. The next question reads the park again."""
    clock, seen = [], []

    class Timer:
        def __init__(self, seconds, work):
            self.seconds, self.work, self.on = seconds, work, False

        def start(self):
            self.on = True
            clock.append(self)

        def cancel(self):
            self.on = False

    monkeypatch.setattr(park.threading, "Timer", Timer)
    monkeypatch.setattr(park, "_behind", lambda: False)
    for name, value in (("users", 0), ("timer", None), ("park", None), ("thread", None)):
        monkeypatch.setitem(park._state, name, value)
    park._save(SimpleNamespace(date=dt.date.today().isoformat(), complete=True))
    with park.in_use():
        here = park.load()
        with park.in_use():  # another question meanwhile
            assert park._state["users"] == 2
        assert not clock
    (first,) = clock
    assert first.on and first.seconds == park.IDLE == 600
    with park.in_use():
        assert not first.on
        first.work()  # it was just about to go off
        with park.in_use():
            first.work()
        assert park._state["park"] is park.load() is here
        park._state["heights"] = "heights"
    first.work()
    assert park._state["park"] is here, "the ten minutes begin anew with each question"
    clock[-1].work()
    assert park._state["park"] is park._state["heights"] is None
    with pytest.raises(KeyError), park.in_use():
        assert park.load().date == here.date and park._state["park"] is not here
        raise KeyError
    assert len(clock) == 3 and clock[-1].on, "also after a question that failed"
    monkeypatch.setattr(park, "refresh", lambda everything=False: seen.append(park._state["users"]) or {})
    assert park.renew()
    park._state["thread"].join()
    assert seen == [1] and len(clock) == 4, "nor while the map is renewed"


def test_two_that_want_to_renew_the_map_at_once(monkeypatch, empty):
    """Only one begins, and the other one hears that."""
    go, both = threading.Event(), threading.Barrier(2)
    monkeypatch.setattr(park, "refresh", lambda everything=False: go.wait(5) and {})
    monkeypatch.setitem(park._state, "thread", None)
    said = []
    some = [threading.Thread(target=lambda: both.wait() is None or said.append(park.renew())) for _ in "ab"]
    for one in some:
        one.start()
    for one in some:
        one.join()
    assert sorted(said) == [False, True] and park.renewal() is park._state["thread"]
    go.set()
    park._state["thread"].join()
    assert park.renewal() is None


def test_heights_of_a_new_map(empty):
    """They are read again as soon as another file is there: else the slopes of the new network would be those of the old heights."""
    for number, height in enumerate((120, 340)):
        with io.BytesIO() as file:
            np.savez(file, grid=np.full((50, 50), height, np.int16), west=X, north=Y + 500)
            park._write(empty / "layers" / "heights.npz", file.getvalue())
        os.utime(empty / "layers" / "heights.npz", ns=(number, number))
        assert park.heights(np.array([X + 100.0]), np.array([Y + 100.0])) == height / 10


def test_after_a_failure_it_waits_before_it_tries_again(monkeypatch, empty):
    """Six hours: the services block those who ask too often."""
    begun = []
    monkeypatch.setattr(park, "refresh", lambda everything=False: begun.append(1) or {})
    monkeypatch.setitem(park._state, "thread", None)
    monkeypatch.setattr(park, "_behind", lambda: False)
    for hours, times in ((1, 0), (5.9, 0), (6.1, 1)):
        begun.clear()
        park._save(SimpleNamespace(date=dt.date.today().isoformat(), complete=False))
        (empty / "last-attempt").touch()
        os.utime(empty / "last-attempt", (time.time() - 3600 * hours,) * 2)
        park.load()
        if park._state["thread"]:
            park._state["thread"].join()
        assert len(begun) == times, hours


def test_layers_of_an_older_version_do_not_count(empty):
    """Nothing renews them, so the park would look old for ever and be downloaded again every six hours."""
    park._write(
        empty / "layers" / "index.json", json.dumps(dict.fromkeys(("sands", "roads", "bans", "osm"), {})).encode()
    )
    for name in ("sands.geojson", "roads.geojson", "osm.json"):
        (empty / "layers" / name).touch()
    assert set(park._index()) == {"roads", "osm"}


@pytest.mark.parametrize("left", [b"", b"no pickle", b"cno_such_module\nThing\n."])
def test_a_saved_park_that_cannot_be_read_is_built_again(monkeypatch, empty, left):
    """An older version may have saved classes that are gone. That is no reason to stop working for ever."""
    for name in (*(f"{n}.geojson" for n in park.LAYERS), "heights.npz"):
        park._write(empty / "layers" / name, b"")
    new = SimpleNamespace(date=dt.date.today().isoformat(), complete=True)
    monkeypatch.setattr(park, "build", lambda: new)
    monkeypatch.setattr(park, "renew", lambda **k: False)
    (empty / "park.pickle").write_bytes(left)
    assert park.load() is new and pickle.loads((empty / "park.pickle").read_bytes())[0] == park.FORMAT


def test_only_one_program_at_a_time_changes_the_data(monkeypatch, empty):
    """Two downloads or imports at once would mix their files."""
    monkeypatch.setattr(park, "_download", lambda *a: pytest.fail("a second one downloads"))
    monkeypatch.setattr(park, "_read", lambda name: ([box(0, 0, 1, 1)], [{}]))
    monkeypatch.setattr(tracks, "collect", lambda *a: pytest.fail("a second one imports"))
    (empty / "park.pickle").touch()
    for change in (park.refresh, lambda: park.take_tracks([])):
        with park._alone(), pytest.raises(park.NotReady, match="Another process"):
            change()


def test_a_file_is_replaced_in_one_step(monkeypatch, empty):
    """If the power fails before the last step, the old file is there, whole."""
    park._write(empty / "x.json", b"old")

    def stop(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(park.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt):
        park._write(empty / "x.json", b"new")
    assert (empty / "x.json").read_bytes() == b"old"


def test_the_power_fails_during_an_import(monkeypatch, empty):
    """Between the new walks and the network made with them: the next use sees it and builds again. Else the walks
    would be in one of the two only, and lost with the next renewal."""
    (empty / "park.pickle").write_bytes(b"old")
    os.utime(empty / "park.pickle", (1, 1))
    monkeypatch.setattr(park, "_read", lambda name: ([box(0, 0, 1, 1)], [{}]))
    monkeypatch.setattr(tracks, "collect", lambda *a: (b"new walks", (1, 1.0)))
    monkeypatch.setattr(park, "build", lambda walks: "new network")
    replace, done = park.os.replace, []

    def fails(a, b):
        if done:
            raise KeyboardInterrupt
        done.append(replace(a, b))

    monkeypatch.setattr(park.os, "replace", fails)
    with pytest.raises(KeyboardInterrupt):
        park.take_tracks([])
    assert (empty / "tracks.geojson").read_bytes() == b"new walks" and park._behind()


# ------------------------------------------------------------------------------------------------------- the tracks


def test_what_is_a_walk(tmp_path):
    """Not 18 km an hour on a bicycle, but 7 on foot. One over midnight belongs to the day on which it began."""
    x, y = X, Y
    rows = []
    for start, speed in (("2024-05-04T09:00:00+00:00", 5.0), ("2024-06-01T20:30:00+00:00", 1.9)):
        begin = dt.datetime.fromisoformat(start)
        some = [(begin + dt.timedelta(seconds=10 * k / speed), coords.lat_lon(x + 10 * k, y)) for k in range(400)]
        rows.append(
            "".join(f'<trkpt lat="{a:.7f}" lon="{b:.7f}"><time>{t.isoformat()}</time></trkpt>' for t, (a, b) in some)
        )
    file = tmp_path / "made-up.gpx"
    file.write_text(f"<gpx><trk>{''.join(f'<trkseg>{row}</trkseg>' for row in rows)}</trk></gpx>")
    ((day, line),) = tracks.read(file)
    assert day == "2024-06-01" and line.length == pytest.approx(3990, abs=15), "it ended at five past midnight"


def test_a_walk_beside_a_path(tmp_path):
    """8 m from it is the noise of the receiver, 35 m from it is another way: it is added, and the path does not count
    as walked. A walk without times stays without a day, from the file to the network."""
    path = np.array([LineString([(X, Y), (X + 600, Y)])], dtype=object)
    for gap, same in ((8, True), (35, False)):
        rows = "".join(
            '<trkpt lat="{:.7f}" lon="{:.7f}"/>'.format(*coords.lat_lon(X + 20 * k, Y + gap)) for k in range(31)
        )
        file = tmp_path / "made-up.gpx"
        file.write_text(f"<gpx><trk><trkseg>{rows}</trkseg></trk></gpx>")
        (tmp_path / "tracks.geojson").write_bytes(tracks.collect([file], box(X - 999, Y - 999, X + 999, Y + 999))[0])
        days, lines = tracks.load(tmp_path / "tracks.geojson")
        assert days == [""] and lines[0].length == pytest.approx(600, abs=1)
        assert tracks.dates(path, days, lines).tolist() == [tracks.UNDATED if same else ""], gap
        assert [round(p.length) for p in tracks.unmapped(lines[0], path)] == ([] if same else [600]), gap


def test_two_stretches_in_one_zone():
    """A route that leaves a closed zone and comes back after 40 m is in it twice, and the 40 m do not count."""
    zone = shapely.union_all([box(20, -5, 50, 5), box(90, -5, 120, 5), box(20, 5, 120, 9)])  # in the shape of a U
    assert coords.passes(LineString([(0, 0), (200, 0)]), np.array([zone])) == [(0, 20, 30), (0, 90, 30)]


def test_no_link_from_a_ridge_down_a_cliff():
    path, ridge = LineString([(0, 0), (500, 0)]), LineString([(100, 60), (100, 300)])
    ways, soft, follows = np.array([path, ridge], dtype=object), np.array([True, True]), np.array([False, True])
    wild, nothing = lambda some: np.ones(len(some)), shapely.STRtree([Point(0, 900)])
    for flat in (True, False):
        level = lambda some: np.full(len(some), flat)  # noqa: B023, E731
        assert len(land.lead_on(ways, follows, soft, wild, nothing, level, 150)) == flat


def test_which_place_is_meant():
    """Two places of one name a kilometre apart are one on two maps, but 5 km apart nobody can know. A hike from a
    village begins at the stops up to 500 m from it, whatever they are called."""
    spot = lambda name, kind, x, area=None: park.Place(name, kind, kind, X + x, Y, area=area)  # noqa: E731
    here = SimpleNamespace(
        places=[
            *(spot("Kivi", "sight", x) for x in (0, 1000)),
            *(spot("Raba", "sight", x) for x in (0, 5000)),
            spot("Küla", "village", 0, box(X - 100, Y - 100, X + 100, Y + 100)),
            spot("Tee", "bus stop", 450),
            spot("Kaugel", "bus stop", 800),
        ]
    )
    assert places.locate(here, "Kivi").x == X
    with pytest.raises(routes.NoRoute, match="several places"):
        places.locate(here, "Raba")
    assert [p.name for p in places.starts(here, "Küla")] == ["Tee"]
