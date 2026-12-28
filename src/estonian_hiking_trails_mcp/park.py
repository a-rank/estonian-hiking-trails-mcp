"""The local copy of Lahemaa: what is downloaded, how it becomes a network of ways, and when it is renewed."""

from __future__ import annotations

import contextlib
import ctypes
import datetime as dt
import fcntl
import functools
import gc
import json
import math
import os
import pickle
import re
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from . import coords, land, services, tracks, witness

HOME = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ESTONIAN_HIKING_TRAILS_DATA") or HOME / "data")
OWNER = HOME / "owner.json"  # what the owner knows better than the maps: {"earth": [{"line": [[lat, lon], ...]}]}
FORMAT = 38  # raise it when the pickled classes below change, or what they work out: the park is then built again

PARK = "querySingle('eelis:kr_kaitseala','shape','sys_id=784')"  # an attribute called id would need quotes
MARGIN = 1000  # metres around the park, so that a way along its border can be checked too
RENEW_AFTER = dt.timedelta(days=7)
RETRY_AFTER = 6 * 3600  # seconds between automatic attempts when a service fails

ONLY = {  # of a layer only these features
    "rides": "kuni > '9000-01-01T00:00:00Z'",  # of the versions in a history layer those that are valid today
    "shore": "kalda_veekogu_tyyp_tekst = 'Merekallas'",
    "open": "tyyp_tekst IN ('Liivane ala', 'Klibune ala', 'Muu lage')",  # sand, shingle, meadow by the sea and the like
}

NAMES = (
    "asustusyksused maakate maastiku_yksikelement pinnavormid siseveekogud vooluveed saared meri ehitised "
    "ajaloolised_alad maakasutus veetransport mitteametlik_ala"
).split()
LAYERS = {  # our name: WFS layer, its geometry field, the fewest features that can be right
    "outline": ("eelis:kr_kaitseala", "shape", 1),
    "roads": ("etak:e_501_tee_j", "shape", 8000),
    "rides": (
        "etak_ajalugu:e_503_siht_j_h",
        "shape",
        1800,
    ),  # etak:e_503_siht_j is an old copy with one in four of them
    "yards": ("etak:e_302_ou_a", "shape", 1200),
    "wetlands": ("etak:e_306_margala_a", "shape", 400),
    "forests": ("etak:e_305_puittaimestik_a", "shape", 1500),
    "streams": ("etak:e_203_vooluveekogu_j", "shape", 5000),
    "culverts": ("etak:e_206_truup_j", "shape", 1000),
    "structures": ("etak:e_505_liikluskorralduslik_rajatis_j", "shape", 180),
    "lakes": ("etak:e_202_seisuveekogu_a", "shape", 600),
    "shore": ("etak:e_204_kaldajoon_j", "shape", 150),
    "open": ("etak:e_304_lage_a", "shape", 1500),
    "fields": ("etak:e_303_haritav_maa_a", "shape", 400),
    "power": ("etak:e_601_elektriliin_j", "shape", 120),
    "rivers": ("etak:e_203_vooluveekogu_a", "shape", 30),
    "places": ("huvipunkt:huvipunkt", "shape", 500),
    "bans": ("maaamet:kpo_piirangukeelualad", "shape", 10),
    "zones-strict": ("eelis:kr_reservaat", "shape", 1),
    "zones-wild": ("eelis:kr_looduslik_skv", "shape", 5),
    "zones-managed": ("eelis:kr_hooldatav_skv", "shape", 5),
    "nature": ("eelis:yrg", "shape", 120),
    "monuments": ("muinsuskaitse:kpo_malestised", "geom", 350),
    "parcels": ("kataster:ky_kehtiv", "geom", 7000),
    **{f"names-{n}": (f"knr:knr_{n}", "shape", 1) for n in NAMES},
}

# What one walks on, and how many metres of path are as good as one metre of it. Dotted paths come first, and the
# dashed earth roads count as paths too, both ahead of clearings. The rows from "beach" on are no ways on the map, but land that one can
# follow; the best of it are ridges, but not where a path runs beside them. Asphalt and gravel only take a route past a house or over a
# bridge, for a short stretch: see routes.HARD_RUN.
WAYS = {
    "path": 1.0,
    "earth road": 1.1,
    "own track": 1.2,  # no map has a way there, but the owner has walked it. No dotted path, so not in the half of a route
    "forest ride": 1.35,
    "gravel path": 3.0,
    "gravel road": 4.5,
    "paved path": 5.0,
    "paved road": 6.0,
    "public road": 10.0,
    "main road": 40.0,
    "beach": 1.2,  # sand along the sea
    "shore": 1.6,  # the rest of the sea shore, where the map draws a clear line and no reeds
    "ditch bank": 1.8,
    "river bank": 2.0,  # streams too
    "ridge": 1.6,  # also the edge of a terrace, an escarpment or a valley, and in bogs a lower one, see land.bog_ridges
    "power line": 1.8,  # the strip that is kept open through the forest
    "no path": 3.0,  # straight over natural land from one way to the next
}
WAY_NAMES = list(WAYS)
# Land that one can follow, see land.py.
WILD = (
    "beach",
    "shore",
    "ditch bank",
    "river bank",
    "ridge",
    "power line",
    "no path",
)
SOFT = np.array([w in ("path", "earth road", "own track", "forest ride", *WILD) for w in WAYS])
FIRM = ("path", "earth road", "own track")  # somebody walks there, so that one gets through a fen too
ROADS = np.array([w in ("gravel road", "paved road", "public road", "main road") for w in WAYS])  # for the car
# Numbered state roads, all of asphalt: not even crossed.
MAJOR = np.array([w in ("public road", "main road") for w in WAYS])
OPEN_LAND = 1.5  # how many times more a path or earth road costs outside the forest
IN_YARD = 2.0  # metres that each metre through a yard costs more; a tenth on a registered road
LOUD = 300  # metres from a main road within which one hears it
STEEP = 0.35  # metres up or down for each metre along, over 20 m
HIGH = 0.3  # how much less a way costs that runs along a ridge
SIDE = 0.5  # the same across a river bank: a steeper one is hard to walk along
# From this width on water with no bridge on any map stops every route, and so does every river: in spring and after rain it
# can be too deep to wade. Over a narrower one there is often a way that no map has.
WADE = 4
# Nearer to a yard than this, a route keeps to the roads and paths that are there. It passes in front
# of a house, not around its backyard. With 50 m some loops still did that.
OFF_YARDS = 75
CLOSE = 20  # metres that what only the owner has walked keeps off yards
FEN = 5  # metres of a fen that a way with no road or path may touch: the map is no more exact than that
IN_FEN = 10.0  # metres that each metre through one costs more, if somebody wants a route that leads there
ACROSS = 25  # metres of a swampy river bank that a straight link may lead over: across it, but not along it
LEAD_ON = 150  # metres from the end of a ridge, a bank or a strip to the next way, up to which one goes on to it
SHORT_CUT = 300  # metres: the longest stretch with no path

WETLANDS = {  # what the base map draws with brown dashes, blue dashes, blue tufts, and as moss that floats
    "Raba": "raised bog (raba)",
    "Madalsoo": "fen (madalsoo)",
    "Soovik": "wet ground (soovik)",
    "Õõtsik": "quagmire (õõtsik)",
}
OWNERS = {"Eraomand": "private", "Riigiomand": "state", "Munitsipaalomand": "municipal"}
STREAM_KINDS = {"Jõgi": "river", "Oja": "stream", "Kraav": "ditch", "Peakraav": "main ditch"}
STREAM_WIDTHS = {"1-2 m": 1, "2-4 m": 2, "4-6 m": 4, "6-8 m": 6, "Telg": 8}  # Telg: drawn as an area, so over 8 m

PLACES = {  # type in the points of interest: our kind, in English
    "bussipeatus": ("bus stop", "bus stop"),
    "parkla": ("car park", "car park"),
    "RMK külastustaristu telkimisala": ("camp site", "tent site"),
    "RMK külastustaristu lõkkekoht": ("camp site", "campfire site"),
    "RMK külastustaristu puhkekoht": ("camp site", "rest place"),
    "RMK külastustaristu vaatetorn": ("sight", "viewing tower"),
    "RMK külastustaristu külastuskeskus": ("sight", "visitor centre"),
    "kivi": ("sight", "boulder"),
    "juga": ("sight", "waterfall"),
    "allikas": ("sight", "spring"),
    "kalmistu": ("sight", "cemetery"),
    "linnamägi": ("sight", "hill fort"),
    "muuseum": ("sight", "museum"),
    "mõisa peahoone": ("sight", "manor house"),
    "mõisa asukoht": ("sight", "manor or its site"),
    "kirik": ("sight", "church"),
    "tuletorn": ("sight", "lighthouse"),
    "torn": ("sight", "tower"),
    "järv": ("water", "lake"),
    "paisjärv": ("water", "dammed lake"),
    "tehisjärv": ("water", "pond"),
    "jõgi": ("water", "river"),
    "oja": ("water", "stream"),
}
PLACE_GROUPS = {
    "parkla": "car park",
    "majutus": "lodging",
    "toitlustus": "food",
    "supluskoht": "swimming",
    "sadam": "harbour",
}
NATURE = {
    "Rändrahn, kivi": "boulder",
    "Paljand (aluspõhja-)": "rock outcrop",
    "Joaastang": "waterfall",
    "Karstivorm": "karst form",
    "Allikas": "spring",
    "Koobas": "cave",
}
MONUMENTS = {
    "kivikalme": "ancient stone graves",
    "kultusekivi": "cult stone",
    "ohvri": "ancient offering place",
    "linnus": "hill fort",
    "näljakangur": "famine cairn",
}
NAME_KINDS = {  # start of the type in the register of place names: our kind, in English
    "küla": ("village", "village"),
    "alevik": ("village", "small town"),
    "soo (": ("name", "bog"),
    "soosaar": ("name", "bog island"),
    "puittaim": ("name", "forest"),
    "avamaastik": ("name", "open land"),
    "loodusliku": ("name", "beach or bare ground"),
    "mägi": ("name", "hill or dune"),
    "järsak": ("name", "bluff"),
    "org": ("name", "valley"),
    "kõrgustik": ("name", "hills"),
    "karst": ("sight", "karst form or cave"),
    "neem": ("name", "cape"),
    "saarestik": ("name", "island or islet"),
    "poolsaar": ("name", "peninsula"),
    "asustatud väikesaar": ("name", "island"),
    "säär": ("name", "spit"),
    "laht": ("name", "bay"),
    "väin": ("name", "strait"),
    "järvistu": ("water", "lake"),
    "tehisveekogu": ("water", "dammed lake or pond"),
    "oja": ("water", "stream"),
    "jõgi": ("water", "river"),
    "allikas": ("sight", "spring"),
    "muu (juga": ("sight", "waterfall"),
    "kaitstav": ("sight", "protected tree or boulder"),
    "maastiku": ("sight", "boulder"),
    "matmispaik": ("sight", "burial place"),
    "sadam": ("harbour", "harbour"),
    "meremärk": ("sight", "lighthouse"),
    "hoone": ("sight", "church or chapel"),
    "kultuurilooline": ("sight", "historical site"),
    "mitteametlik": ("name", "part of a town"),
}
TRAILS = ("RMK matkarada", "RMK matkatee", "RMK jalgrattarada", "KeA KOV külastustar")

ALL_YEAR = [(101, 1231)]


class NotReady(RuntimeError):
    """There is no local copy yet."""


def periods(wording: str) -> list[tuple[int, int]]:
    """When a ban zone is closed, as (month * 100 + day) pairs. Anything it can't read counts as all year."""
    found = []
    for part in (wording or "").split(","):
        m = re.fullmatch(r"\s*(\d\d?)\.(\d\d?)\.?\s*-\s*(\d\d?)\.(\d\d?)\.?\s+(keeld|piirang)( \w+)?\s*", part)
        if not m:
            return ALL_YEAR
        d1, m1, d2, m2 = (int(v) for v in m.groups()[:4])
        if not (1 <= m1 <= 12 and 1 <= m2 <= 12 and 1 <= d1 <= 31 and 1 <= d2 <= 31):
            return ALL_YEAR
        found.append((m1 * 100 + d1, m2 * 100 + d2))
    return found


@dataclass
class Zone:
    """An area where people may not be, all year or in a season."""

    name: str
    when: list[tuple[int, int]]
    wording: str
    shape: shapely.Geometry

    def closed_on(self, day: dt.date | None) -> bool:
        """Closed on that day; with no day, closed at any time of the year."""
        if day is None:
            return True
        now = day.month * 100 + day.day
        return any(a <= now <= b if a <= b else now >= a or now <= b for a, b in self.when)

    @property
    def season(self) -> str:
        if self.when == ALL_YEAR:
            return "all year"
        text = lambda v: f"{v % 100} {dt.date(2000, v // 100, 1):%b}"  # noqa: E731
        return ", ".join(f"{text(a)} to {text(b)}" for a, b in self.when)


@dataclass
class Place:
    name: str
    kind: str
    what: str
    x: float
    y: float
    village: str = ""
    aka: str = ""
    area: shapely.Geometry | None = None  # villages only


@dataclass
class Shapes:
    """Shapes of one layer with a value each, and an index to find them by position."""

    shapes: np.ndarray
    values: list
    index: STRtree = field(init=False)

    def __post_init__(self):
        self.index = STRtree(self.shapes)

    def along(self, line) -> list[tuple[float, float, object]]:
        """What a line passes through, each time that it does: (metres from the start of the line, metres inside, value)."""
        return [
            (at, metres, self.values[i]) for i, at, metres in coords.passes(line, self.shapes, self.index) if metres > 1
        ]


@dataclass
class Woods:
    """The forest with its clearings, in squares of 10 m."""

    bits: np.ndarray  # eight squares in a byte, the north row first
    west: int
    north: int

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        column, row = ((x - self.west) // 10).astype(int), ((self.north - y) // 10).astype(int)
        known = (row >= 0) & (row < self.bits.shape[0]) & (column >= 0) & (column < 8 * self.bits.shape[1])
        row, column = np.where(known, row, 0), np.where(known, column, 0)
        return known & (self.bits[row, column >> 3] >> (7 - (column & 7)) & 1).astype(bool)

    def share(self, lines: np.ndarray) -> np.ndarray:
        """The share of each line that lies in the forest."""
        which, at = coords.evenly(lines, 8, 2)
        p = shapely.get_coordinates(shapely.line_interpolate_point(lines[which], at))
        return np.bincount(which, self.at(p[:, 0], p[:, 1]), len(lines)) / np.bincount(which, minlength=len(lines))


@dataclass
class Network:
    """Roads and paths cut into edges of at most 100 m, with what the planner needs to know about each."""

    nodes: np.ndarray  # easting, northing
    ends: np.ndarray  # the two node numbers of each edge; its line runs from the first to the second
    lines: np.ndarray
    way: np.ndarray  # index into WAYS
    road: list[str]
    open: np.ndarray  # False: an unregistered way through a yard, where no car goes
    behind: np.ndarray  # True: a clearing that runs less than OFF_YARDS from a yard
    # True: it comes that near to a yard, or crosses water: there a loop may take a bit of asphalt or gravel.
    needed: np.ndarray
    yard: np.ndarray  # metres through a yard, but not on a state road
    numbered: np.ndarray  # True: it has a number in the register of roads, so it is hardly closed in a yard
    zones: np.ndarray  # bit i is set if more than 1 m of the edge is in ban zone i
    marked: np.ndarray  # share within 20 m of a marked trail
    private: np.ndarray  # share on private land
    wet: np.ndarray  # share in a wetland
    fen: np.ndarray  # metres in a fen or on wet ground
    bare: np.ndarray  # share on open land that is no field, hayfield or yard
    field: np.ndarray  # share over a field, also a small one that counts as an opening in the forest
    forest: np.ndarray  # share in the forest, clearings included
    # Width in metres of a stream it crosses with no bridge or culvert mapped, else 0; a river: at least 8.
    ford: np.ndarray
    fords: list[tuple[float, ...]]  # after how many metres of the edge it crosses such water of 2 m or more
    sights: list[tuple[int, ...]]  # places of kind "sight" within 80 m
    known: np.ndarray  # share that OpenStreetMap has too; nan: not compared
    hard: np.ndarray  # share that OpenStreetMap calls asphalt, gravel or another hard ground
    gap: np.ndarray  # how much lower the trees are on it than beside it; nan: not known
    alone: np.ndarray  # True: only OpenStreetMap has it, not ETAK
    official: np.ndarray  # True: a road or path of the official map, ETAK
    linked: np.ndarray  # True: a clearing that the map breaks off here, for more than the width of a road
    graded: np.ndarray  # share that OpenStreetMap has as a track of grade 1 or 2 with no surface: perhaps gravel
    grade: np.ndarray  # slope of the steepest 20 m; rides run straight over everything. Of a river bank also across it
    broken: np.ndarray  # True: no way is mapped, but a ride goes on straight ahead beyond a gap of over 60 m
    walked: np.ndarray  # the last day on which the owner walked it, by their own tracks, or ""
    own: np.ndarray  # True: no map has it, only a track of the owner
    high: np.ndarray  # share along a ridge or the edge of a terrace, on whatever way
    island: np.ndarray  # True: on an island, where one does not get on foot

    @property
    def off_fields(self) -> np.ndarray:
        """Whether a way keeps off fields, or is one of the official map."""
        return (self.field < 0.3) | self.official

    def __post_init__(self):
        self.index = STRtree(self.lines)
        self.between = {(int(a), int(b)): e for e, ends in enumerate(self.ends) for a, b in (ends, ends[::-1])}
        self.pairs = self.ends.tolist()
        self.length = shapely.length(self.lines)
        self.metres = self.length.tolist()
        self.gravelled = SOFT[self.way] & (self.hard >= 0.5)  # earth in ETAK, but hard by now
        self.surfaced = ~SOFT[self.way] | self.gravelled  # asphalt, gravel or another hard ground
        wild = np.isin(self.way, [WAY_NAMES.index(w) for w in WILD])
        natural = self.forest + self.wet + self.bare  # one can walk over bogs and coastal meadows too
        by_the_sea = np.isin(self.way, [WAY_NAMES.index("beach"), WAY_NAMES.index("shore")])
        self.good = SOFT[self.way] & ((natural >= 0.5) | by_the_sea) & ~self.gravelled
        self.good &= (self.way != WAY_NAMES.index("river bank")) | (self.grade <= SIDE)
        # Over a field only a road or path that the official map has: a clearing ends there, a marked trail leads round it by
        # now or not, and what only OpenStreetMap knows may have been ploughed long ago.
        self.good &= self.off_fields
        # Through a fen only a road or path: its water comes from the ground, and stands high for months. A raised bog lives on rain, and one
        # can walk over it.
        firm = ~SOFT[self.way] | np.isin(self.way, [WAY_NAMES.index(w) for w in FIRM])
        self.soaked = (self.fen > FEN) & ~firm
        self.good &= ~self.soaked
        # What stands behind each way. 3: not compared, 2: OpenStreetMap besides ETAK, 1: one map and a gap in the trees,
        # 0: one map only. A track in OpenStreetMap needs no second source: 78 % of these leave a groove in the ground, of
        # those on both maps 82 %. Of its paths only 22 % do, no more than of those in ETAK alone; on both maps it is 37 %.
        # A marked trail is a source by itself.
        both = (self.known >= 0.6) & ~(self.alone & (self.way == WAY_NAMES.index("path"))) | (self.marked >= 0.5)
        # What the owner has walked is there, and so is a ditch or a beach.
        self.sure = np.select(
            [self.walked != "", np.isnan(self.known), self.broken, both, wild | (self.gap >= 0.2)], [2, 3, 0, 2, 1], 0
        )
        main = STRtree(self.lines[self.way == WAY_NAMES.index("main road")])
        middle = shapely.line_interpolate_point(self.lines, 0.5, normalized=True)
        self.loud = np.isin(np.arange(len(self.lines)), main.query(middle, predicate="dwithin", distance=LOUD)[0])
        self.cost = self.length * np.array(list(WAYS.values()))[self.way] * (1 + 0.5 * self.wet)
        self.cost *= np.where(self.gravelled, WAYS["gravel road"], np.where(SOFT[self.way] & ~self.good, OPEN_LAND, 1))
        self.cost *= np.where(self.good & (self.way != WAY_NAMES.index("ridge")), 1 - HIGH * self.high, 1)
        self.cost += IN_YARD * np.where(self.numbered, 0.1, 1) * self.yard + IN_FEN * self.soaked * self.fen
        self.cost += np.select([self.ford >= 2, self.ford > 0], [300.0, 100.0], 0.0)
        self.cost += np.select([self.grade > 0.5, self.grade > STEEP], [1000.0, 300.0], 0.0)


@dataclass
class Park:
    dates: dict[str, str]  # when each layer was downloaded
    outline: shapely.Geometry
    zones: list[Zone]
    places: list[Place]
    network: Network
    parcels: Shapes  # values: (owner, number)
    yards: Shapes
    wetlands: Shapes
    woods: Woods
    streams: Shapes  # values: (kind, width)
    crossings: Shapes  # bridges, footbridges and culverts
    barriers: Shapes
    water: Shapes  # rivers over 8 m wide, lakes and quagmires, each with its name
    fields: Shapes
    walks: Shapes  # the owner's own tracks, each with its day
    owner: str = ""  # what they knew when it was built, see OWNER

    @property
    def date(self) -> str:
        """The date of the oldest layer."""
        return min(self.dates.values())

    @property
    def complete(self) -> bool:
        """Whether the ways could be compared with OpenStreetMap and the tree heights."""
        net = self.network
        return not np.isnan(net.known).any() and np.isnan(net.gap[SOFT[net.way]]).mean() < 0.02

    @functools.cached_property
    def covered(self) -> shapely.Geometry:
        return self.outline.buffer(MARGIN)

    @functools.cached_property
    def within(self) -> np.ndarray:
        """For each edge whether it lies in the park, or at most 100 m beyond: the border often follows a road."""
        middle = shapely.line_interpolate_point(self.network.lines, 0.5, normalized=True)
        shapely.prepare(self.outline)  # else every way asks all of its corners again, and it takes 50 times as long
        return shapely.dwithin(self.outline, middle, 100)

    @functools.cached_property
    def quiet(self) -> np.ndarray:
        """For each edge whether it keeps off the major asphalt roads: neither along nor up to one."""
        net = self.network
        busy = np.isin(np.arange(len(net.nodes)), net.ends[MAJOR[net.way]])
        return ~busy[net.ends].any(1)

    @functools.cached_property
    def roadside(self) -> cKDTree:
        """The points of the roads that a car can reach."""
        return cKDTree(self.network.nodes[self.drive])

    def _on_foot(self, some: np.ndarray, limit: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """For each node how many metres it is by mapped ways from the nearest of some nodes, over no river without a bridge, and which
        of them that is; inf where no such way leads there."""
        net, n = self.network, len(self.network.nodes)
        use = ~net.behind & ~np.isin(net.way, [WAY_NAMES.index(w) for w in WILD]) & (net.ford < WADE) & ~net.soaked
        (a, b), metres = net.ends[use].T, net.length[use]
        ways = csr_matrix((np.r_[metres, metres], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        far, _, nearest = dijkstra(ways, indices=np.unique(some), limit=limit, min_only=True, return_predecessors=True)
        return far, nearest

    @functools.cached_property
    def asphalt(self) -> np.ndarray:
        """For each node how far it is on foot from the nearest asphalt road, if that is under 300 m; else inf."""
        roads = np.isin(self.network.way, [WAY_NAMES.index(w) for w in ("paved road", "public road", "main road")])
        return self._on_foot(self.network.ends[roads], 300)[0]

    @functools.cached_property
    def from_road(self) -> tuple[np.ndarray, np.ndarray]:
        """For each node how far it is on foot from the nearest road that a car can reach, and the node where one leaves that road."""
        return self._on_foot(np.flatnonzero(self.drive))

    @functools.cached_property
    def rivers(self) -> STRtree:
        """The water that nobody gets over without a bridge."""
        return STRtree(self.streams.shapes[[not fordable(*v) for v in self.streams.values]])

    def beyond_a_river(self, a, b) -> bool:
        """Whether such water lies on the straight line between two points."""
        return len(self.rivers.query(LineString([a, b]), predicate="intersects")) > 0

    @functools.cached_property
    def drive(self) -> np.ndarray:
        """For each node whether a car gets there from a public road on asphalt or gravel alone, past no barrier."""
        net, n = self.network, len(self.network.nodes)
        use = net.open & ROADS[net.way]
        use[self.barriers.index.query(net.lines, predicate="dwithin", distance=4)[0]] = False
        a, b = net.ends[use].T
        _, part = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
        public = net.ends[use & (net.way >= WAY_NAMES.index("public road"))]
        return np.isin(part, part[public.ravel()]) & np.isin(np.arange(n), net.ends[use])


# ---------------------------------------------------------------------------------------------------- download


def _layers() -> Path:
    return DATA / "layers"


def _index() -> dict:
    """What was downloaded and is still there, and when. Without layers that only an older version used: they would look old
    for ever."""
    try:
        found = json.loads((_layers() / "index.json").read_text())
    except FileNotFoundError:
        return {}
    file = lambda n: _layers() / ("osm.json" if n == "osm" else f"{n}.geojson")  # noqa: E731
    return {n: v for n, v in found.items() if (n in LAYERS or n == "osm") and file(n).exists()}


def _draft(path: Path, content: bytes, private: bool = True) -> Path:
    """The new content of a file, complete, beside it and under another name. The owner's tracks are in the network, and so in
    routes and pictures too: these files are for the owner alone, unless one is exported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    number, name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with open(number, "wb") as f:
            f.write(content)
        if not private:
            os.chmod(name, 0o644)
    except BaseException:
        os.unlink(name)
        raise
    return Path(name)


def _write(path: Path, content: bytes, private: bool = True) -> None:
    """Replace a file in one step, so that nobody ever reads half of it."""
    os.replace(_draft(path, content, private), path)


def _keep_private() -> None:
    """Take from others the right to read what an older version left open to them."""
    pictures = (HOME / "routes").glob("*.jpg")  # not the GPX files: these were exported on purpose
    for file in (DATA / "park.pickle", DATA / "tracks.geojson", *DATA.glob("routes/*"), *pictures):
        with contextlib.suppress(OSError):
            if file.is_file() and file.stat().st_mode & 0o077:
                file.chmod(0o600)


# What keeps a walker out of danger and off forbidden ground: not one shape of these may be missing.
SURE = ("outline", "bans", "roads", "yards", "streams", "rivers", "lakes", "wetlands", "fields")
AREAS = ("outline", "bans", "yards", "rivers", "lakes", "wetlands", "fields", "forests", "open", "parcels")
LINES = ("roads", "rides", "streams", "culverts", "structures", "shore", "power")


def _download(name: str, had: int) -> int:
    layer, geometry, fewest = LAYERS[name]
    where = "sys_id=784" if name == "outline" else f"DWITHIN({geometry}, {PARK}, {MARGIN}, meters)"
    where += f" AND {ONLY[name]}" if name in ONLY else ""
    found = services.features(layer, where)
    fewest = max(fewest, int(0.8 * had))
    if len(found) < fewest:  # a mistake in a request gives nothing, and no error: never take that for "no ban zones"
        raise services.ServiceError(f"{layer}: only {len(found)} features, expected at least {fewest}")
    shapes = shapely.from_geojson([json.dumps(f["geometry"]) for f in found if f["geometry"]])
    measure = (
        shapely.area if name in AREAS else shapely.length if name in LINES else lambda some: ~shapely.is_empty(some)
    )
    size = measure(shapely.make_valid(shapely.force_2d(shapes)) if name in AREAS else shapes)
    # No shape at all, a line where there should be an area, or a point for a line.
    bad = len(found) - int((size > 0).sum())
    if bad > (0 if name in SURE else 0.01 * len(found)):
        raise services.ServiceError(f"{layer}: {bad} of {len(found)} features came without a proper shape")
    if name == "bans" and not all({"id", "tyyp", "aeg", "tapsustus"} <= set(f["properties"]) for f in found):
        raise services.ServiceError(f"{layer}: the seasons are not where they were")
    x0, y0, x1, y1 = shapely.total_bounds(shapes[:200])
    if not (300_000 < x0 <= x1 < 800_000 and 6_300_000 < y0 <= y1 < 6_700_000):
        raise services.ServiceError(f"{layer}: coordinates are not easting, northing: {x0}, {y0}")
    _write(_layers() / f"{name}.geojson", json.dumps({"type": "FeatureCollection", "features": found}).encode())
    return len(found)


def _download_heights(outline) -> None:
    """Ground heights every 10 m, in decimetres. The laser scan behind them changes rarely: downloaded once."""
    x0, y0, x1, y1 = (
        int(f(v / 10) * 10) for f, v in zip((math.floor,) * 2 + (math.ceil,) * 2, outline.buffer(MARGIN).bounds)
    )
    grid = np.zeros(((y1 - y0) // 10, (x1 - x0) // 10), dtype=np.int16)
    tiles = [
        (x, y, min(x + 10_000, x1), min(y + 10_000, y1)) for x in range(x0, x1, 10_000) for y in range(y0, y1, 10_000)
    ]
    with ThreadPoolExecutor(4) as pool:
        for (tx0, ty0, tx1, ty1), z in zip(tiles, pool.map(services.heights, tiles)):
            z = np.where(np.isfinite(z) & (z > -50) & (z < 400), z, 0)  # outside: sea, no data
            grid[(y1 - ty1) // 10 : (y1 - ty0) // 10, (tx0 - x0) // 10 : (tx1 - x0) // 10] = np.round(z * 10)
    _layers().mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_layers() / "heights.tmp.npz", grid=grid, west=x0, north=y1)
    os.replace(_layers() / "heights.tmp.npz", _layers() / "heights.npz")


def _second_source(due: bool, index: dict, say) -> tuple[bool, dict[str, str]]:
    """Download what the ways are compared with: OpenStreetMap if it is due, and the tree heights that are not there yet,
    which rarely change. The park works without them. Returns whether anything is new, and what failed."""
    area, folder, failed = _read("outline")[0][0].buffer(MARGIN), DATA / "trees", {}
    roads, props = _read("roads")
    lines = np.concatenate([roads[[SOFT[WAY_NAMES.index(_way(p))] for p in props]], _read("rides")[0]])
    wanted = witness.corners(lines[shapely.intersects(lines, area)])
    before = witness.missing(folder, wanted)

    def ways():
        body, count = witness.fetch_ways(area, index.get("osm", {}).get("count", 0))
        _write(_layers() / "osm.json", body)
        index["osm"] = {"layer": "OpenStreetMap", "count": count, "date": dt.date.today().isoformat()}
        return count

    with ThreadPoolExecutor(2) as pool:
        osm = pool.submit(ways) if due else None
        if before:
            if error := witness.fetch_tiles(folder, wanted, _write):
                failed["trees"] = error
            say(f"tree heights: {error or f'{len(before)} tiles'}")
        try:
            if osm:
                say(f"osm: {osm.result()}")
        except services.ServiceError as e:
            failed["osm"] = str(e)
            say(f"osm: {e}")
    _write(_layers() / "index.json", json.dumps(index, indent=1).encode())
    return (due and "osm" not in failed) or len(witness.missing(folder, wanted)) < len(before), failed


@contextlib.contextmanager
def _alone():
    """Only one process at a time changes the park."""
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "refresh.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise NotReady("Another process is renewing the park data right now. Call again in a minute.") from None
        for drafts in ("tracks.*.tmp", "park.pickle.*.tmp", "layers/*.tmp*", "trees/*.tmp"):
            for left in DATA.glob(drafts):  # by a process that was stopped
                left.unlink(missing_ok=True)
        _keep_private()
        yield


def take_tracks(files: list[Path]) -> tuple[int, float]:
    """Make the owner's GPS tracks part of the network, in place of those it had. Returns the days and km in the park."""
    if not (DATA / "park.pickle").exists():
        raise NotReady("The park data is not here yet. Run `estonian-hiking-trails-mcp refresh` first.")
    area = shapely.union_all(_read("outline")[0]).buffer(MARGIN)
    file, built = DATA / "tracks.geojson", DATA / "park.pickle"
    with _alone():
        content, found = tracks.collect(files, area)
        walks = _draft(file, content)
        try:
            network = _draft(built, _packed(build(walks)))
        except BaseException:
            walks.unlink()
            raise
        os.replace(walks, file)  # both are complete. If the power fails between the two, `_behind` sees it
        os.replace(network, built)
    return found


def refresh(everything: bool = False, say=lambda text: None) -> dict[str, str]:
    """Download the layers that are a week old (or all), and rebuild the park. Returns the layers that failed.

    A layer that fails keeps its old copy and its old date. Four requests at a time, because the services block
    heavy users.
    """
    with _alone():
        (DATA / "last-attempt").touch()
        index, failed, today = _index(), {}, dt.date.today()
        old = lambda n: (  # noqa: E731
            everything
            or n not in index
            or today - dt.date.fromisoformat(index[n]["date"]) >= RENEW_AFTER
            or n in LAYERS
            and index[n]["layer"] != LAYERS[n][0]
        )
        due = [n for n in LAYERS if old(n)]

        def one(name):
            try:
                return name, _download(name, index.get(name, {}).get("count", 0)), None
            except services.ServiceError as e:
                return name, 0, str(e)

        with ThreadPoolExecutor(4) as pool:
            for name, count, error in pool.map(one, due):
                say(f"{name}: {error or count}")
                if error:
                    failed[name] = error
                else:
                    index[name] = {"layer": LAYERS[name][0], "count": count, "date": today.isoformat()}
        _write(_layers() / "index.json", json.dumps(index, indent=1).encode())
        missing = [n for n in LAYERS if n not in index]
        if missing:
            raise NotReady("The first download is not complete. " + "; ".join(failed[n] for n in missing))
        if not (_layers() / "heights.npz").exists():
            _download_heights(_read("outline")[0][0])
            say("heights: done")
        fresh = len(failed) < len(due)
        if not (DATA / "park.pickle").exists():  # so that it can be used while the rest is downloaded
            _save(build())
            say("network: built, not yet compared with a second source")
            fresh = False
        more, failed_too = _second_source(old("osm"), index, say)
        if fresh or more or _behind():
            _save(build())
            say("network: built")
        return failed | failed_too


def _behind() -> bool:
    """Whether something came in after the park was built: then a build failed or was broken off."""
    parts = [*(_layers() / f"{n}.geojson" for n in LAYERS), _layers() / "osm.json", _layers() / "heights.npz"]
    parts += [DATA / "tracks.geojson", *(DATA / "trees").glob("*")]
    file = DATA / "park.pickle"
    built, park = file.stat().st_mtime_ns, _state["park"] or _saved(file)[1]
    return getattr(park, "owner", "") != _owner() or any(p.exists() and p.stat().st_mtime_ns > built for p in parts)


def _owner() -> str:
    """What the owner knows better than the maps, as it is written down."""
    return OWNER.read_text() if OWNER.exists() else ""


@functools.lru_cache(maxsize=2)
def _units(stamp: int) -> dict[str, shapely.Geometry]:
    shapes, props = _read("names-asustusyksused")
    found: dict[str, list] = {}
    for shape, p in zip(shapes, props):
        for unit in (p["esindusaadress"] or "").split(", ")[:-1]:  # "harju maakond, kuusalu vald, loksa küla"
            found.setdefault(_title(unit), []).append(shape)
    return {name: shapely.union_all(some) for name, some in found.items()}


def units() -> dict[str, shapely.Geometry]:
    """The counties and municipalities that share the park, put together from their villages: Harju maakond, Kuusalu
    vald and so on."""
    file = _layers() / "names-asustusyksused.geojson"
    return _units(file.stat().st_mtime_ns) if file.exists() else {}


# ---------------------------------------------------------------------------------------------------- build


def _read(name: str) -> tuple[np.ndarray, list[dict]]:
    found = json.loads((_layers() / f"{name}.geojson").read_bytes())["features"]
    found = [f for f in found if f["geometry"]]
    shapes = shapely.from_geojson([json.dumps(f["geometry"]) for f in found])
    return shapely.make_valid(shapely.force_2d(shapes)), [f["properties"] for f in found]


def _inside(lines: np.ndarray, index: STRtree, shapes: np.ndarray) -> np.ndarray:
    """Metres of each line inside the shapes of a layer; `index` is a tree of the lines."""
    j, i = index.query(shapes, predicate="intersects")  # asked this way round, each big shape is prepared only once
    k, whole = index.query(shapes, predicate="covers")
    part = ~np.isin(j * len(lines) + i, k * len(lines) + whole)
    metres = np.bincount(whole, shapely.length(lines[whole]), minlength=len(lines))
    cut = shapely.length(shapely.intersection(lines[i[part]], shapes[j[part]]))
    return metres + np.bincount(i[part], cut, minlength=len(lines))


def _title(name: str) -> str:
    """Some registers give names in lower case only: "kolga jõgi, männiku jõgi"."""
    return re.sub(r"(^|-|, )(\w)", lambda m: m[1] + m[2].upper(), name) if name.islower() else name


def _places(area) -> list[Place]:
    out: list[Place] = []

    def add(name, kind, what, point, village="", aka="", area=None):
        p = shapely.point_on_surface(point) if point.geom_type != "Point" else point
        name, *more = re.split(r"\s*;\s*|\s+ehk\s+", name)
        out.append(
            Place(name, kind, what, round(p.x, 1), round(p.y, 1), village, ", ".join([*more, aka]).strip(", "), area)
        )

    for shape, p in zip(*_read("places")):
        kind, what = PLACES.get(p["tyypnimi"]) or (PLACE_GROUPS.get(p["grupp"]), p["tyypnimi"])
        if p["tyypnimi"] in TRAILS:
            shape = shape.intersection(area)  # one of them runs on to the Latvian border
            kind, what = "marked trail", f"marked trail, {shape.length / 1000:.1f} km here"
            shape = Point(shapely.get_coordinates(shape)[0])
        if kind and (p["nimi"] or kind == "car park"):
            add((p["nimi"] or "car park").strip(), kind, what, shape, p["ay"] or "", p.get("alias") or "")
    for shape, p in zip(*_read("nature")):
        if p["tyyp"] in NATURE and p["nimi"]:
            add(p["nimi"].strip(), "sight", NATURE[p["tyyp"]], shape)
    shapes, props = _read("monuments")
    for word, what in MONUMENTS.items():  # 250 stone graves lie in groups: one place for each group
        some = np.array([s for s, p in zip(shapes, props) if word in (p["nimi"] or "").lower()], dtype=object)
        centres = shapely.centroid(some)
        for group in shapely.get_parts(shapely.union_all(shapely.buffer(centres, 100))):
            members = centres[shapely.intersects(centres, group)]
            middle = members[np.argmin(shapely.distance(members, shapely.centroid(group)))]
            add(
                f"{word.capitalize() if word != 'ohvri' else 'Ohvrikoht'}"
                + (f" ({len(members)})" if len(members) > 1 else ""),
                "sight",
                what,
                middle,
            )
    for name in NAMES:
        for shape, p in zip(*_read(f"names-{name}")):
            names = [
                _title(p[k].strip())
                for k in ("ametlik_nimi", "mitteametlik_esinimi", "mitteametlik_muunimi")
                if p.get(k)
            ]
            kind = next((v for k, v in NAME_KINDS.items() if (p["nimeobjekt_liik"] or "").startswith(k)), None)
            if names and kind:
                add(names[0], *kind, shape, aka=", ".join(names[1:]), area=shape if kind[0] == "village" else None)

    # The registers overlap: keep the first of two places of one kind with one name, or of two sights on one spot.
    kept: list[Place] = []
    for q in out:
        twin = any(
            q.kind == k.kind
            and math.hypot(q.x - k.x, q.y - k.y) < (400 if q.name == k.name else 40)
            and (q.name == k.name or q.kind == "sight")
            for k in kept
            if q.kind != "bus stop"
        )
        if not twin:
            kept.append(q)
    villages = [q for q in kept if q.area is not None]
    where = STRtree([q.area for q in villages])
    for q in kept:
        if not q.village and q.area is None:
            q.village = next((villages[i].name for i in where.query(Point(q.x, q.y), predicate="intersects")), "")
    return kept


def _zones() -> list[Zone]:
    names = {}
    for layer in ("zones-strict", "zones-wild", "zones-managed"):
        names |= {str(p["id"]): p["nimi"] for p in _read(layer)[1]}
    return [
        Zone(
            names.get(str(p["id"])) or p["tyyp"],
            periods(p["aeg"]),  # some zones have no id
            " ".join(f"{p['aeg'] or ''}. {p['tapsustus'] or ''}".split()),
            shape,
        )
        for shape, p in zip(*_read("bans"))
    ]


def _way(p: dict) -> str:
    kind, surface = p["tyyp_tekst"], p["teekate_tekst"]
    if kind in ("Tugimaantee", "Põhimaantee", "Ramp või ühendustee"):
        return "main road"
    if kind == "Kõrvalmaantee":
        return "public road"
    if surface in ("Püsikate", "Kivikate"):
        return "paved path" if kind in ("Rada", "Kergliiklustee") else "paved road"
    if kind == "Rada":
        return "gravel path" if surface == "Kruuskate" else "path"
    return "earth road" if surface == "Pinnas" else "gravel road"


def _woods(area) -> Woods:
    """The forest with its clearings: openings up to 80 m across or 5 hectares count, and 10 m along the edge."""
    trees, _ = _read("forests")
    wet, props = _read("wetlands")
    wooded = wet[[p["puis_tekst"] == "Jah" for p in props]]
    x0, y0, x1, y1 = (int(f(v / 10)) for f, v in zip((math.floor,) * 2 + (math.ceil,) * 2, area.bounds))
    forest = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for p in shapely.get_parts(shapely.intersection(np.concatenate([trees, wooded]), shapely.box(*area.bounds))):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        left, top = int(p.bounds[0] // 10), math.ceil(p.bounds[3] / 10)
        size = math.ceil(p.bounds[2] / 10) - left + 1, top - int(p.bounds[1] // 10) + 1
        patch = Image.new("1", size)  # each on a sheet of its own: a hole in one may be filled by another
        brush = ImageDraw.Draw(patch)
        for k, ring in enumerate((p.exterior, *p.interiors)):
            brush.polygon([(x / 10 - left - 0.5, top - y / 10 - 0.5) for x, y in ring.coords], fill=int(k == 0))
        window = forest[y1 - top : y1 - top + size[1], left - x0 : left - x0 + size[0]]
        window |= np.asarray(patch)[: window.shape[0], : window.shape[1]]
    grown = ndimage.distance_transform_edt(~forest) <= 4
    closed = ndimage.distance_transform_edt(np.pad(grown, 1, "edge"))[1:-1, 1:-1] > 3
    numbers, _ = ndimage.label(~closed)
    closed |= (np.bincount(numbers.ravel()) <= 500)[numbers]
    return Woods(np.packbits(closed, axis=1), x0 * 10, y1 * 10)


def _enters(line: LineString, shut: STRtree | None) -> bool:
    """Whether a line leads into one of the shapes. One that only begins at the edge does not."""
    if shut is None:
        return False
    near = shut.geometries[shut.query(line, predicate="intersects")]
    return bool((shapely.length(shapely.intersection(line, near)) > 0.5).any())


def _add_ways(
    extra: np.ndarray,
    roads: list[LineString],
    cuts: dict[int, list[float]],
    beside: float,
    shut: STRtree | None = None,
    joints: list[LineString] | None = None,
) -> None:
    """Add lines that the road data lacks to `roads`: forest rides, and parts of marked trails.

    Stretches that run beside a road are left out; one that only crosses it stays whole. Loose ends are joined to a road
    within 25 m, but not through one of the shapes in `shut`; `joints` gets these last metres as lines of their own, if given.
    `cuts` gets the places where lines meet, so that both have a node there: a path that crosses a gravel road must not lead
    along it.
    """
    known, index = np.array(roads, dtype=object), STRtree(roads)
    new = []
    for line in shapely.get_parts(
        shapely.line_merge(shapely.union_all(extra))
    ):  # the union has a node at each crossing
        near = known[index.query(line, predicate="dwithin", distance=beside)]
        along = [
            p
            for p in shapely.get_parts(line.intersection(shapely.union_all(shapely.buffer(near, beside))))
            if p.length > 4 * beside
        ]
        if along:
            rest = line.difference(shapely.union_all(shapely.buffer(along, 0.01)))
            new += [p for p in shapely.get_parts(rest) if p.length >= 30]
        else:
            new.append(line)
    tips = Counter((round(x, 1), round(y, 1)) for line in new for x, y in (line.coords[0], line.coords[-1]))
    for line in new:
        coords = list(line.coords)
        for end in (0, -1):
            tip = Point(line.coords[end])
            if tips[round(tip.x, 1), round(tip.y, 1)] == 1:
                i = int(index.nearest(tip))
                at = known[i].project(tip)
                joint = known[i].interpolate(at).coords[0]
                if 0 < known[i].distance(tip) <= 25 and not _enters(LineString([tip, joint]), shut):
                    cuts.setdefault(i, []).append(at)
                    if joints is not None:
                        joints.append(LineString([tip, joint]))
                    else:
                        coords = [joint, *coords] if end == 0 else [*coords, joint]
        line, number = LineString(coords), len(roads)
        roads.append(line)
        for i in index.query(
            line, predicate="dwithin", distance=0.1
        ):  # one may pass the end of another by a rounding error
            meet = line.intersection(known[i])
            for p in shapely.get_parts(meet if not meet.is_empty else shapely.shortest_line(line, known[i])):
                p = shapely.point_on_surface(p)
                cuts.setdefault(int(i), []).append(known[i].project(p))
                cuts.setdefault(number, []).append(line.project(p))


def _join_loose_ends(
    ways: list[LineString], kinds: list[str], cuts: dict[int, list[float]], within: float, shut: STRtree
) -> list[int]:
    """Lead ways that stop up to `within` metres before another one on to it. Surveys made at different times often meet
    like this, and some lines end exactly on another that has no point there. Land without a path is not led through one of
    the shapes in `shut`. Returns for each line that was added the number of the way that it leads on."""
    added = []
    lines, index = np.array(ways, dtype=object), STRtree(ways)
    tips = coords.tips(lines)
    loose = np.flatnonzero(cKDTree(tips).query_ball_point(tips, 0.6, return_length=True) == 1)
    points = shapely.points(tips[loose])
    k, j = index.query(points, predicate="dwithin", distance=within)
    other = j != loose[k] // 2
    k, j = k[other], j[other]
    gap = shapely.distance(points[k], lines[j])
    k, best = coords.nearest(k, gap)
    for a, b, metres in zip(k, j[best], gap[best]):
        at, kind = lines[b].project(points[a]), kinds[loose[a] // 2]
        joint = LineString([points[a].coords[0], lines[b].interpolate(at).coords[0]])
        if metres >= 0.6 and kind in WILD and kind not in ("beach", "shore") and _enters(joint, shut):
            continue
        cuts.setdefault(int(b), []).append(at)
        if metres >= 0.6:
            ways.append(joint)
            kinds.append(kind)
            added.append(int(loose[a] // 2))
    return added


ROAD_WIDE = 25  # metres: a shorter gap in a clearing is a road that crosses it
BREAK = 60  # metres: up to here a ride that is broken off on the map is taken to go on, over a road or a power line


def _links(rides: np.ndarray, within: float = 150) -> list[LineString]:
    """What is missing where the map breaks rides off at a road, a power line, a bog or another gap: from each loose end
    straight to the one that faces it, within 20 degrees, or over more than 60 m within 5. One walks straight on there, so
    this comes before they are joined to the roads."""
    rides = shapely.get_parts(shapely.line_merge(shapely.union_all(rides)))
    tips = coords.tips(rides)
    long = shapely.length(rides)
    straight = []
    for m in (20, 100):  # the direction of each end, over so many metres
        before = np.stack([np.minimum(m, long / 2), long - np.minimum(m, long / 2)], axis=1).ravel()
        ahead = tips - shapely.get_coordinates(shapely.line_interpolate_point(np.repeat(rides, 2), before))
        straight.append(ahead / np.maximum(np.hypot(*ahead.T), 1e-6)[:, None])
    k, j = STRtree(rides).query(shapely.points(tips), predicate="dwithin", distance=0.6)
    loose = np.bincount(k[j != k // 2], minlength=len(tips)) == 0
    a, b = cKDTree(tips).query_pairs(within, output_type="ndarray").T
    keep = loose[a] & loose[b] & (a // 2 != b // 2)
    a, b = a[keep], b[keep]
    gap = np.hypot(*(tips[b] - tips[a]).T)
    over = (tips[b] - tips[a]) / np.maximum(gap, 1e-6)[:, None]
    near, far = (np.minimum((s[a] * over).sum(1), (s[b] * -over).sum(1)) for s in straight)  # cosines
    facing = np.where(gap <= BREAK, near > 0.94, far > 0.9962)
    done: set[int] = set()
    out = []
    for m in np.argsort(gap):
        pair = {int(a[m]), int(b[m])}
        if facing[m] and not pair & done:
            done |= pair
            out.append(LineString([tips[a[m]], tips[b[m]]]))
    return out


def slopes(lines: np.ndarray) -> np.ndarray:
    """The slope of the steepest 20 m of each line. The heights every 10 m give it within a few per cent."""
    long = shapely.length(lines)
    count = np.ceil(np.maximum(long - 20, 0) / 5).astype(int) + 1
    which = np.repeat(np.arange(len(lines)), count)
    at = np.minimum((np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)) * 5.0, long[which])
    run = np.minimum(20, long)[which]
    a, b = (
        heights(*shapely.get_coordinates(shapely.line_interpolate_point(lines[which], s)).T) for s in (at, at + run)
    )
    out = np.zeros(len(lines))
    np.maximum.at(out, which, np.abs(b - a) / np.maximum(run, 10))
    return out


def _side_slopes(lines: np.ndarray) -> np.ndarray:
    """The slope of the ground across each line, at the steepest of three places."""
    many = np.repeat(lines, 3)
    at = np.tile([0.2, 0.5, 0.8], len(lines)) * shapely.length(many)
    middle = shapely.get_coordinates(shapely.line_interpolate_point(many, at))
    across = coords.heading(many, at, 5)[:, ::-1] * (-1, 1)
    return slopes(shapely.linestrings(np.stack([middle - 10 * across, middle + 10 * across], 1))).reshape(-1, 3).max(1)


def _pieces(line: LineString, cuts=(), longest: float = 100) -> list[LineString]:
    """The line cut at the given distances, and then evenly so that no piece is longer than `longest` metres."""
    marks = [0.0]
    for c in sorted(cuts):
        if marks[-1] + 0.5 <= c <= line.length - 0.5:
            marks.append(c)
    marks.append(line.length)
    out = []
    for a, b in zip(marks, marks[1:]):
        n = max(1, math.ceil((b - a) / longest))
        steps = [a + (b - a) * k / n for k in range(n)] + [b]
        out += [substring(line, s, e) for s, e in zip(steps, steps[1:])]
    return out


def _network(
    zones: list[Zone], places: list[Place], streams: Shapes, crossings: Shapes, woods: Woods, area, walks: Shapes
) -> Network:
    roads, props = _read("roads")
    inside = shapely.covered_by(roads, area)  # beyond the margin nothing can be checked: a road that leads there is cut
    parts, which = shapely.get_parts(shapely.intersection(roads[~inside], area), return_index=True)
    lines = (shapely.get_type_id(parts) == 1) & ~shapely.is_empty(parts)  # an empty one puts the numbers out of step
    parts, which = parts[lines], np.flatnonzero(~inside)[which[lines]]
    ways, props = [*roads[inside], *parts], [props[i] for i in [*np.flatnonzero(inside), *which]]
    kinds = [_way(p) for p in props]
    poi, poi_props = _read("places")
    trails = shapely.intersection(poi[[p["tyypnimi"] in TRAILS for p in poi_props]], area)
    trails = trails[~shapely.is_empty(trails)]
    cuts: dict[int, list[float]] = {}
    for trail in sorted(trails, key=shapely.length, reverse=True):  # many share a path, each with a line of its own
        _add_ways(np.array([trail]), ways, cuts, beside=15)
    kinds += ["path"] * (len(ways) - len(kinds))
    rides = shapely.intersection(_read("rides")[0], area)
    rides = rides[~shapely.is_empty(rides)]
    links, first = _links(rides), len(ways)
    _add_ways(np.array([*rides, *links], dtype=object), ways, cuts, beside=10)
    added = np.array(ways[first:], dtype=object)
    ends = shapely.points([c for link in links for c in link.coords])
    for k, i in zip(
        *STRtree(added).query(ends, predicate="dwithin", distance=0.1)
    ):  # so that a gap has edges of its own
        cuts.setdefault(first + int(i), []).append(added[i].project(ends[k]))
    kinds += ["forest ride"] * (len(ways) - len(kinds))
    osm, before = _layers() / "osm.json", len(ways)
    if osm.exists():
        for kind, extra in witness.soft_ways(osm.read_bytes()).items():
            extra = shapely.intersection(extra, area)
            _add_ways(extra[~shapely.is_empty(extra)], ways, cuts, beside=12)
            kinds += [kind] * (len(ways) - len(kinds))
    after = len(ways)
    bogs, bog_props = _read("wetlands")
    quagmires = bogs[[p["tyyp_tekst"] == "Õõtsik" for p in bog_props]]  # a mat of moss that floats: never led over it
    fens = bogs[[p["tyyp_tekst"] not in ("Raba", "Õõtsik") for p in bog_props]]
    deep = shapely.get_parts(shapely.buffer(shapely.union_all(fens), -FEN / 2))  # without what a way may touch
    deep = deep[~shapely.is_empty(deep)]
    water = np.concatenate([_read("lakes")[0], quagmires])
    yards = _read("yards")[0]
    # Nobody walks over a field, not even a small one that counts as an opening in the forest. Along the ditch at its edge
    # one may.
    fields = _fields().shapes
    shut = np.concatenate([water, shapely.buffer(yards, OFF_YARDS), fields])
    keep_off = STRtree(np.concatenate([shapely.buffer(yards, OFF_YARDS - 0.5), fields, deep]))
    broad = [not fordable(*v) for v in streams.values]
    never = [shapely.buffer(yards, CLOSE), fields, deep, water]
    never += [_read("rivers")[0], shapely.buffer(streams.shapes[broad], 1)]
    never = STRtree(np.concatenate(never))
    day_of: dict[int, str] = {}  # of the ways that only a walk of the owner shows
    for walk, day in sorted(zip(walks.shapes, walks.values), key=lambda v: -v[0].length):
        for part in tracks.unmapped(walk, np.array(ways, dtype=object)):
            joints: list[LineString] = []  # the last metres to the next way, where nobody walked
            _add_ways(np.array([part]), ways, cuts, beside=4, shut=never, joints=joints)
            day_of |= dict.fromkeys(range(len(kinds), len(ways)), day or tracks.UNDATED)
            kinds += ["own track"] * (len(ways) - len(kinds))
            ways += joints
            kinds += ["no path"] * len(joints)
    waters, power, (shore, shore_props), (bare, bare_props) = (
        _read("streams"),
        _read("power"),
        _read("shore"),
        _read("open"),
    )
    clear = shore[[p["tyyp_tekst"] == "Selge" for p in shore_props]]  # else reeds or a quay
    sands = bare[[p["tyyp_tekst"] == "Liivane ala" for p in bare_props]]
    ground = _ground()
    crests = [land.ridges(*ground), land.edges(*ground)]
    crests.append(land.bog_ridges(*ground, bogs, crests[0]))
    high = np.array([float(p.get("nimipinge") or 0) >= 6 for p in power[1]])
    spans = np.array([q for line in shapely.get_parts(power[0][high]) for q in _pieces(line)], dtype=object)
    no_path = np.concatenate([shut, deep])
    banks, swamps = land.dry_banks(land.river_banks(_read("rivers")[0], *waters), *ground)
    swamps = shapely.buffer(swamps, 8, cap_style="flat")  # from the water on, and as far again behind the line
    over_swamps = lambda some: _inside(some, STRtree(some), swamps) > ACROSS  # noqa: E731
    for kind, extra, off, beside in (
        ("beach", land.beaches(shore, sands), water, 10),
        ("shore", land.beaches(clear, sands, sandy=False), water, 10),
        ("ditch bank", land.ditch_banks(*waters), no_path, 10),
        ("power line", land.strips(spans, woods.share(spans)), no_path, 10),
        ("river bank", banks, no_path, 15),
        *(("ridge", some, no_path, 20) for some in crests),
    ):
        _add_ways(land.without(extra, area, off), ways, cuts, beside, None if off is water else keep_off)
        kinds += [kind] * (len(ways) - len(kinds))
    joined = len(ways)
    parents = np.array([*range(joined), *_join_loose_ends(ways, kinds, cuts, 10, keep_off)])
    airy = np.concatenate([bogs, bare])
    natural = lambda some: np.minimum(  # noqa: E731
        woods.share(some) + _inside(some, STRtree(some), airy) / np.maximum(shapely.length(some), 0.1), 1
    )
    wide = np.array([width >= 2 for _, width in streams.values])
    # What ends at a fen may lead on from there, so the fens are a bit smaller here.
    barriers = STRtree(np.concatenate([streams.shapes[wide], _read("rivers")[0], shut, shapely.buffer(deep, -0.5)]))
    level = lambda some: (slopes(some) <= STEEP) & ~over_swamps(some)  # noqa: E731
    # Ridges, banks and the like end in the forest, often a little before the next way.
    follows, soft = (
        np.array([some[WAY_NAMES.index(kind)] for kind in kinds]) for some in (np.isin(WAY_NAMES, WILD), SOFT)
    )
    for line, i, at in land.lead_on(np.array(ways, dtype=object), follows, soft, natural, barriers, level, LEAD_ON):
        ways.append(line), kinds.append("no path")
        cuts.setdefault(i, []).append(at)

    # Links without a path that somebody has kept in the data folder stay, else a loop that uses them could not be found again.
    kept = [
        json.dumps(v["geometry"])
        for file in sorted((DATA / "links").glob("*.geojson"))
        for v in json.loads(file.read_bytes())["features"]
    ]
    if kept:
        kept = shapely.from_geojson(kept)
        kept = np.delete(kept, barriers.query(kept, predicate="intersects")[0])
        kept = kept[~over_swamps(kept)]
        _add_ways(kept, ways, cuts, beside=2, shut=barriers)
        kinds += ["no path"] * (len(ways) - len(kinds))

    nodes: list[tuple[float, float]] = []
    cells: dict[tuple[int, int], list[int]] = {}
    seen: set[tuple[int, int]] = set()
    ends, lines, source = [], [], []

    def node(x, y):
        """The node at this point; two points less than 0.6 m apart are one."""
        column, row = round(x), round(y)
        for cell in ((column + i, row + j) for i in (0, -1, 1) for j in (0, -1, 1)):
            for k in cells.get(cell, ()):
                if math.hypot(nodes[k][0] - x, nodes[k][1] - y) < 0.6:
                    return k
        cells.setdefault((column, row), []).append(len(nodes))
        nodes.append((x, y))
        return len(nodes) - 1

    def add(line, i):
        if not line.length:
            return
        a, b = node(*line.coords[0]), node(*line.coords[-1])
        if a == b or (min(a, b), max(a, b)) in seen:  # a ring, or a second way between two nodes: needs a node inside
            if (
                line.length < 0.7
            ):  # but not if it is that short; two nodes that only such a piece joins would else fall apart
                return
            add(substring(line, 0, line.length / 2), i)
            add(substring(line, line.length / 2, line.length), i)
            return
        seen.add((min(a, b), max(a, b)))
        ends.append((a, b)), lines.append(line), source.append(i)

    for i, way in enumerate(ways):
        for piece in _pieces(way, cuts.get(i, ())):
            add(piece, i)

    def usable():
        """The network so far, and which of its pieces one walks on. No loop goes up to a state road: ways that meet there need
        a link before it."""
        kind, pairs = np.array([WAY_NAMES.index(kinds[i]) for i in source]), np.array(ends)
        by_the_sea = np.isin(kind, [WAY_NAMES.index("beach"), WAY_NAMES.index("shore")])  # it is the edge of the land
        drawn = np.array(lines, dtype=object)
        soft = SOFT[kind] & (by_the_sea | (natural(drawn) >= 0.5)) & ~np.isin(pairs, pairs[MAJOR[kind]]).any(1)
        return np.array(nodes), pairs, drawn, soft

    for a, b in land.short_cuts(*usable(), natural, barriers, level, SHORT_CUT):
        ways.append(LineString([nodes[a], nodes[b]])), kinds.append("no path")
        for piece in _pieces(ways[-1]):
            add(piece, len(ways) - 1)
    lines, source, m = np.array(lines, dtype=object), np.array(source), len(lines)
    length, index = shapely.length(lines), STRtree(lines)

    way = np.array([WAY_NAMES.index(k) for k in kinds])[source]
    hard = [i for i, k in enumerate(kinds[: len(props)]) if not SOFT[WAY_NAMES.index(k)]]
    late = np.flatnonzero((source >= len(props)) & (length > 15))  # trails and rides, but not where they only cross
    spots = shapely.line_interpolate_point(
        np.repeat(lines[late], 3), np.tile([0.2, 0.5, 0.8], len(late)), normalized=True
    )
    (_, road), gap = STRtree([ways[i] for i in hard]).query_nearest(spots, return_distance=True, all_matches=False)
    for e, r, on in zip(late, road[1::3], (gap.reshape(-1, 3) <= 3).all(1)):
        if on:  # a marked trail runs on this road for a short while: it is the road and not a path
            way[e] = WAY_NAMES.index(kinds[hard[r]])
    marked = _inside(lines, index, shapely.get_parts(shapely.union_all(shapely.buffer(trails, 20)))) / length
    more = [{}] * (len(ways) - len(props))  # trails and rides have no properties of a road
    numbered = np.array([bool(p.get("tee")) for p in props + more])[source]
    own = np.array([p.get("tyyp_tekst", "Rada") in ("Muu tee", "Rada") for p in props + more])[source]
    in_yard = _inside(lines, index, yards)
    bits = np.zeros(m, dtype=np.int64)
    for i, z in enumerate(zones):
        bits |= np.where(_inside(lines, index, np.array([z.shape])) > 1, np.int64(1) << i, 0)
    parcels, parcel_props = _read("parcels")
    private = parcels[[p["omvorm"] == "Eraomand" for p in parcel_props]]

    ford = np.zeros(m, dtype=np.int8)
    natural = np.flatnonzero(SOFT[way])  # bigger roads have bridges, mapped or not
    i, j = streams.index.query(lines[natural], predicate="intersects")
    spots, k = shapely.get_parts(shapely.intersection(lines[natural[i]], streams.shapes[j]), return_index=True)
    spots, e, s = shapely.point_on_surface(spots), natural[i[k]], j[k]  # a way can meet one ditch more than once
    dry = bridged(streams, crossings, spots, s)
    wild = np.isin(way, [WAY_NAMES.index(w) for w in WILD])
    # Drawn with no eye for water.
    guess = wild | np.isin(way, [WAY_NAMES.index(w) for w in ("own track", "forest ride")])
    # Where a marked trail crosses a small ditch one gets over, by a bridge that no map has or without one: on the way that it runs on, not
    # on land beside it.
    trail = _got_over(trails, streams, spots, s) & (~guess | ~wild & (marked >= 0.5))[e]
    fords: list[tuple[float, ...]] = [()] * m
    for at in np.flatnonzero(~dry):
        kind, width = streams.values[s[at]]
        width = 8 if kind == "river" else width
        if width < 2 and trail[at]:
            continue
        ford[e[at]] = max(ford[e[at]], width)
        if width >= 2:
            fords[e[at]] = (*fords[e[at]], float(lines[e[at]].project(spots[at])))
    walked = tracks.dates(lines, walks.values, walks.shapes)
    walked = np.where(walked == "", np.array([day_of.get(i, "") for i in range(len(ways))])[source], walked)
    ponds, meets, (broad, _) = np.zeros(m, bool), np.zeros(m, bool), _read("rivers")
    ponds[index.query(water, predicate="intersects")[1]] = True
    middle = STRtree(broad).query(spots, predicate="intersects")[0]
    meets[e[middle]] = True  # it gets over the river, on a bridge or as `ford` says
    along = (_inside(lines, index, np.concatenate([broad, water])) > 3) & ~meets  # else it runs in the water
    over = crossings.shapes[leads_over(crossings.shapes, STRtree(np.concatenate([broad, water])))]
    along[index.query(over, predicate="dwithin", distance=12)[1]] = False
    ford[SOFT[way] & along | guess & ponds] = 8

    sights = [k for k, p in enumerate(places) if p.kind == "sight"]
    near: list[list[int]] = [[] for _ in range(m)]
    for e, k in zip(*STRtree([Point(places[k].x, places[k].y) for k in sights]).query(lines, "dwithin", 80)):
        near[e].append(sights[k])
    share = lambda shapes: np.minimum(_inside(lines, index, shapes) / length, 1)  # noqa: E731
    soft, gap = np.flatnonzero(SOFT[way]), np.full(m, np.nan)
    known, asphalt, graded = (
        witness.compare(lines, osm.read_bytes()) if osm.exists() else (np.full(m, np.nan), np.zeros(m), np.zeros(m))
    )
    broken, linked = (  # most of the way is such a gap: it may lead on to a road over a few metres more
        _inside(lines, index, np.array([k.buffer(1.5) for k in links if k.length > gap_], dtype=object)) > 0.5 * length
        for gap_ in (BREAK, ROAD_WIDE)
    )
    for road in json.loads(_owner() or '{"earth": []}')["earth"]:
        told = LineString(np.c_[coords.x_y(*np.array(road["line"]).T)]).buffer(12)
        asphalt[i := index.query(told, predicate="contains")] = graded[i] = 0
    grade = slopes(lines)
    which, _, on = tracks.follow(lines, np.concatenate(crests), 20)
    high = np.bincount(which[on >= 0], minlength=m) / np.bincount(which, minlength=m)
    islands = shapely.buffer(
        shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.line_merge(shapely.union_all(shore))))), 15
    )
    near_yard, wet_feet = np.zeros(m, bool), np.zeros(m, bool)
    near_yard[index.query(yards, predicate="dwithin", distance=OFF_YARDS)[1]] = True
    for shapes in (streams.shapes, broad, water):
        wet_feet[index.query(shapes, predicate="intersects")[1]] = True
    bank = np.flatnonzero(way == WAY_NAMES.index("river bank"))
    grade[bank] = np.maximum(grade[bank], _side_slopes(lines[bank]))
    gap[soft] = witness.gaps(lines[soft], source[soft], DATA / "trees")
    named = [p.get("karto_nimi") or p.get("nimetus") or "" for p in [*props, *more]]
    return Network(
        nodes=np.array(nodes),
        ends=np.array(ends, dtype=np.int32),
        lines=lines,
        way=way,
        road=[named[i] for i in source],
        open=~(own & ~numbered & (marked < 0.5) & (in_yard > np.minimum(15, 0.5 * length))),
        behind=(way == WAY_NAMES.index("forest ride")) & (marked < 0.9) & (walked == "") & near_yard,
        needed=near_yard | wet_feet,
        yard=np.where(MAJOR[way], 0, in_yard),
        numbered=numbered,
        zones=bits,
        marked=np.minimum(marked, 1),
        private=share(private),
        wet=share(bogs),
        fen=_inside(lines, index, fens),
        bare=share(bare),
        field=share(fields),
        forest=woods.share(lines),
        ford=ford,
        fords=fords,
        sights=[tuple(v) for v in near],
        known=known,
        hard=asphalt,
        gap=gap,
        alone=(source >= before) & (source < after),
        official=np.r_[parents, np.full(len(ways) - len(parents), len(ways))][source] < len(props),
        linked=linked,
        graded=graded,
        grade=grade,
        broken=broken,
        walked=walked,
        own=way == WAY_NAMES.index("own track"),
        high=np.where(way == WAY_NAMES.index("ridge"), 1, np.where(SOFT[way], high, 0)),
        island=share(islands) > 0.5,
    )


def build(tracks_file: Path | None = None) -> Park:
    """Make the park from the downloaded layers and the owner's tracks."""
    walks = Shapes(*tracks.load(tracks_file or DATA / "tracks.geojson")[::-1])
    outline = shapely.union_all(_read("outline")[0])
    streams, stream_props = _read("streams")
    real = [p["laius_tekst"] != "Torus" for p in stream_props]  # Torus: in a pipe
    streams = Shapes(
        streams[real],
        [
            (STREAM_KINDS.get(p["tyyp_tekst"], "stream"), STREAM_WIDTHS.get(p["laius_tekst"], 8))
            for p, keep in zip(stream_props, real)
            if keep
        ],
    )
    structures, kinds = _read("structures")
    foot = np.array([p["tyyp_tekst"] == "Purre" for p in kinds])
    poi, poi_props = _read("places")
    bridges = poi[[p["tyypnimi"] == "sild" for p in poi_props]]
    osm = _layers() / "osm.json"
    more = witness.bridges(osm.read_bytes()) if osm.exists() else []
    crossings = np.concatenate([_read("culverts")[0], structures[foot], bridges, more])
    parcels, parcel_props = _read("parcels")
    layer = lambda name: Shapes((s := _read(name)[0]), [name] * len(s))  # noqa: E731
    crossings, zones, places = Shapes(crossings, [""] * len(crossings)), _zones(), _places(outline.buffer(MARGIN))
    woods = _woods(outline.buffer(MARGIN))
    return Park(
        dates={n: v["date"] for n, v in _index().items()},
        outline=outline,
        zones=zones,
        places=places,
        network=_network(zones, places, streams, crossings, woods, outline.buffer(MARGIN), walks),
        parcels=Shapes(parcels, [(OWNERS.get(p["omvorm"], "other"), p["tunnus"]) for p in parcel_props]),
        yards=layer("yards"),
        wetlands=_wetlands(),
        woods=woods,
        streams=streams,
        crossings=crossings,
        barriers=Shapes(structures[~foot], [""] * int((~foot).sum())),
        water=_water(),
        fields=_fields(),
        walks=walks,
        owner=_owner(),
    )


def _water() -> Shapes:
    shapes, names = [], []
    for layer, usual in (("rivers", "a river"), ("lakes", "a lake"), ("wetlands", "a quagmire")):
        for shape, p in zip(*_read(layer)):
            if layer != "wetlands" or p["tyyp_tekst"] == "Õõtsik":
                shapes.append(shape), names.append(p.get("nimetus") or usual)
    return Shapes(np.array(shapes, dtype=object), names)


def _wetlands() -> Shapes:
    """The bogs with their kinds, each in one piece: the map cuts them where the trees on them change."""
    shapes, props = _read("wetlands")
    kinds, out = np.array([WETLANDS.get(p["tyyp_tekst"], "wetland") for p in props], dtype=object), []
    for kind in dict.fromkeys(kinds):
        out += [(shape, kind) for shape in shapely.get_parts(shapely.union_all(shapes[kinds == kind]))]
    return Shapes(np.array([shape for shape, _ in out], dtype=object), [kind for _, kind in out])


def _fields() -> Shapes:
    """The fields without a strip of 3 m along their edges: beside the ditch there one may walk."""
    shapes = shapely.buffer(_read("fields")[0], -3)
    shapes = shapes[~shapely.is_empty(shapes)]
    return Shapes(shapes, [""] * len(shapes))


def fordable(kind: str, width: float) -> bool:
    """Whether one gets over some water without a bridge, also when it is high."""
    return kind != "river" and width < WADE


def leads_over(crossings: np.ndarray, water: STRtree) -> np.ndarray:
    """For each bridge, footbridge or culvert whether it leads over one of some shapes of water, not only past it. One that is drawn as a
    point may stand 12 m beside it."""
    out = np.zeros(len(crossings), bool)
    for lines, within in ((True, 3), (False, 12)):
        some = np.flatnonzero((shapely.get_type_id(crossings) != 0) == lines)
        out[some[water.query(crossings[some], predicate="dwithin", distance=within)[0]]] = True
    return out


def bridged(streams: Shapes, crossings: Shapes, spots: np.ndarray, which: np.ndarray) -> np.ndarray:
    """For each spot on a stream (`which` has its number) whether a bridge, footbridge or culvert leads over that stream within 12 m. The
    culvert of a ditch that runs beside a river, or into it, is no way over the river."""
    out = np.zeros(len(spots), bool)
    a, b = crossings.index.query(spots, predicate="dwithin", distance=12)
    if len(a):
        some, stream = crossings.shapes[b], streams.shapes[np.asarray(which)[a]]
        nearest = streams.index.query_nearest(some, return_distance=True, all_matches=False)[1]
        out[a[(shapely.distance(some, stream) <= nearest + 3) | (shapely.get_type_id(some) == 0)]] = True
    return out


def _got_over(lines: np.ndarray, streams: Shapes, spots: np.ndarray, which: np.ndarray) -> np.ndarray:
    """For each spot on a stream (`which` has its number) whether one of the lines crosses the same stream within 25 m."""
    out = np.zeros(len(spots), bool)
    i, j = streams.index.query(lines, predicate="intersects") if len(lines) else (np.array([], int),) * 2
    there, k = shapely.get_parts(shapely.intersection(np.asarray(lines)[i], streams.shapes[j]), return_index=True)
    a, b = STRtree(there).query(spots, predicate="dwithin", distance=25)
    out[a[j[k[b]] == which[a]]] = True
    return out


# ---------------------------------------------------------------------------------------------------- load


IDLE = 600  # seconds after the last question or renewal, after which the park leaves the memory
_state = {"park": None, "stamp": None, "heights": None, "error": "", "thread": None, "users": 0, "timer": None}
_loading, _counting, _renewing = threading.Lock(), threading.Lock(), threading.Lock()


@contextlib.contextmanager
def in_use():
    """Whoever asks something or renews the map is in here. Ten minutes after the last of them is done the park leaves the memory, because
    agents keep a server for days and ask it now and then. The next question reads it again, which takes about a second."""
    with _counting:
        _state["users"] += 1
        if _state["timer"]:
            _state["timer"].cancel()
    try:
        yield
    finally:
        with _counting:
            _state["users"] -= 1
            if not _state["users"]:
                timer = _state["timer"] = threading.Timer(IDLE, lambda: _give_back(timer))
                timer.daemon = True
                timer.start()


def _give_back(timer) -> None:
    """Give back the memory of the park, of what was worked out for it, and of the heights, unless somebody has come since the timer was
    set: then another one is running, or will."""
    with _counting:
        if _state["users"] or _state["timer"] is not timer:
            return
        with _loading:
            _state.update(park=None, stamp=None, heights=None)
    _units.cache_clear()
    gc.collect()
    with contextlib.suppress(AttributeError, OSError):  # not every system can take back what Python has freed
        ctypes.CDLL(None).malloc_trim(0)


def _packed(park: Park) -> bytes:
    return pickle.dumps((FORMAT, park), protocol=pickle.HIGHEST_PROTOCOL)


def _save(park: Park) -> None:
    _write(DATA / "park.pickle", _packed(park))


def _saved(file: Path) -> tuple[int | None, Park | None]:
    """The version of this program that built the park, and the park; nothing if an older one wrote it."""
    with contextlib.suppress(Exception):
        return pickle.loads(file.read_bytes())
    return None, None


def renew(everything: bool = False, pause: float = 0) -> bool:
    """Start a refresh in the background. False if one is running or began less than `pause` seconds ago."""

    def work():
        try:
            with in_use():
                _state["error"] = "; ".join(refresh(everything).values())
        except Exception as e:  # told by park_data; the old copy stays in use
            _state["error"] = f"{type(e).__name__}: {e}"

    with _renewing:
        if renewal():
            return False
        with contextlib.suppress(FileNotFoundError):
            if time.time() - (DATA / "last-attempt").stat().st_mtime < pause:
                return False
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "last-attempt").touch()
        _state["thread"] = threading.Thread(target=work, daemon=True, name="refresh")
        _state["thread"].start()
    return True


def renewal() -> threading.Thread | None:
    """The renewal that is running now, if there is one."""
    return _state["thread"] if _state["thread"] and _state["thread"].is_alive() else None


def load() -> Park:
    """The park, read again if another process renewed it. Starts a renewal in the background when it is a week old, or
    when the second source is still missing."""
    with _loading:
        file = DATA / "park.pickle"
        if not file.exists():
            renew(pause=60)
            raise NotReady(
                "The park data is being downloaded for the first time, which takes about a minute. Call again "
                "then." + (f" The last attempt failed: {_state['error']}" if _state["error"] else "")
            )
        stamp = file.stat().st_mtime_ns
        if stamp != _state["stamp"]:
            _keep_private()
            made_by, park = _saved(file)
            if made_by != FORMAT:
                needed = [*(f"{n}.geojson" for n in LAYERS), "heights.npz"]
                if missing := [n for n in needed if not (_layers() / n).exists()]:  # new in this version, or lost
                    renew(pause=60)
                    raise NotReady(
                        f"Map layers are missing and are being downloaded: {', '.join(missing)}. Call again in two minutes."
                        + (f" The last attempt failed: {_state['error']}" if _state["error"] else "")
                    )
                with _alone():  # no two at once, and not while a layer is replaced
                    stamp = file.stat().st_mtime_ns
                    made_by, park = _saved(file)  # another process may have done it meanwhile
                    if made_by != FORMAT:
                        park = build()
                        _save(park)
                        stamp = file.stat().st_mtime_ns
            _state.update(park=park, stamp=stamp)
        park = _state["park"]
        if dt.date.today() - dt.date.fromisoformat(park.date) >= RENEW_AFTER or not park.complete or _behind():
            renew(pause=RETRY_AFTER)
        return park


def last_error() -> str:
    return _state["error"]


def _grid() -> tuple[np.ndarray, int, int]:
    """The height of the ground every 10 m, in decimetres, and the west and north edge of the grid."""
    file, kept = _layers() / "heights.npz", _state["heights"]
    if kept is None or kept[0] != file.stat().st_mtime_ns:  # another one may have been downloaded
        stamp = file.stat().st_mtime_ns
        with np.load(file) as f:
            kept = _state["heights"] = stamp, (f["grid"], int(f["west"]), int(f["north"]))
    return kept[1]


def _ground() -> tuple[np.ndarray, int, int]:
    """The same in metres."""
    grid, west, north = _grid()
    return grid.astype(np.float32) / 10, west, north


def heights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ground height in metres at each point."""
    grid, west, north = _grid()
    row = np.clip(((north - y) // 10).astype(int), 0, grid.shape[0] - 1)
    column = np.clip(((x - west) // 10).astype(int), 0, grid.shape[1] - 1)
    return grid[row, column] / 10
