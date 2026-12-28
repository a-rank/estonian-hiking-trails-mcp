"""Finds routes on the network of ways: through given points, or new ones past sights."""

from __future__ import annotations

import contextlib
import datetime as dt
import functools
import hashlib
import json
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from . import coords, loops
from .loops import steps, trail
from .park import DATA, MAJOR, ROADS, SHORT_CUT, SOFT, WADE, WAY_NAMES, WILD, Park, Place, _write

SNAP = 300  # metres from a given point to the nearest way
MARKED, WALKED, PRIVATE, LOUD = 0.25, 0.75, 0.125, 0.25  # search only: how much dearer such ways are, see `prices`
# Search only: how much longer a path or earth road looks that only one map shows, and a clearing: it may be gone, or
# grown over. And the ways that only OpenStreetMap has, because the base map shows nothing there.
DOUBT, GROWN_OVER, NOT_ON_THE_MAP = 1.25, 1.4, 1.3
TOLL = 3000.0  # plot only: metres of detour that it is worth to keep off each point of the way already walked
FIRST = 400  # turning points tried in one search, shared by all starts
SEEDS = 80  # so many of the loops found there are made better at most, each time that it looks
HOPELESS = 4  # after so many loops through one point that can't keep the rules, and none that can, it is left
ROUNDS = (
    3  # how often it goes on beside the loops that it has chosen: a fourth time and more seeds found nothing better
)
STARTS = 100  # at most so many starts in one search, if the user names none
MEETINGS = 8  # routes made with each turning point and each of the two ways there
SAME_SPOT = 7.5  # metres: closer than that a route is back on its own path
JUMPS = 3  # ditches and streams of 2 to 4 m with no bridge on one route, at most
SAME_DITCH = 25  # metres along the way: closer crossings are one jump
PINCH = 25  # the same in the search: one junction, passed twice on two of its ways, is no good either
CAR_WALK = 500  # metres from the car to a loop, at most, if the tool picks the spot
CAR_NEAR = 3000  # metres from a named place to the car, at most
NEAR = 3000  # the same to a point of the loop from which the search begins
NEAR_SPOT = 300  # metres from a spot where the owner would begin to the place on the loop where it begins then
DOOR = 100  # metres by way from an asphalt road at which a loop can begin
NEARNESS = 4  # a loop that was asked for near a place loses this many points for each km that it stays away from it
SQUARE = 0.6  # a loop that looks more like rectangles than this is not offered, see _square
HOOKS = 0.3  # nor one with a larger share in hooks, see loops.hooks: most good loops have less
HARD_RUN = 300  # metres of asphalt or gravel at a time, past a house or over a bridge
ACROSS = 30  # and where there is neither: a road that is crossed, a bit farther along on the other side
HARD = 0.1  # the most of a loop that is such ground
OTHER = 0.15  # the most of a loop on all other ground: that, and paths over open land and through yards
SIGHTS = 8  # so many sights at most count for a route
SPREAD = 1.0  # points that a further route in the same place loses, so that the answer shows several places
ROUND_YARDS = (
    50  # metres of detour on the way to a loop that a metre through a yard is worth; a tenth on a registered road
)
PLACE = 300  # metres: two routes are in one place if a third of the later or half of the earlier is closer than that
PACK = 2.0**21  # see Graph.tree


class NoRoute(ValueError):
    """There is no such route. The message says why and what to change."""


@dataclass
class Route:
    id: str
    name: str
    via: list[str]
    line: LineString  # EPSG:3301
    access: dict | None = None  # the way from a stop or the car to the start: place, metres, off_forest_ways, points
    car: tuple[float, float] | None = None  # where the car stands, EPSG:3301
    remark: str = ""  # what the check should tell about where the line comes from
    score: float = 0.0  # how good the search finds it; not saved
    was: str = ""  # the id of the route that this one was made from, if there is one; not saved
    nodes: tuple[int, ...] = ()  # of a loop that was just found: its points on the network

    @property
    def is_loop(self) -> bool:
        return Point(self.line.coords[0]).distance(Point(self.line.coords[-1])) < 50


def pinched(line: LineString, within: float = PINCH) -> bool:
    """Whether a route comes within 25 m of its own path, though it was elsewhere for 60 m or more: on the ground that is one
    junction, passed twice. The two sides of a corner do not count, unless it is so sharp (less than 18 degrees) that one walks
    there and back."""
    at = np.arange(0, line.length, min(10.0, within / 2))
    spots = coords.along(line, at)
    i, j = cKDTree(spots).query_pairs(within, output_type="ndarray").T
    apart = at[j] - at[i]
    if np.hypot(*(spots[0] - np.array(line.coords[-1]))) < SAME_SPOT:
        apart = np.minimum(apart, line.length - apart)
    return bool(((apart > 60) & (np.hypot(*(spots[i] - spots[j]).T) < 0.16 * apart)).any())


def same_ground(line: LineString) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a route is on ground that it has passed before: of points every 5 m the metres then, at the nearest such place,
    the metres now, and how far it is from there. To turn round on the spot and go back counts from the first metres; a corner
    of 18 degrees or more does not, nor the place where a loop closes."""
    at = np.arange(2.5, line.length, 5.0)
    spots = shapely.points(coords.along(line, at))
    pieces, begin = coords.legs(line)
    j, k = shapely.STRtree(pieces).query(spots, predicate="dwithin", distance=SAME_SPOT)
    then, gap = begin[k] + shapely.line_locate_point(pieces[k], spots[j]), shapely.distance(pieces[k], spots[j])
    apart = at[j] - then
    if (open_ := Point(line.coords[0]).distance(Point(line.coords[-1]))) < SAME_SPOT:
        apart = np.minimum(apart, then + line.length - at[j] + open_)  # the short way round
    back = (apart > 1) & (gap < 0.16 * apart)  # else it is the same leg, the next one, or the first one of a loop
    j, then, gap = j[back], then[back], gap[back]
    now, best = coords.nearest(j, gap)
    return then[best], at[now], gap[best]


def walked_again(line: LineString) -> float:
    """The share of a route on ground that it has passed before."""
    return min(1.0, 5 * len(same_ground(line)[1]) / line.length)


def meets_itself(line: LineString, least: float = 20) -> list[tuple[float, float, float]]:
    """Where a route comes back to its own path: metres at the first time, metres now, and for how long, which is 0 for a
    crossing. The start of a loop is one place. The check tells of what is `least` metres long, and the search drops routes with half of
    that, because points every few metres do not tell exactly."""
    first, again, gap = same_ground(line)
    whole = line.length if Point(line.coords[0]).distance(Point(line.coords[-1])) < 50 else np.inf
    out = []
    for run in np.split(np.arange(len(again)), np.flatnonzero(np.diff(again) > 12) + 1):
        a, b = first[run], again[run]
        if len(run) and (metres := float(b[-1] - b[0]) + 5) >= least:
            out.append((float(a.min()), float(b.mean()), metres))
        elif len(run) and np.minimum(b - a, a + whole - b).min() > 60:  # else a sharp corner, or the start
            k = np.argmin(gap[run])
            out.append((float(a[k]), float(b[k]), 0.0))
    if not out and not line.is_simple:  # it is too short a time beside itself for points every few metres
        pieces, begin = coords.legs(line)
        tips = shapely.points([line.coords[0], line.coords[-1]])
        for a, b in zip(*shapely.STRtree(pieces).query(pieces, predicate="intersects")):
            p = shapely.point_on_surface(pieces[a].intersection(pieces[b]))
            if b > a + 1 and not (a == 0 and b == len(pieces) - 1 and shapely.distance(tips, p).max() < 0.5):
                then, now = float(begin[a] + pieces[a].project(p)), float(begin[b] + pieces[b].project(p))
                if min(now - then, then + whole - now) > 1:  # else a knot, tied by rounding points a few cm apart
                    out.append((then, now, 0.0))
    return sorted(out)


class _Ways:
    """Ways between `size` points as a sparse matrix, each from a to b and back, and trees of the cheapest ones."""

    def __init__(self, a: np.ndarray, b: np.ndarray, cost: np.ndarray, length: np.ndarray, size: int):
        rows, columns, self.size = np.r_[a, b], np.r_[b, a], size
        order = np.lexsort((columns, rows))
        self.rows, self.columns, self.which = rows[order], columns[order], order % len(a)  # `which` way each step is
        self.starts = np.r_[0, np.cumsum(np.bincount(rows, minlength=size))]
        self.cost, self.length = cost[self.which], length[self.which]
        # Cost and length travel in one number, the cost in its high digits and the length in its low ones, so that one
        # run gives both. Decimetres of up to 200 km fit in the low 21 bits, and the sum stays exact in a float.
        self.weights = np.round(self.cost * 10) * PACK + np.round(self.length * 10)

    def _matrix(self, weights):
        return csr_matrix((weights, self.columns, self.starts), shape=(self.size, self.size))

    @staticmethod
    def _unpack(packed) -> tuple[np.ndarray, np.ndarray]:
        reached = np.isfinite(packed)
        cost, length = np.divmod(np.where(reached, packed, 0), PACK)
        return np.where(reached, cost / 10, np.inf), np.where(reached, length / 10, np.inf)

    def tree(self, sources, limit: float = np.inf, shut: list[int] = (), toll: float = np.inf):
        """Cheapest ways from each source: cost, length in metres, and the node before each node. A step to or from a
        `shut` node costs `toll` more; without a toll there is none."""
        weights = self.weights
        if len(shut):
            closed = np.zeros(self.size, dtype=bool)
            closed[shut] = True
            weights = np.where(closed[self.rows] | closed[self.columns], weights + toll * 10 * PACK, weights)
        packed, before = dijkstra(
            self._matrix(weights), indices=sources, limit=limit * 10 * PACK, return_predecessors=True
        )
        return *self._unpack(packed), before


class Graph(_Ways):
    """Some of the ways of the network, with a cost for each. Points snap only to its largest connected part."""

    def __init__(self, net, use: np.ndarray, cost: np.ndarray):
        e = np.flatnonzero(use)
        a, b = net.ends[e].T
        super().__init__(a, b, cost[e], net.length[e], len(net.nodes))
        self.net, self.use, self.cost, self.edges = net, use, cost, e[self.which]
        _, self.part = connected_components(self._matrix(self.weights), directed=False)
        self.nodes = np.flatnonzero(self.part == np.bincount(self.part[a], net.length[e]).argmax())
        self.near = cKDTree(net.nodes[self.nodes])

    @functools.cached_property
    def block(self) -> np.ndarray:
        """For each edge the number of its block, or -1. Any two edges of a block lie on a loop that passes no point
        twice; dead ends and single links between blocks lie on none. (Tarjan's algorithm, without recursion.)"""
        n = len(self.net.nodes)
        use = loops.without_dead_ends(self.net.ends, self.use, n)
        keep = use[self.edges]
        rows, columns, edges = self.rows[keep], self.columns[keep].tolist(), self.edges[keep].tolist()
        first = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].tolist()
        after, block, number, clock = first[1:], np.full(len(use), -1), 0, 0
        seen, low = [0] * n, [0] * n  # when a node was first seen, and the earliest node that its branch leads back to
        for root in np.unique(rows).tolist():
            if seen[root]:
                continue
            clock += 1
            seen[root] = low[root] = clock
            path, waiting = [(root, -1)], []
            while path:
                v, came = path[-1]
                if first[v] < after[v]:
                    w, e = columns[first[v]], edges[first[v]]
                    first[v] += 1
                    if e == came:
                        continue
                    if not seen[w]:
                        clock += 1
                        seen[w] = low[w] = clock
                        path.append((w, e)), waiting.append(e)
                    elif seen[w] < seen[v]:
                        low[v] = min(low[v], seen[w])
                        waiting.append(e)
                    continue
                path.pop()
                if path:
                    u = path[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] >= seen[u]:  # no way round u leads out of this branch: a block is complete
                        cut = len(waiting) - 1 - waiting[::-1].index(came)
                        if len(waiting) - cut > 1:
                            block[waiting[cut:]] = number
                            number += 1
                        del waiting[cut:]
        return block

    def rings(self, least: float) -> list[np.ndarray]:
        """The nodes where a loop can start: of each block with at least `least` metres of ways."""
        e = np.flatnonzero(self.block >= 0)
        size = np.bincount(self.block[e], self.net.length[e])
        return [np.unique(self.net.ends[e[self.block[e] == b]]) for b in np.flatnonzero(size >= least)]

    def joined(self, goals: np.ndarray) -> np.ndarray:
        """The nodes from which one gets to one of the `goals`, and these themselves."""
        return np.flatnonzero(np.isin(self.part, self.part[goals]))

    def snap(self, x: float, y: float, within: float = SNAP) -> tuple[int | None, float]:
        """The nearest node of the open network, and how far it is."""
        distance, i = self.near.query((x, y))
        return (int(self.nodes[i]) if distance <= within else None), float(distance)

    def nearest(self, sources, limit: float):
        """For each node the way from the nearest source: cost, length, the node before it, and that source."""
        packed, before, source = dijkstra(
            self._matrix(self.weights),
            indices=sources,
            limit=limit * 10 * PACK,
            return_predecessors=True,
            min_only=True,
        )
        return *self._unpack(packed), before, source


_making = threading.Lock()


def _unsure(net) -> np.ndarray:
    """How many times longer a way looks that only one map shows, or that the base map lacks."""
    return np.where(net.sure > 0, 1, np.where(net.way == RIDE, GROWN_OVER, DOUBT)) * np.where(
        net.alone, NOT_ON_THE_MAP, 1
    )


def prices(net) -> np.ndarray:
    """What the ways cost in a search, and in the score of what it finds: the ground, and whether one can be sure of it. Marked trails, ways
    that the owner has walked before, private land and the noise of a main road make it dearer, because a route is to be new, and quiet."""
    if "prices" not in vars(net):
        old = (net.walked != "") & (net.way != OWN)  # an own track is no map's, and earns nothing to begin with
        more = MARKED * net.marked + WALKED * old + PRIVATE * net.private + LOUD * net.loud
        net.prices = net.cost * _unsure(net) * (1 + more)
    return net.prices


def closed_zones(park: Park, day: dt.date | None) -> int:
    """The ban zones that are closed on a day, or with no day at any time of the year, as bits for `graph`."""
    return sum(1 << i for i, z in enumerate(park.zones) if z.closed_on(day))


def graph(park: Park, shut: int | None, kind: str, area: coords.Bounds | None = None, wild: bool = True) -> Graph:
    """The ways that a route may use. `shut` has the ban zones to keep out of; usually none, because the user decides
    about them. With an area only the ways entirely in it. Unless `wild`, only ways that a map has or the owner walked. Never
    over a river without a bridge, nor over a field where the official map has no way, nor along a clearing behind a house; and through
    a fen only on a road or path.

    "any": all of them, also through a fen, for a route through given points. "search", for loops: forest ways and land that one can follow, roads and
    paths of the official map past houses and over open land, and asphalt and gravel that no state road is, at their price. "forest":
    only the first of these. These two stay in the park and on one side of the major asphalt roads. Marked trails, ways without a second
    source and those that the base map lacks look longer than they are. "access": all, for the way from a stop to a route.
    """
    closed = shut or 0
    graphs, key = vars(park).setdefault("graphs", {}), (closed, kind, area, wild)  # they go when the park goes
    with _making:
        if key not in graphs:
            # Areas differ, and are quick to make again. Of the others there are few, unless closed zones are to be kept out of.
            for old in [k for k in graphs if k[2]] or list(graphs)[:-3]:
                del graphs[old]
            net = park.network
            use = ~net.behind & net.off_fields & (net.zones & closed == 0) & (net.ford < WADE)
            if kind == "access" or not wild:
                use &= ~LAND[net.way]
            if kind != "any":  # a fen with no road or path ends every try
                use &= ~net.soaked
            if not wild:  # where the map breaks a clearing off, only the land goes on
                use &= ~net.linked | (net.walked != "")
            if kind == "forest":
                use &= net.good
            if kind == "search":
                use &= net.good | net.official & SOFT[net.way] & ~net.gravelled | net.surfaced & ~MAJOR[net.way]
            if kind in ("search", "forest"):
                use &= park.within & park.quiet & ~net.island
            if area:
                use &= area.holds(*net.nodes.T)[net.ends].all(1)
                if not use.any():
                    raise NoRoute(f"No loop of this length: Lahemaa has no forest ways {area}. Try a larger part.")
            cost = (
                net.length * (2.0 - net.good) + ROUND_YARDS * np.where(net.numbered, 0.1, 1) * net.yard
                if kind == "access"
                else net.cost * _unsure(net) * np.where(net.surfaced, 4, 1)  # as little of it as there can be
                + np.where(park.quiet, 0, 800)  # crossing a major road is worth a detour of 800 m
                if kind == "any"
                else prices(net)
            )
            graphs[key] = Graph(net, use, cost)
        return graphs[key]


def as_links(park: Park, use: np.ndarray, cost: np.ndarray, also: Collection[int] = ()) -> loops.Links:
    """Some ways in the form that `loops` needs, with what is dearer for a loop that has too much of it."""
    net = park.network
    dear = {
        "hard": net.surfaced,
        "idle": net.surfaced & ~net.needed,
        "other": ~net.good,
        "marked": net.marked > 0.5,
        "doubt": net.sure == 0,
        "jumps": net.ford >= 2,
        "free": net.way == FREE,
        "soft": ~(net.good & SOFTEST[net.way]),
    }
    dear = {TOO_MUCH[k]: v for k, v in dear.items()}
    return loops.Links(net, use, cost, park.asphalt <= DOOR, dear, also, grounds(net))


def tidy(net, nodes: list[int], side: float) -> list[int]:
    """The route without short side trips: where it is back at the same point after less than `side` metres and has
    passed no sight there that the rest of the route misses."""
    views, out = Counter(k for e in steps(net, nodes) for k in net.sights[e]), nodes[:1]
    been = {nodes[0]: 0}  # where each node stands in `out`, the last time
    for node in nodes[1:]:
        if (first := been.get(node)) is not None:
            trip = steps(net, [*out[first:], node])
            seen = Counter(k for e in trip for k in net.sights[e])
            if sum(net.metres[e] for e in trip) < side and all(views[k] > n for k, n in seen.items()):
                views -= seen
                for gone in out[first + 1 :]:
                    if been.get(gone, 0) > first:
                        del been[gone]
                del out[first + 1 :]
                continue
        been[node] = len(out)
        out.append(node)
    return out


def line_of(net, nodes: list[int]) -> LineString:
    """The ways between nodes as one line, each turned the way it is walked. Where two meet, the point of the first one counts. A loop
    ends right where it begins."""
    drawn, out = vars(net).setdefault("drawn", {}), []  # the points of the ways that were asked for
    for e, a in zip(steps(net, nodes), nodes):
        if e not in drawn:
            drawn[e] = shapely.get_coordinates(net.lines[e])
        points = drawn[e] if a == net.pairs[e][0] else drawn[e][::-1]
        out.append(points[1:] if out else points)
    points = np.concatenate(out)
    if nodes[0] == nodes[-1]:
        points[-1] = points[0]
    return LineString(points)


# ------------------------------------------------------------------------------------------------ through points


def plot(
    park: Park,
    places: list[Place],
    shut: int | None = None,
    name: str = "",
    car: Place | None = None,
    wild: bool = True,
) -> tuple[Route, list[float]]:
    """The best way through the places in the given order, and how far each place is from it.

    With a car the route begins and ends there. It keeps off its own path if there is another way within a few km. What
    a loop walks out and back at its two ends, such as a dead end between the car and the forest, is given apart.
    """
    if len(places) < (1 if car else 2):
        raise NoRoute("Give at least two points: a start and an end. For a loop repeat the start as the last point.")
    g, net = graph(park, shut, "any", wild=wild), park.network
    nodes = []
    for p in places:
        node, gap = g.snap(p.x, p.y)
        if node is None:
            raise NoRoute(
                f"The nearest open way is {gap:.0f} m from {p.name}; at most {SNAP} m is allowed. "
                + _blocked_at(park, p, shut)
            )
        nodes.append(node)
    names, stands = [p.name for p in places], None
    begin = f"{places[0].kind} {places[0].name}"
    if car:
        spot = _road_spot(park, g.nodes, car)
        stands = tuple(net.nodes[spot])
        home = _village(park, *stands) if car.kind in EXACT else car.name
        nodes, names, begin = [spot, *nodes, spot], [home, *names, home], "the car"
    nodes = [n for n, last in zip(nodes, [None, *nodes]) if n != last]
    if len(set(nodes)) < 2:
        raise NoRoute("All the points are at the same spot of the network. Give points further apart.")
    way = nodes[:1]
    for b in nodes[1:]:
        cost, _, before = g.tree(way[-1], shut=way[:-1], toll=TOLL)
        if not np.isfinite(cost[b]):
            raise NoRoute("No open way connects these points.")
        way += trail(before, way[-1], b)[1:]
    way, stem = tidy(net, way, 150), 0
    if len(way) < 2:
        raise NoRoute(
            "The points lead out and back on the same short way, so that no route is left. Give points further apart."
        )
    if way[0] == way[-1]:
        while stem < len(way) // 2 and way[stem + 1] == way[-2 - stem]:
            stem += 1
        if len(way) - 2 * stem < 4:
            stem = 0  # out and back all the way: there is no loop to set apart
    line = line_of(net, way[stem : len(way) - stem])
    if line.length < 50:
        raise NoRoute(f"The points are only {line.length:.0f} m apart. Give points further apart.")
    access = _way_there(net, way[: stem + 1], begin)
    walked = shapely.union_all([line, *([LineString(access["points"])] if access else [])])
    gaps = [walked.distance(Point(p.x, p.y)) for p in places]
    by = list(dict.fromkeys(n for n in names[1:-1] if n != names[0]))
    name = name or (f"{names[0]} loop by {', '.join(by)}" if way[0] == way[-1] else " - ".join(names))
    return save(Route("", name, names, line, access, stands)), gaps


def _blocked_at(park: Park, p: Place, shut: int | None) -> str:
    here = Point(p.x, p.y)
    zones = [z for i, z in enumerate(park.zones) if (shut or 0) >> i & 1 and z.shape.distance(here) < SNAP]
    if zones:
        return "Closed zones near it: " + "; ".join(f"{z.name}, {z.season}" for z in zones) + "."
    if here.distance(park.outline) > 1000:
        return "The point is outside Lahemaa."
    return "Use find_place or draw_map to pick a point on a road or path that no river cuts off: a route crosses one only by a bridge."


# ------------------------------------------------------------------------------------------------ search


EXACT = ("point", "address")  # places that mean one spot; all others stand for the land around them
MAIN, OWN, RIDE, FREE = (WAY_NAMES.index(w) for w in ("main road", "own track", "forest ride", "no path"))
LAND = np.isin(WAY_NAMES, WILD)
SOFTEST = np.isin(WAY_NAMES, ("path", "earth road", "forest ride", "ridge"))  # at least half of a route is on these
TOO_MUCH = {  # what can be wrong with a route
    "hard": "too much asphalt or gravel",
    "idle": "asphalt or gravel where no house or bridge asks for it",
    "other": "too much other ground",
    "marked": "too much on marked trails",
    "doubt": "too much that only one map shows",
    "ford": "crosses a stream with no bridge",
    "jumps": "too many ditches with no bridge",
    "free": "too much with no path",
    "soft": "too little on paths, earth roads, rides and ridges",
    "fits": "does not fit beside the others",
    "square": "too much like a rectangle",
    "hooks": "too much to and fro",
    "again": "too close to its own path",
}


def _village(park: Park, x: float, y: float) -> str:
    """The village or town where a point lies, as people say it: Kolgaküla, not Kolgaküla küla."""
    here = Point(x, y)
    name = next((p.name for p in park.places if p.area is not None and p.area.contains(here)), "Lahemaa")
    return re.sub(r" (küla|alevik|alev|linn)$", "", name)


def _road_spot(park: Park, nodes: np.ndarray, place: Place) -> int:
    """Where the car stands: the one of the nodes on an asphalt or gravel road that is nearest to a place."""
    net = park.network
    nodes = nodes[park.drive[nodes]]
    if not len(nodes):
        raise NoRoute("No asphalt or gravel road leads to a loop of this length.")
    gaps = np.hypot(*(net.nodes[nodes] - (place.x, place.y)).T)
    node, gap = int(nodes[np.argmin(gaps)]), float(gaps.min())
    if gap > (150 if place.kind in EXACT else 1000):
        raise NoRoute(
            f"The car has to stand on an asphalt or gravel road, and the nearest one is {gap:.0f} m from {place.name}, "
            f"at {coords.text(*net.nodes[node])}."
        )
    return node


def _square(spots: np.ndarray, total: float, details=(15,)) -> float:
    """How much a loop looks like rectangles, from 0 to 1: the share of it on straight legs of 150 m or more along two
    directions at right angles. A small bend can make or break a leg, so the mean over several levels of detail, given in
    metres, is worth more than one."""
    ring = np.asarray(spots)[:-1]
    corner = np.argmax(np.hypot(*(ring - ring.mean(axis=0)).T))  # a start in the middle of a leg would cut it in two
    ring = shapely.linearrings(np.roll(ring, -corner, 0))
    out = []
    for detail in details:
        legs = np.diff(shapely.get_coordinates(shapely.simplify(ring, detail)), axis=0)
        metres = np.hypot(*legs.T)
        legs, metres = legs[metres >= 150], metres[metres >= 150]
        turn = np.degrees(np.arctan2(legs[:, 1], legs[:, 0]))
        along = np.abs((turn[:, None] - turn + 45) % 90 - 45) <= 10
        out.append((along * metres).sum(1).max(initial=0) / total)
    return float(np.mean(out))


def grounds(net) -> np.ndarray:
    """The metres of each edge, and how many of them are on each kind of ground that the rules speak of, see `Ground`."""
    if "grounds" not in vars(net):
        on = SOFTEST[net.way] & net.good, net.way == FREE, net.surfaced, ~net.good, net.marked, net.sure == 0
        net.grounds = net.length[:, None] * np.stack([np.ones(len(net.length)), *on], axis=1)
    return net.grounds


class Ground(NamedTuple):
    """How many metres of a loop are on what: in all, on paths, earth roads, rides and ridges, with no path, on asphalt or gravel, on that
    and all other ground off the forest ways, on marked trails, and on ways that only one map shows."""

    metres: float
    soft: float
    free: float
    hard: float
    other: float
    marked: float
    doubt: float


def _longest_run(on: np.ndarray, length: np.ndarray, all_of: np.ndarray | None = None) -> float:
    """Metres of the longest unbroken stretch of steps of a loop that are `on`; it may go over the start. With `all_of` only of the
    stretches in which this holds for every step."""
    if not on.all():
        first = int(np.argmin(on))
        on, length = np.roll(on, -first), np.roll(length, -first)
        all_of = None if all_of is None else np.roll(all_of, -first)
    which = np.cumsum(~on)
    metres = np.bincount(which, np.where(on, length, 0))
    if all_of is not None:
        metres[np.bincount(which, on & ~all_of) > 0] = 0
    return float(metres.max())


def _jumps(at: list[float], total: float) -> int:
    """How often a loop gets over water with no bridge, which it meets `at` so many metres. Where ditches meet, one jump gets
    over all: over those up to `SAME_DITCH` metres from the first one, as the check tells it."""
    at, jumps, first = np.sort(at), 0, -np.inf
    if len(at):  # begun behind the widest gap
        k = int(np.argmax(np.diff(at, prepend=at[-1:] - total)))
        at = np.r_[at[k:], at[:k] + total]
    for metres in at:
        if metres - first > SAME_DITCH:
            jumps, first = jumps + 1, metres
    return jumps


class Facts:
    """What a loop, given by its nodes, is like. Each thing is worked out when it is asked for."""

    def __init__(self, net, nodes: list[int]):
        self.net, self.nodes, self.edges = net, nodes, np.array(steps(net, nodes))
        self.on, self.length = Ground(*grounds(net)[self.edges].sum(0).tolist()), net.length[self.edges]

    @property
    def hard_run(self) -> float:
        return _longest_run(self.net.surfaced[self.edges], self.length)

    @property
    def idle_run(self) -> float:
        """On asphalt or gravel where neither a house nor a bridge asks for it."""
        return _longest_run(self.net.surfaced[self.edges], self.length, ~self.net.needed[self.edges])

    @property
    def free_run(self) -> float:
        return _longest_run(self.net.way[self.edges] == FREE, self.length)

    @property
    def ford(self) -> int:
        """How wide the broadest water with no bridge is."""
        return int(self.net.ford[self.edges].max())

    @property
    def fords(self) -> list[float]:
        """After how many metres it gets over water of 2 m or more with no bridge."""
        net, begin, out = self.net, np.r_[0, np.cumsum(self.length)].tolist(), []
        for k in np.flatnonzero(net.ford[self.edges] >= 2):
            e = self.edges[k]
            out += [begin[k] + (m if net.pairs[e][0] == self.nodes[k] else net.metres[e] - m) for m in net.fords[e]]
        return out

    @property
    def area(self) -> float:
        """The land inside."""
        x, y = (self.net.nodes[self.nodes] - self.net.nodes[self.nodes[0]]).T
        return abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))) / 2

    @functools.cached_property
    def line(self) -> LineString:
        return line_of(self.net, self.nodes)

    @functools.cached_property
    def hooks(self) -> float:
        return loops.hooks(*loops.evenly(shapely.get_coordinates(self.line)))


@dataclass(frozen=True)
class Rules:
    """What a route has to keep. The shares are of its length."""

    marked: float = 0.25
    doubt: float = 0.25
    soft: float = 0.5
    free: float = 0.15
    more: float = 0.0  # metres on asphalt, gravel or other ground that the user allows beyond the short stretches
    run: float = HARD_RUN
    idle: float = ACROSS
    square: float = SQUARE
    hooks: float = HOOKS
    pinch: float = PINCH  # metres that it has to stay away from its own path
    fits: Callable[[list[int]], bool] | None = None

    def over(self, on: Ground, by: float = 0.0) -> list[str]:
        """The rules that a loop breaks `by` more than so many metres on some kind of ground. That is quick to see."""
        broken = {
            "hard": on.hard > max(HARD * on.metres, self.more) + by,
            "other": on.other > max(OTHER * on.metres, self.more) + by,
            "marked": on.marked > self.marked * on.metres + by,
            "doubt": on.doubt > self.doubt * on.metres + by,
            "free": on.free > self.free * on.metres + by,
            "soft": on.soft < self.soft * on.metres - by,
        }
        return [name for name, wrong in broken.items() if wrong]

    def judge(self, links: loops.Links) -> None:
        """Let these rules hold for the loops on some links."""
        links.judge(
            functools.partial(self.fault, links.net), lambda on: bool(self.over(Ground(*on.tolist()), by=0.001))
        )

    def fault(self, net, nodes: list[int]) -> str:
        """What is wrong with a loop, or nothing: the first of these rules that it breaks. Their order decides what gets dearer for it, see
        `loops.Better.settle`, and what takes longest to find out comes last."""
        f = Facts(net, loops.from_one_end(nodes))
        over = self.over(f.on)
        for name, broken in (
            ("hard", lambda: "hard" in over or f.hard_run > max(self.run, self.more) + 1),
            ("idle", lambda: f.idle_run > max(self.idle, self.more)),
            ("other", lambda: "other" in over),
            ("marked", lambda: "marked" in over),
            ("doubt", lambda: "doubt" in over),
            ("ford", lambda: f.ford >= WADE),
            ("jumps", lambda: _jumps(f.fords, f.on.metres) > JUMPS),
            ("free", lambda: "free" in over or f.free_run > SHORT_CUT + 1),
            ("soft", lambda: "soft" in over),
            ("fits", lambda: self.fits and not self.fits(f.edges)),
            ("square", lambda: _square(net.nodes[f.nodes], f.on.metres) > self.square),
            ("hooks", lambda: f.hooks > self.hooks),
            ("square", lambda: _square(shapely.get_coordinates(f.line), f.line.length, (10, 15, 20, 25)) > self.square),
            # Two ways that run side by side are the same path on the ground, and two may cross a few metres before they meet.
            ("again", lambda: pinched(f.line, self.pinch) or meets_itself(f.line, 10)),
        ):
            if broken():
                return TOO_MUCH[name]
        return ""


@dataclass
class _Head:
    """Where a route can start, and the way there from a stop or the car."""

    way: list[int]  # the nodes of that way, up to the first one of the route
    name: str  # what to call the route by
    place: str  # where the way there begins
    metres: float = 0.0
    car: tuple[float, float] | None = None
    away: float = 0.0  # metres from the car to the place that was asked for

    @property
    def node(self) -> int:
        return self.way[-1]


def _score(park: Park, nodes: list[int], head: _Head) -> float:
    """How good a route is: twice what `loops.worth` says at the prices of the search, and besides that sights, no straight legs at right
    angles, and a short way there and back. Most loops have 1 to 4."""
    net, f, hooks = park.network, Facts(park.network, nodes), Facts(park.network, loops.from_one_end(nodes)).hooks
    cost, doors = float(prices(net)[f.edges].sum()), (park.asphalt[nodes] <= DOOR).any()
    good = loops.worth(cost, f.on.metres, f.area, doors) - loops.BENT * hooks
    return float(2 + 2 * good + _besides(net, nodes) - 1.5 * head.metres / 1000 - head.away / 1000)


def _at_most(links: loops.Links) -> Callable[[list[int]], float]:
    """For a loop on some links the most that `_besides` can be, by the sights along it alone, which is quick to see."""
    views = [{k for e in edges for k in links.net.sights[e]} for _, edges in links.chains]
    return lambda ring: 0.12 * min(len(set().union(*(views[k] for k in steps(links, ring)))), SIGHTS)


def _besides(net, nodes: list[int]) -> float:
    """What the score has besides what `loops.worth` says: something for sights, and less for straight legs of a loop at right angles."""
    ways = steps(net, nodes)
    shape = _square(net.nodes[loops.from_one_end(nodes)], float(net.length[ways].sum()))
    return 0.12 * min(len({k for e in ways for k in net.sights[e]}), SIGHTS) - 2 * max(shape - 0.3, 0)


def _pick(net, nodes: np.ndarray, apart, most: int) -> list[int]:
    """The first of the nodes that lie `apart` metres or more from each other; that can be a number for each of them."""
    out, left = [], np.asarray(nodes, dtype=int)
    (x, y), near = net.nodes[left].T, np.broadcast_to(apart, len(left)) ** 2
    while len(left) and len(out) < most:
        out.append(int(left[0]))
        far = (x - x[0]) ** 2 + (y - y[0]) ** 2 > near
        left, x, y, near = left[far], x[far], y[far], near[far]
    return out


def _spread(net, nodes: np.ndarray, apart: float, most: int) -> list[int]:
    """As _pick, but with more room between them where there are too many, so that they are everywhere."""
    while len(picked := _pick(net, nodes, apart, most)) == most:
        apart *= 1.25
    return picked


def _heads(park: Park, shut, starts: list[Place], rings: list[np.ndarray], most: float, wild: bool) -> list[_Head]:
    """For each place the nearest node by way in each of the rings, those with the shortest way first; no two close
    together. The nearest ring of all may be a small one that has nothing to offer."""
    g, net = graph(park, shut, "access", wild=wild), park.network
    nodes = g.joined(np.concatenate(rings))
    gaps, near = cKDTree(net.nodes[nodes]).query([(p.x, p.y) for p in starts])
    snapped = []
    for p, gap, i in zip(starts, gaps, near):
        node, _ = g.snap(p.x, p.y)
        some = [node] if node is not None else []
        if gap <= (50 if some else SNAP):  # right on a loop, perhaps where no way for the approach leads
            some.append(int(nodes[i]))
        snapped += [(p, n) for n in dict.fromkeys(some)]
    few = len(starts) < 10
    rings = [ring for ring in rings if len(ring)] if few else [np.unique(np.concatenate(rings))]
    best: dict[tuple[int, int], tuple[float, _Head]] = {}
    for i in range(0, len(snapped), 10):  # so few at a time, because each has a value for every node
        some = snapped[i : i + 10]
        cost, length, before = g.tree([node for _, node in some], limit=3 * most)
        for k, (place, node) in enumerate(some):
            for b, ring in enumerate(rings):
                to = int(ring[np.argmin(cost[k, ring])])
                if length[k, to] <= most and ((b, to) not in best or cost[k, to] < best[b, to][0]):
                    way, metres = trail(before[k], node, to), float(length[k, to])
                    best[b, to] = float(cost[k, to]), _Head(way, place.name, f"{place.kind} {place.name}", metres)
    picked = {}
    for b in range(len(rings)):  # stops of a pair, or of one village, give the same routes
        order = sorted((to for ring, to in best if ring == b), key=lambda to: best[b, to][0])
        for to in _pick(net, order, 100 if few else 800, len(order)):
            picked.setdefault(to, best[b, to])
    return [head for _, head in sorted(picked.values(), key=lambda v: v[0])]


def _car_spots(park: Park) -> np.ndarray:
    """For each node whether the tool may send a car there: asphalt or gravel that a car can reach, but no private land and
    neither a main road nor a junction with one."""
    net, nodes = park.network, np.arange(len(park.network.nodes))
    quiet = net.open & ROADS[net.way] & (net.way != MAIN) & (net.private < 0.5)
    fine = park.drive & np.isin(nodes, net.ends[quiet]) & ~np.isin(nodes, net.ends[net.way == MAIN])
    some = np.flatnonzero(fine)
    i, j = park.parcels.index.query(shapely.points(net.nodes[some]), predicate="intersects")
    fine[some[i[[park.parcels.values[k][0] == "private" for k in j]]]] = False
    return fine


def _by_car(park: Park, shut, rings: list[np.ndarray], place: Place | None, wild: bool) -> list[_Head]:
    """Where loops can begin with the car beside them. The car stands on an asphalt or gravel road.

    An exact spot is kept, and the way from there to the ring is walked. Near a named place, or anywhere, the car goes to
    where such a road meets the ring or comes near it, but not to private land or the shoulder of a main road.
    """
    g, net = graph(park, shut, "access", wild=wild), park.network
    ring = np.unique(np.concatenate(rings))
    nodes = g.joined(ring)
    if place is not None and place.kind in EXACT:
        spot = _road_spot(park, nodes, place)
        cost, length, before = g.tree(spot, limit=2 * CAR_NEAR)
        there = {int(some[np.argmin(cost[some])]) for some in rings}  # the nearest ring may have nothing to offer
        name, at = _village(park, place.x, place.y), tuple(net.nodes[spot])
        return [
            _Head(trail(before, spot, to), name, "the car", float(length[to]), at)
            for to in sorted(there, key=lambda to: cost[to])
            if length[to] <= CAR_NEAR
        ]
    spots = nodes[_car_spots(park)[nodes]]
    away = np.zeros(len(net.nodes))
    if place is not None:
        away = np.hypot(*(net.nodes - (place.x, place.y)).T)
        spots = spots[away[spots] <= CAR_NEAR]
    if not len(spots):
        return []
    cost, length, before, source = g.nearest(spots, limit=CAR_WALK)
    near = ring[np.isfinite(cost[ring])]
    near = near[np.isin(near, net.ends[net.good])]  # where other ground is allowed, a ring has roads in it too
    near = near[np.lexsort((near, 3 * cost[near] + away[source[near]]))]
    picked = _spread(net, near, 800, STARTS) if place is None else _pick(net, near, 300, 8)
    out = []
    for to in picked:
        spot = int(source[to])
        at = tuple(net.nodes[spot])
        name = place.name if place else _village(park, *at)
        out.append(_Head(trail(before, spot, to), name, "the car", float(length[to]), at, float(away[spot])))
    return out


def begun(park: Park, nodes: list[int], spot: tuple[float, float] | None = None) -> list[int]:
    """The same loop, begun where people get to it: near a spot, if one is wanted and the loop comes within 300 m of it, else where a
    way of up to 300 m leads to an asphalt road, or else where the way on foot is shortest from a road that a car can reach. If no way
    leads to the loop, it begins beside the nearest road."""
    way, xy = park.asphalt[nodes[:-1]], park.network.nodes[nodes[:-1]]
    if spot and (gap := np.hypot(*(xy - spot).T)).min() <= NEAR_SPOT:
        way = gap
    if not np.isfinite(way).any():
        way = park.from_road[0][nodes[:-1]]
    k = int(np.argmin(way if np.isfinite(way).any() else park.roadside.query(xy)[0]))
    return nodes[k:-1] + nodes[: k + 1]


class _Field(_Ways):
    """The land that a loop through a point can reach, as a network of its own with its points numbered afresh. It is so small that a
    trial takes a millisecond."""

    def __init__(self, g: Graph, start: int, longest: float, shut: set[int]):
        net = g.net
        inside = 2 * np.hypot(*(net.nodes - net.nodes[start]).T) <= longest
        inside[list(shut)] = False
        here = g.block[g.edges[g.starts[start] : g.starts[start + 1]]]  # it stays in one block
        e = np.flatnonzero(np.isin(g.block, here[here >= 0]) & inside[net.ends].all(1))
        self.nodes = np.unique(np.r_[start, net.ends[e].ravel()])
        a, b = np.searchsorted(self.nodes, net.ends[e]).T
        super().__init__(a, b, g.cost[e], net.length[e], len(self.nodes))
        self.root, self.xy, n = int(np.searchsorted(self.nodes, start)), net.nodes[self.nodes], self.size
        self.metres = dict(zip(zip(self.rows.tolist(), self.columns.tolist()), self.length.tolist()))
        self.first_cost, _, self.first = self.tree(self.root)
        # For pairs of ways: each point is split into an entry (its number) and an exit (+ n), linked one way. Every step
        # and link has a reverse, closed at first.
        r, c, v, m = self.rows, self.columns, np.arange(n), len(self.rows)
        near = np.where(np.isfinite(self.first_cost), self.first_cost, 0)
        slack = np.maximum(self.cost + near[r] - near[c], 0)  # what a step costs more than the cheapest way
        begins, goals = np.r_[r + n, c, v, v + n], np.r_[c, r + n, v + n, v]
        order = np.lexsort((goals, begins))
        self.place = np.empty(len(order), dtype=int)  # where each step, reverse step, link and reverse link is kept
        self.place[order] = np.arange(len(order))
        self.split = np.r_[slack, np.full(m, np.inf), np.zeros(n), np.full(n, np.inf)][order]
        self.split_columns = goals[order]
        self.split_starts = np.r_[0, np.cumsum(np.bincount(begins, minlength=2 * n))]
        self.entry = dict(zip(zip(r.tolist(), c.tolist()), range(m)))

    def turns(self, most: int) -> list[int]:
        """Points to turn at: crossings, one in each square of the map, those with the best ways first."""
        soft = np.bincount(self.rows, self.length / np.maximum(self.cost, 0.1), minlength=self.size)
        nodes = np.flatnonzero((np.diff(self.starts) > 2) & np.isfinite(self.first_cost))
        nodes = nodes[nodes != self.root]
        if not len(nodes):  # a single ring
            nodes = np.array([np.argmax(np.where(np.isfinite(self.first_cost), self.first_cost, 0))])
            if nodes[0] == self.root:  # or no loop at all
                return []
        side = 100
        while True:
            square = np.floor(self.xy[nodes] / side)
            order = np.lexsort((nodes, -soft[nodes]))
            _, one = np.unique(square[order], axis=0, return_index=True)
            if len(one) <= most:
                return nodes[order[one]].tolist()
            side *= 1.15

    def two_ways(self, a: int) -> tuple[list[int], list[int]] | None:
        """The cheapest two ways from the root to a that share no other point (Suurballe's algorithm); None if there are
        none. The second is found while the first may be walked backwards: where it is, both change partners."""
        n, m = self.size, len(self.rows)
        first = trail(self.first, self.root, a)
        weights, steps = self.split.copy(), [self.entry[s] for s in zip(first, first[1:])]
        between = np.array(first[1:-1], dtype=int)
        weights[self.place[steps]] = np.inf
        weights[self.place[np.array(steps) + m]] = 0
        weights[self.place[between + 2 * m]] = np.inf
        weights[self.place[between + 2 * m + n]] = 0
        matrix = csr_matrix((weights, self.split_columns, self.split_starts), shape=(2 * n, 2 * n))
        cost, before = dijkstra(matrix, indices=self.root + n, return_predecessors=True)
        if not np.isfinite(cost[a]):
            return None
        follow = {u: [v] for u, v in zip(first, first[1:])}
        second = trail(before, self.root + n, a)
        for x, y in zip(second, second[1:]):
            if x < n <= y and x != y - n:  # backwards over a step of the first way: neither uses it
                follow[y - n].remove(x)
        for x, y in zip(second, second[1:]):
            if y < n <= x and y != x - n:
                follow.setdefault(x - n, []).append(y)
        ways = []
        for begin in follow[self.root]:
            way = [self.root, begin]
            while way[-1] != a:
                way.append(follow[way[-1]][0])
            ways.append(way)
        return ways[0], ways[1]

    def routes(self, most: int, shortest: float, longest: float):
        """Routes that pass no point twice, as lists of the network's nodes, with a length in the wanted range.

        For each turning point a take the two ways there: together they are a loop. Then close one of them behind, and find
        the cheapest ways from a and from the root to all other points. Where two of these meet for the first time there
        is another loop, and its length is known for all meeting points at once. If no loop is long enough, because the
        land is small and full of paths, the longest ones are made longer.
        """
        found, short = 0, []
        for a in self.turns(most):
            if not (ways := self.two_ways(a)):
                continue
            lengths = [self._length(w) for w in ways]
            if sum(lengths) < shortest:
                short.append((sum(lengths), ways[0] + ways[1][-2::-1]))
            elif sum(lengths) <= longest:
                yield self._names(ways[0] + ways[1][-2::-1])
                found += 1
            for out, metres in zip(ways, lengths):
                cost, length, before = self.tree([a, self.root], shut=out[1:-1])
                total = metres + length[0] + length[1]
                meet = np.flatnonzero((total >= shortest) & (total <= longest) & (before[0] != before[1]))
                if not len(meet):
                    continue
                rating = (cost[0, meet] + cost[1, meet]) / total[meet]
                # One that encloses land is better than a zigzag: judge by three of its points.
                (ux, uy), (vx, vy) = self.xy[a] - self.xy[self.root], (self.xy[meet] - self.xy[self.root]).T
                rating -= np.minimum(4 * np.pi * np.abs(ux * vy - uy * vx) / 2 / total[meet] ** 2, 0.5)
                meet = meet[np.argsort(rating, kind="stable")]
                _, new = np.unique(np.round(total[meet]), return_index=True)  # all points of one way give one route
                made = 0
                for x in meet[np.sort(new)[: 4 * MEETINGS]].tolist():
                    there, back = trail(before[0], a, x), trail(before[1], self.root, x)
                    if len(there) + len(back) - 1 == len({*there, *back}):  # they have only x in common
                        yield self._names(out + there[1:] + back[-2::-1])
                        made += 1
                        if made == MEETINGS:
                            break
                found += made
        if not found:
            for _, way in sorted(short, reverse=True)[:6]:
                yield from map(self._names, self._longer(way, shortest, longest))

    def _length(self, way: list[int]) -> float:
        return sum(self.metres[s] for s in zip(way, way[1:]))

    def _longer(self, way: list[int], shortest: float, longest: float):
        """Loops of the wanted length from a shorter one: again and again a part of it is replaced by a way outside it. `loops.grow` finds
        fewer here, because it may leave the start."""
        n, r, c = self.size, self.rows, self.columns
        for _ in range(20):
            on, place = np.array(way[:-1]), np.full(n, -1)
            place[on] = np.arange(len(on))
            at = np.r_[0, np.cumsum([self.metres[s] for s in zip(way, way[1:])])]
            # Ways outside the loop: from a copy (+ n) of each of its points, and no further from the points themselves.
            leaves = place[r] >= 0
            along = leaves & (place[c] >= 0) & np.isin(np.abs(place[r] - place[c]), [1, len(on) - 1])
            doors = np.unique(place[r[leaves & ~along]])  # places on the loop where another way begins
            if len(doors) < 2:
                return
            steps = self.weights[~along], (np.where(leaves, r + n, r)[~along], c[~along])
            packed, before = dijkstra(
                csr_matrix(steps, shape=(2 * n, 2 * n)), indices=on[doors] + n, return_predecessors=True
            )
            cost, length = self._unpack(packed[:, on[doors]])
            new = at[-1] + length - (at[doors][None, :] - at[doors][:, None])
            new[np.tril_indices(len(doors))] = np.inf  # from an earlier to a later place, so that the root stays on it
            fits = np.argwhere((new >= shortest) & (new <= longest))
            if len(fits):
                fits = sorted(fits.tolist(), key=lambda v: cost[v[0], v[1]] / new[v[0], v[1]])[:MEETINGS]
            else:
                new[new > longest] = -np.inf
                fits = [np.unravel_index(np.argmax(new), new.shape)]
                if new[fits[0]] < at[-1] + 1:
                    return
            made = [
                way[: doors[i]]
                + [int(on[doors[i]])]
                + trail(before[i], on[doors[i]] + n, int(on[doors[j]]))[1:]
                + way[doors[j] + 1 :]
                for i, j in fits
            ]
            if new[tuple(fits[0])] >= shortest:
                yield from made
                return
            way = made[0]

    def _names(self, way: list[int]) -> list[int]:
        """The numbers that the whole network uses."""
        return self.nodes[way].tolist()


def _best_sights(park: Park, edges: list[int]) -> list[str]:
    """What to name a route by: the sights nearest to a third and two thirds of it, else the area it reaches."""
    net, at, seen = park.network, 0.0, {}
    for e in edges:
        at += net.metres[e]
        for k in net.sights[e]:
            seen.setdefault(k, at)
    better = {k: v for k, v in seen.items() if park.places[k].what != "ancient stone graves"} or seen
    if better:
        picked = [min(better, key=lambda k: abs(better[k] - at * part)) for part in (1 / 3, 2 / 3)]
        return list(dict.fromkeys(park.places[k].name for k in picked))
    x, y = net.nodes[net.ends[edges[len(edges) // 2]][0]]
    areas = [p for p in park.places if p.kind in ("name", "water", "village")]
    return [min(areas, key=lambda p: np.hypot(p.x - x, p.y - y)).name]


def _start_at_car(park: Park, head: _Head, nodes: list[int], place: Place | None, spots: np.ndarray):
    """The same loop, begun where it touches a road on which the car can stand, if it does. Then nothing is walked twice."""
    xy = park.network.nodes
    away = lambda n: float(np.hypot(*(xy[n] - (place.x, place.y)))) if place else 0.0  # noqa: E731
    on = [n for n in nodes[:-1] if spots[n] and away(n) <= CAR_NEAR]
    if not on:
        return head, nodes
    spot = min(on, key=away)
    k, at = nodes.index(spot), tuple(xy[spot])
    name = place.name if place else _village(park, *at)
    return _Head([spot], name, "the car", 0.0, at, away(spot)), nodes[k:-1] + nodes[: k + 1]


def _touches(loop: LineString, access: dict | None) -> bool:
    """Whether a loop comes back to the way from the car or stop, other than at its start."""
    if not access or loop.length < 200:
        return False
    points = shapely.points(coords.along(loop, np.arange(60, loop.length - 60, 10.0)))
    return bool((shapely.distance(points, LineString(access["points"])) < SAME_SPOT).any())


def search(
    park: Park,
    day: dt.date | None,
    starts: list[Place],
    shortest: float,
    longest: float,
    max_marked: float,
    max_other: float,
    count: int,
    area: coords.Bounds | None = None,
    car: bool = False,
    max_doubt: float = 0.25,
    min_soft: float = 0.5,
    wild: bool = True,
    near: Place | None = None,
    avoid_closed: bool = False,
    store: bool = True,
) -> tuple[list[Route], str]:
    """New loops that never cross or repeat their own path, nor the major asphalt roads; lengths in km.

    They begin at one of the `starts`; with `car` on an asphalt or gravel road where it can stand, at the one place in
    `starts` or anywhere; with neither, anywhere, or around the place `near`. At least `min_soft` of a route is on paths, earth roads,
    rides and ridges, at most `max_doubt` on ways that only one map shows. Asphalt and gravel are only for short stretches, unless
    `max_other` allows some km of it. Closed zones are used like all others unless `avoid_closed`: the user decides. With an `area`
    routes stay in it. Unless `store`, the routes are not saved and have no id. Returns the best ones, which share less than half of
    their way, and a sentence on what was tried.
    """
    closed, free = closed_zones(park, day) if avoid_closed else 0, not car and not starts
    net, rules = park.network, Rules(max_marked, max_doubt, min_soft, more=max_other * 1000)
    shortest, longest = shortest * 1000, longest * 1000
    if many := len(starts) > 40:
        starts = [p for p in starts if not area or area.holds(p.x, p.y)]
    asked = None if many or not starts else starts[0]
    movable = _car_spots(park) if car and not (asked and asked.kind in EXACT) else None
    reasons: Counter = Counter()
    found: list[_Found] = []
    chosen: list[_Chosen] = []
    tried: list[str] = []
    g = graph(park, closed, "search", area, wild)
    rings = g.rings(shortest)
    if free:
        heads = _anywhere(park, rings, near) if rings else []
    else:  # also where a loop is possible without a road, if that is farther away
        heads = _starts(park, closed, rings, starts, car, asked, many, wild) if rings else []
        with contextlib.suppress(NoRoute):
            if off := graph(park, closed, "forest", area, wild).rings(shortest):
                there = {h.node for h in heads}
                heads += [h for h in _starts(park, closed, off, starts, car, asked, many, wild) if h.node not in there]
    for closer in (False, True) if heads else ():  # before it offers fewer than were asked for it takes a closer look
        if closer and free:
            heads = _anywhere(park, rings, near, closer)
        some = _Loops(park, g, heads, shortest, longest, 6 * FIRST if closer else FIRST, near, asked, movable)
        for _ in range(ROUNDS):  # what is too much like the ones chosen is looked for again, off their ways
            apart = Apart(net, [c.ways for c in chosen], 0.5) if chosen else None
            more, said = some.look(replace(rules, fits=apart), count, reasons)
            tried.append(said)
            found += more
            last, chosen = chosen, _choose(net, found, count)
            if [c.found for c in chosen] == [c.found for c in last]:
                break
        if len(chosen) >= count:
            break
    else:
        if heads and (more := some.every(rules)):  # and where the land is small, at all loops that there are
            tried.append(f"every loop there: {len(more)} fit")
            found += more
            chosen = _choose(net, found, count)
    for k, one in enumerate(chosen):
        chosen[k] = some.polished(one, chosen, rules)
    chosen.sort(key=lambda c: -c.value)  # one may be better than one before it by now
    if not tried or not chosen and not reasons:
        raise NoRoute(_nothing_there(park, closed, asked or near, g, shortest, max_other, car, not free, wild))
    tried = "; then ".join(tried)
    if reasons:
        tried += "; dropped: " + ", ".join(f"{v} {k}" for k, v in reasons.most_common())
    out = [_route(park, c.head, c.nodes, c.score) for _, c, *_ in chosen]
    out = [save(route) for route in out] if store else out
    if car and asked and asked.kind in EXACT and heads and heads[0].metres > 100:
        others = _by_car(park, closed, rings, replace(asked, kind="name"), wild)
        better = [coords.text(*h.car) for h in others if h.metres < heads[0].metres / 3][:3]
        if better:
            tried += f". The car could stand closer to a loop at {' or '.join(better)}"
    return out, tried


class _Chosen(NamedTuple):
    value: float  # the score, less what it loses because a better one is in the same place
    found: _Found
    ways: set[int]
    spots: cKDTree


def _choose(net, found: list[_Found], count: int) -> list[_Chosen]:
    """The best ones, none of which shares over half of the shorter one with a better one."""
    out: list[_Chosen] = []
    for one in sorted(found, key=lambda v: -v.score):
        if len(out) >= count and one.score <= sorted((c.value for c in out), reverse=True)[count - 1]:
            break  # nor can any after it be among the best
        edges = steps(net, one.nodes)
        mine, metres = set(edges), lambda ways: float(net.length[list(ways)].sum())  # noqa: E731
        if any(metres(mine & c.ways) > 0.5 * min(metres(mine), metres(c.ways)) for c in out):
            continue
        spots = cKDTree(net.nodes[net.ends[edges].ravel()])
        close = lambda a, b: np.isfinite(b.query(a.data, distance_upper_bound=PLACE)[0]).mean()  # noqa: E731
        others = sum(close(spots, c.spots) > 1 / 3 or close(c.spots, spots) > 1 / 2 for c in out)
        out.append(_Chosen(one.score - SPREAD * others, one, mine, spots))
    return sorted(out, key=lambda c: -c.value)[:count]


def _starts(
    park: Park, closed: int, rings: list[np.ndarray], starts: list[Place], car: bool, asked: Place | None, many, wild
) -> list[_Head]:
    """Where routes can begin that lie on some rings of ways."""
    if car:
        return _by_car(park, closed, rings, asked, wild)
    return _heads(park, closed, starts, rings, 1500 if many else 3000, wild)


def everywhere(net, rings: list[np.ndarray], apart: float, most: int) -> list[int]:
    """Points on some rings of ways, all over the land."""
    return _spread(net, np.random.default_rng(1).permutation(np.unique(np.concatenate(rings))), apart, most)


def _anywhere(park: Park, rings: list[np.ndarray], near: Place | None, closer: bool = False) -> list[_Head]:
    """Points through which loops are looked for if nobody names a start: some all over the land, or around a place, the farther
    from it the fewer. With a `closer` look there are three times as many."""
    net, name = park.network, ""
    if near is None:
        some = everywhere(net, rings, 300, (3 if closer else 1) * SEEDS // 2)
    else:
        on, name = np.unique(np.concatenate(rings)), "" if near.kind in EXACT else near.name
        away = np.hypot(*(net.nodes[on] - (near.x, near.y)).T)
        order = np.argsort(away, kind="stable")[: int((away <= NEAR).sum())]
        some = _pick(net, on[order], 250 if closer else np.maximum(250, 0.6 * away[order]), 75 if closer else 25)
    return [_Head([k], name, "") for k in some]


def _route(
    park: Park,
    head: _Head,
    nodes: list[int],
    score: float,
    spot: tuple[float, float] | None = None,
) -> Route:
    """What the search found, as a route: with a name, and the way there from a stop or the car."""
    net = park.network
    if not head.place:  # from anywhere
        nodes = begun(park, nodes, spot)
        head = replace(head, way=nodes[:1], name=head.name or _village(park, *net.nodes[nodes[0]]))
    sights = [s for s in _best_sights(park, steps(net, nodes)) if s != head.name]
    return Route(
        "",
        f"{head.name} loop" + (" by " + " and ".join(sights) if sights else ""),
        [head.name, *sights, head.name],
        line_of(net, nodes),
        _way_there(net, head.way, head.place),
        head.car,
        score=score,
    )


def last_look(park: Park, links: loops.Links, shortest: float, longest: float) -> Callable[[list[int]], list[int]]:
    """What makes a loop, given by its links, as good as it gets by its score and the rules that hold for the links, between two lengths."""
    better, most = loops.Better(links, shortest, longest), _at_most(links)
    more, half = lambda nodes: _besides(park.network, nodes) / 2, lambda ring: most(ring) / 2
    return lambda ring: better.polish(ring, more, half, 0.06 * SIGHTS)


def as_route(park: Park, nodes: list[int], spot: tuple[float, float] | None = None) -> Route:
    """A loop as a route, begun where people get to it, or near a spot, with its score."""
    head = _Head(nodes[:1], "", "")
    return replace(_route(park, head, nodes, _score(park, nodes, head), spot=spot), nodes=tuple(nodes))


class Apart:
    """Whether a loop, given by its edges, keeps off some others: of any two, at most a `share` of the shorter one is on the same
    ways. `taken` are the ways of these others."""

    def __init__(self, net, others: list[set[int]], share: float):
        self.net, self.others, self.share = net, others, share
        self.taken = np.zeros(len(net.lines), bool)
        self.taken[[e for ways in others for e in ways]] = True

    def __call__(self, edges: list[int]) -> bool:
        metres = lambda ways: float(self.net.length[list(ways)].sum())  # noqa: E731
        mine, long = set(edges), metres(edges)
        return all(metres(mine & ways) <= self.share * min(long, metres(ways)) for ways in self.others)


class _Found(NamedTuple):
    score: float
    head: _Head  # where it begins
    nodes: list[int]
    start: int = 0  # the number of the point through which it was found


def through(
    g: Graph, links: loops.Links, node: int, shortest: float, longest: float, turns: int, shut: Collection[int] = ()
) -> list[list[int]]:
    """Loops through a point in all directions, by so many turning points, whatever they are like: each once, by its links."""
    found = _Field(g, node, longest, set(shut)).routes(turns, shortest, longest)
    rings = [ring for nodes in found if (ring := links.ring(nodes))]
    return list({links.same(ring): ring for ring in rings[::-1]}.values())[::-1]


class _Loops:
    """The search for loops of a wanted length through some points, which stay on them: given starts, points near a place, or points
    all over the land. Of the many that lead there the most promising ones are made as good as they get by the rules."""

    def __init__(
        self,
        park: Park,
        g: Graph,
        heads: list[_Head],
        shortest: float,
        longest: float,
        turns: int,
        near: Place | None = None,
        asked: Place | None = None,
        movable: np.ndarray | None = None,
    ):
        self.park, self.g, self.near, self.asked, self.movable, self.heads = park, g, near, asked, movable, heads
        self.links = links = as_links(park, g.use, g.cost, [h.node for h in heads])
        # Each loop stays about as long as it is: else all of them would end up near one length.
        many = max(1, round(np.log(longest / shortest) / np.log(1.35)))
        limits = [shortest * (longest / shortest) ** (k / many) for k in range(many + 1)]
        self.spans, self.limits = list(zip(limits, limits[1:])), (shortest, longest)
        self.shut = [set(head.way[:-1]) for head in heads]
        turns = max(15, turns // len(heads))
        some = [through(g, links, h.node, shortest, longest, turns, shut) for h, shut in zip(heads, self.shut)]
        self.some = loops.Some(links, [ring for rings in some for ring in rings])
        self.head = [k for k, rings in enumerate(some) for _ in rings]
        self.most = _at_most(links)
        self.fine: np.ndarray | None = None  # which of them keep the rules as they are, once that is asked
        # How many loops through each point did not get by the rules, as long as none did.
        self.failed = np.zeros(len(heads))

    def look(self, rules: Rules, count: int, reasons: Counter) -> tuple[list[_Found], str]:
        """Loops that keep the rules, and that no other way for a piece of them makes better: up to three times as many as are asked for."""
        prices = {}
        if rules.fits:
            self.links.blame(TOO_MUCH["fits"], rules.fits.taken)
            prices = {TOO_MUCH["fits"]: loops.DEARER}
        rules.judge(self.links)
        lost = np.array([self.away([h.node]) if self.near else (1.5 * h.metres + h.away) / 1000 for h in self.heads])
        value, made, hopeless = 2 * self.some.worth(prices) - lost[self.head], 0, max(HOPELESS, 24 // len(self.heads))
        kept: dict[frozenset, _Found] = {}
        for k in self.some.best(value, SEEDS):
            if self.failed[self.head[k]] < hopeless and len(kept) < 3 * count:
                made += 1
                self._settle(k, reasons, kept)
        if len(kept) < count:  # few get by the rules here: then those too that keep them as they are
            for k in self.some.best(np.where(self._fine(rules), value, -np.inf), 3 * count):
                made += 1
                self._settle(k, reasons, kept)
        return list(kept.values()), f"{len(self.head)} loops of that length, {made} made better, {len(kept)} fit"

    def _settle(self, number: int, reasons: Counter, kept: dict[frozenset, _Found]) -> None:
        """Make one of the loops as good as it gets by the rules, and keep it if there is such a loop, and it is not there yet. If it was
        better as it came, by the score, it stays so."""
        k, what, began = self.head[number], [], self.some.rings[number]
        ring = self._best(began, k, what)
        self.failed[k] += -np.inf if ring else 1
        if not ring:
            reasons.update(what[-1:])
            return
        some = {self.links.same(v): self.finished(self.links.nodes(v), k) for v in ([ring] if what else [ring, began])}
        if fine := {way: one for way, one in some.items() if one}:
            way = max(fine, key=lambda way: fine[way].score)
            kept.setdefault(way, fine[way])
        else:
            reasons[TOO_MUCH["again"]] += 1

    def _best(self, ring: list[int], k: int, why: list[str]) -> list[int] | None:
        """What becomes of a loop through one of the points by the rules, about as long as it is."""
        metres = self.links.metres(ring)
        low, high = next(span for span in self.spans if metres <= span[1] + 1)
        return loops.Better(self.links, low, high, [self.heads[k].node], self.shut[k]).settle(ring, why)

    def _fine(self, rules: Rules) -> np.ndarray:
        """Which of the loops keep the rules as they are, whatever they share with others."""
        if self.fine is None:
            plain, ways = replace(rules, fits=None), [self.links.nodes(ring) for ring in self.some.rings]
            self.fine = np.array([not plain.fault(self.park.network, v) for v in ways], dtype=bool)
        return self.fine

    def polished(self, one: _Chosen, others: list[_Chosen], rules: Rules) -> _Chosen:
        """One of the loops that are offered, after a last look for better ways: by the score itself, at all lengths that were asked for,
        and beside the others. A point that was only there to begin with may go."""
        k, ring = one.found.start, self.links.ring(one.found.nodes)
        beside = replace(rules, fits=Apart(self.park.network, [c.ways for c in others if c is not one], 0.5))
        if not ring:
            return one
        beside.judge(self.links)
        way = 0 if self.movable is not None else 1.5 * self.heads[k].metres / 1000
        off = lambda nodes: way + (self.away(nodes) if self.near else 0)  # noqa: E731
        more = lambda nodes: (_besides(self.park.network, nodes) - off(nodes)) / 2  # noqa: E731
        keep = [self.heads[k].node] if self.heads[k].place else []
        most = lambda ring: self.most(ring) / 2  # noqa: E731
        ring = loops.Better(self.links, *self.limits, keep, self.shut[k]).polish(ring, more, most, 0.06 * SIGHTS)
        better = self.finished(self.links.nodes(ring), k)
        if better is None or better.score <= one.found.score:  # it may run along the way to its start now
            return one
        more = better.score - one.found.score
        return one._replace(value=one.value + more, found=better, ways=set(steps(self.park.network, better.nodes)))

    def away(self, nodes: list[int]) -> float:
        """What a loop loses because it stays away from the place that it is to be near."""
        return NEARNESS * np.hypot(*(self.park.network.nodes[nodes] - (self.near.x, self.near.y)).T).min() / 1000

    def every(self, rules: Rules) -> list[_Found]:
        """All loops there that keep the rules, if the land is so small that they can be counted."""
        out, fixed = [], {h.node: k for k, h in enumerate(self.heads) if h.place}
        for ring in loops.every(self.links, *self.limits):
            nodes = self.links.nodes(ring)
            for k in [k for node, k in fixed.items() if node in nodes] if fixed else [0]:
                if not rules.fault(self.park.network, nodes) and (one := self.finished(nodes, k)):
                    out.append(one)
        return out

    def finished(self, nodes: list[int], k: int) -> _Found | None:
        """A loop through one of the points with its score, from where it begins on. None if the way there runs along it."""
        net, head = self.park.network, self.heads[k]
        if head.place:
            at = nodes.index(head.node)
            nodes = nodes[at:-1] + nodes[: at + 1]
        if self.movable is not None and head.metres:
            head, nodes = _start_at_car(self.park, head, nodes, self.asked, self.movable)
        elif self.near is not None:
            head = replace(head, away=1000 * self.away(nodes))
        if _touches(line_of(net, nodes), _way_there(net, head.way, head.place)):
            return None
        return _Found(_score(self.park, nodes, head), head, nodes, start=k)


def _way_there(net, nodes: list[int], place: str) -> dict | None:
    """The way from a stop or the car to the route."""
    if len(nodes) < 2:
        return None
    points, edges = [(round(x, 1), round(y, 1)) for x, y in line_of(net, nodes).coords], steps(net, nodes)
    return {
        "place": place,
        "metres": round(sum(net.metres[e] for e in edges)),
        "off_forest_ways": round(sum(net.metres[e] for e in edges if not net.good[e])),
        "points": points,
    }


def _nothing_there(park, shut, here: Place | None, g: Graph, shortest: float, max_other: float, car, stop, wild) -> str:
    """Why no route can start here (None: anywhere), and the nearest places where one can."""
    ground = "" if max_other else " on forest roads, paths and rides alone"
    if not car and not stop:
        return (
            f"No loop of this length{ground} {f'near {here.name}' if here else 'there'}. Try another length or place."
        )
    if not here:
        begins = "near an asphalt or gravel road" if car else "within 1.5 km of a bus stop"
        return f"No loop of this length{ground} begins {begins} there. Try another length or a larger area."
    rings = g.rings(shortest)
    if car:
        heads = _by_car(park, shut, rings, None, wild) if rings else []
        spots = [(np.hypot(h.car[0] - here.x, h.car[1] - here.y), f"{h.name} at {coords.text(*h.car)}") for h in heads]
    else:
        stops = [p for p in park.places if p.kind == "bus stop" and np.hypot(p.x - here.x, p.y - here.y) > 1000]
        heads = _heads(park, shut, stops, rings, 1500, wild) if rings else []
        by_name = {f"{p.kind} {p.name}": p for p in stops}
        spots = [
            (np.hypot(p.x - here.x, p.y - here.y), f"{h.place} at {coords.text(p.x, p.y)}")
            for h in heads
            for p in [by_name[h.place]]
        ]
    return f"No loop of this length{ground} begins near {here.name}. Try a shorter one or another start." + (
        f" The nearest {'spots for the car' if car else 'bus stops'} with more forest ways: "
        + "; ".join(words for _, words in sorted(spots)[:4])
        if spots
        else ""
    )


# ------------------------------------------------------------------------------------------------ store


def plain(words: str) -> str:
    """Lower case without accents: "Käsmu järv" and "kasmu jarv" are the same."""
    return "".join(c for c in unicodedata.normalize("NFKD", words.lower()) if not unicodedata.combining(c))


def save(route: Route) -> Route:
    """Keep a route in the data folder. The same way from the same stop or car gets the same id, in every agent and after a
    restart."""
    # To 10 cm two ways that part could cross each other.
    points = [(round(x, 2), round(y, 2)) for x, y in route.line.coords]
    around = [v for v in (route.car, route.access) if v]  # the same loop from another stop is another route
    rough = [(round(x, 1), round(y, 1)) for x, y in points]
    mark = hashlib.sha1(json.dumps([rough, around] if around else rough).encode()).hexdigest()[:5]
    words = route.name if coords.parse(route.via[0]) else route.via[0]
    start = re.sub(r"[^a-z0-9]+", "-", plain(words)).strip("-")[:24].strip("-") or "route"
    route = replace(route, id=f"{start}-{route.line.length / 1000:.0f}km-{mark}", line=LineString(points))
    _write(
        DATA / "routes" / f"{route.id}.json",
        json.dumps(
            {
                "id": route.id,
                "name": route.name,
                "via": route.via,
                "made": dt.date.today().isoformat(),
                "access": route.access,
                "car": route.car,
                "points": points,
            },
            ensure_ascii=False,
        ).encode(),
    )
    return route


def read(route_id: str) -> Route:
    file = DATA / "routes" / f"{route_id}.json"
    if not re.fullmatch(r"[a-z0-9-]+", route_id) or not file.exists():
        raise NoRoute(f"There is no route {route_id!r}. Use an id that search_routes or plot_route gave.")
    d = json.loads(file.read_text())
    car = tuple(d["car"]) if d.get("car") else None
    return with_exit(Route(d["id"], d["name"], d["via"], LineString(d["points"]), d["access"], car), d.get("leave"))


def with_exit(route: Route, leave: dict | None) -> Route:
    """Until 2026-12-25 a route could lead from one place to another, with a way on to a stop there. That is a part of the route now, so
    that the check tells what lies on it."""
    return replace(route, line=LineString([*route.line.coords, *leave["points"]])) if leave else route
