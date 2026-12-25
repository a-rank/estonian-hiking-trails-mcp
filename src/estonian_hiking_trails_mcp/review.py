"""All loops of a part of the park, and a page on which the owner looks at them and says what they think of each.

The page is for this computer alone, because loops may follow the owner's own tracks, unless they open it to their Wi-Fi with
`--wlan`. Only requests for map tiles go further; they tell the map service which land is looked at, as on any map page. What the
owner says is kept in `data/review/`.
"""

from __future__ import annotations

import copy
import datetime as dt
import ipaddress
import itertools
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from shapely.geometry import LineString, Point, box
from shapely.ops import substring

from . import checks, coords, loops, mend, output, places, routes, tracks
from . import park as parks
from .park import WAY_NAMES, Park
from .routes import NoRoute, Route

# From km, to km: loops are grown to each of these lengths. Shorter ones are too short for a hike, and longer
# ones too long. The long ones are a set of their own, because two or three short ones are worth more on the same ground.
SETS = (((5, 7), (7, 10), (10, 13)), ((13, 15),))
LEAST = 0.3  # the lowest score of a loop that is offered
# Loops do not repeat each other: of two, at most so much of the shorter one is on the way of the other.
SHARED = 0.2
OWN = 0.5  # and at least so much of each is on no other at all, so that none is put together from pieces of its neighbours
STRICTER = 0.95  # of these limits a loop has to keep while it is mended or polished: two ways to measure it differ by less than that
LITTLE = 0.1  # by so much of these limits two loops that the owner likes may go over them, if neither can be mended: 22 % for 20 %
ALIKE = 0.8  # a loop that has so much in common with one that the owner refused is that loop again
BESIDE = 15.0  # metres: two ways that run nearer than that, in one direction, are the same way
PREFER = 1.2  # how much more a loop is worth that the owner has spoken of, once it is mended
PORT = 8807
PAGE = Path(__file__).parent / "page"
FILES = {  # what the page is made of
    "index.html": "text/html; charset=utf-8",
    "page.css": "text/css; charset=utf-8",
    "page.js": "text/javascript; charset=utf-8",
    "leaflet.css": "text/css; charset=utf-8",
    "leaflet.js": "text/javascript; charset=utf-8",
}
VERDICTS = ("", "good", "maybe", "no")
NOTHING = {"verdict": "", "comment": "", "spots": []}  # what is said of a loop to begin with
LAND = "land"  # where no loop runs
LONGEST = 200_000  # bytes that one remark may have


# ------------------------------------------------------------------------------------------------ search


_now: dict = {}  # what the processes of a search share: they are copies of this one


def _through(node: int) -> list[list[int]]:
    """Loops of all lengths through a point."""
    return routes.through(_now["graph"], _now["links"], node, *_now["limits"], 25)


def _grow(job: tuple) -> list[int] | None:
    """The best loop of some length around a small ring."""
    ring, low, high = job
    return loops.grow(_now["links"], ring, low, high, _now["prices"], seen=_now["seen"])


def _settle(job: tuple) -> tuple[tuple, Route] | None:
    """The same loop by the rules: its ways, by which it is known, and the route. None if it can't keep them, or is no good then."""
    (ring, low, high), park, g = job, _now["park"], _now["graph"]
    fault = lambda nodes: _now["rules"].fault(park.network, nodes, g.ways(nodes))  # noqa: E731
    if not (ring := loops.settle(_now["links"], ring, low, high, fault)):
        return None
    route = routes.as_route(park, g, _now["links"].nodes(ring))
    if route.score < LEAST or _alike(route.line, _now["refused"]):
        return None
    return tuple(sorted(g.ways(list(route.nodes)))), route


def _alike(line: LineString, others: list[LineString]) -> bool:
    """Whether a loop is nearly the same as one of some others."""
    near = [other for other in others if other.intersects(line)]
    same = [line.intersection(other.buffer(BESIDE)).length / max(line.length, other.length) for other in near]
    return max(same, default=0) >= ALIKE


def common(park: Park, lines: list[LineString]) -> np.ndarray:
    """For each two loops the metres that they have in common: where they run beside each other in one direction. A crossing is
    none."""
    net, long = park.network, shapely.length(lines)
    count = np.ceil(long / 10).astype(int)
    which = np.repeat(np.arange(len(lines)), count)
    step = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    spots = shapely.line_interpolate_point(np.array(lines)[which], (step + 0.5) / count[which], normalized=True)
    i, e = net.index.query_nearest(spots, max_distance=2, all_matches=False)
    on = csr_matrix((np.ones(len(i)), (which[i], e)), shape=(len(lines), len(net.lines)))  # points on each way
    ways = np.unique(e)
    # Which ways run beside each other, by points on them, and so which loops run beside each point of a way.
    line, _, p, other = tracks.alongside(net.lines[ways], net.lines[ways], BESIDE)
    beside = csr_matrix((np.ones(len(p)), (p, other)), shape=(len(line), len(ways)))
    followed = (beside @ (on[:, ways].T > 0).astype(np.float32) > 0).astype(np.float32)
    part = 1 / np.bincount(line, minlength=len(ways))[line]  # of its way, for each point
    share = csr_matrix((part, (line, np.arange(len(line)))), shape=(len(ways), len(line))) @ followed
    metres = 10 * (on[:, ways] @ share).toarray()
    np.fill_diagonal(metres, 0)
    return np.minimum(metres, metres.T)


def choose(
    metres: np.ndarray, long: np.ndarray, value: np.ndarray, there: int = 0, begin: list[int] = [], tries: int = 40
) -> list[int]:
    """The loops that are worth most together, of which no two repeat each other and each has enough of its own way; the first
    ones, that are `there` already, in any case. A search for the very best would take for ever: this takes the good ones first,
    in many slightly different orders, and then puts in others for one where that is better. It is never worse than the choice
    to `begin` with."""
    clash, part = metres > SHARED * np.minimum.outer(long, long), metres / long[:, None]
    many, chance = clash.sum(1) + 1, np.random.default_rng(1)
    first, best, most = list(range(there)), [], -1.0
    for k in range(tries):
        order = np.argsort(-value / many ** chance.uniform(0.3, 1.2) * chance.uniform(0.8, 1.25, len(value)))
        if k == 0:
            order = np.concatenate([np.array(begin, int), order])
        some = _fill(clash, part, first, part[:, first].sum(1), order[~clash[:, first].any(1)[order]])
        better = True
        while better:
            better, against, load = False, clash[:, some].sum(1), part[:, some].sum(1)
            for k in sorted(some[there:], key=lambda k: value[k]):
                rest = [v for v in some if v != k]
                near = (part[:, k] > 0) & (against == clash[:, k])  # what perhaps only this one keeps out
                new = _fill(clash, part, rest, load - part[:, k], order[near[order]])
                if value[new[len(rest) :]].sum() > value[k] + 1e-9:
                    some, better = new, True
                    break
        if (worth := float(value[some].sum())) > most:
            best, most = some, worth
    return sorted(best)


def _fill(clash: np.ndarray, part: np.ndarray, some: list[int], load: np.ndarray, order: np.ndarray) -> list[int]:
    """Some loops, and each in this order that fits beside them and those put in before it. The load is how much of each loop is
    on the ways of these."""
    out, load, shut = list(some), load.copy(), np.zeros(len(clash), bool)
    shut[out] = True
    for k in order:
        if not shut[k] and load[k] <= 1 - OWN and (part[out, k] <= np.maximum(1 - OWN - load[out], 0)).all():
            out.append(int(k))
            shut |= clash[k]
            shut[k] = True
            load += part[:, k]
    return out


def _best(park: Park, there: list[Route], pool: list[Route], begin: list[Route] = [], tries: int = 40) -> list[Route]:
    """The best choice of a pool beside the loops that there are already, and no worse than the one to begin with. A loop is
    worth something for each km, the more the better it is, and something for being one more."""
    if not pool:
        return []
    lines, n, last = [r.line for r in there + pool], len(there), {id(r) for r in begin}
    long, score = shapely.length(lines), np.array([r.score for r in there + pool])
    value = (2 + long / 1000) * np.maximum(score, 0.2) * np.where([bool(r.was) for r in there + pool], PREFER, 1)
    first = [n + k for k, r in enumerate(pool) if id(r) in last]
    return [pool[k - n] for k in choose(common(park, lines), long, value, n, first, tries)[n:]]


class Beside:
    """Whether a loop, given by its edges, fits beside some others: whether it repeats none of them, and leaves each enough way of its
    own, and has enough itself. `taken` are the ways of these others."""

    def __init__(self, park: Park, some: list[Route], tight: float = 1.0):
        self.net, net, self.tight = park.network, park.network, tight
        lines = np.array([r.line for r in some], dtype=object)
        near = np.unique(net.index.query(lines, predicate="dwithin", distance=BESIDE)[1])
        which, _, i, j = tracks.alongside(net.lines[near], lines, BESIDE)
        i, j = np.unique(np.stack([i, j]), axis=1)  # a point may be near several pieces of one loop
        part = net.length[near] / np.bincount(which, minlength=len(near))  # metres that each point stands for
        shape = (len(net.lines), len(lines))
        self.on = csr_matrix((part[which[i]], (near[which[i]], j)), shape=shape)  # metres of each way beside each loop
        self.long, self.common = shapely.length(lines), common(park, list(lines))
        self._limits()

    def _limits(self) -> None:
        left = (1 - OWN) * self.long - self.common.sum(1)  # metres that each may still share
        self.most = self.tight * np.minimum(SHARED * self.long, np.maximum(left, 0))
        self.taken = self.on.max(1).toarray().ravel() >= 0.5 * self.net.length

    def over(self) -> tuple[np.ndarray, np.ndarray]:
        """How much these loops have in common with each other: more than 1 is too much for two of them, and for one with all others."""
        both = self.common / (SHARED * np.minimum.outer(self.long, self.long))
        return both, self.common.sum(1) / ((1 - OWN) * self.long)

    def too_much(self) -> float:
        return float(sum(np.maximum(v - 1, 0).sum() for v in self.over()))

    def without(self, k: int) -> Beside:
        """The same for all these loops but one."""
        other, rest = copy.copy(self), np.arange(len(self.long)) != k
        other.on, other.long, other.common = self.on[:, rest], self.long[rest], self.common[np.ix_(rest, rest)]
        other._limits()
        return other

    def __call__(self, edges: list[int]) -> bool:
        metres, mine = np.asarray(self.on[edges].sum(0)).ravel(), self.net.length[edges].sum()
        few = metres <= np.minimum(self.most, self.tight * SHARED * mine)
        return bool(few.all() and metres.sum() <= self.tight * (1 - OWN) * mine)


def one_set(
    park: Park,
    words: str,
    spans,
    say=lambda text: None,
    stay: list[Route] = [],
    more: list[Route] = [],
    refused: list[LineString] = [],
) -> list[Route]:
    """Loops in a part of the park that do not repeat each other, by the rules of a plain search. Those that `stay` are among them in
    any case, and `more` may be. For each length, loops are grown around every small ring of ways there, and the best ones taken that lead
    through points all over the land; either kind finds some that the other does not. Each is made as good as it gets, and the
    best ones are chosen, but none that is nearly the same as one that was `refused`. Then it goes on beside these and chooses anew, until
    nothing gets better."""
    area, net = places.part(park, words), park.network
    if area is None:
        raise NoRoute('Name a part of the park, such as "west of Võsu" or "Harjumaa".')
    g = routes.graph(park, 0, "search", area)
    links = routes.as_links(park, g.use, g.cost)
    spans = [(1000 * low, 1000 * high) for low, high in spans]
    limits = min(low for low, _ in spans), max(high for _, high in spans)
    _now.update(park=park, graph=g, links=links, limits=limits, refused=refused)
    jobs = [(ring, low, high) for low, high in spans for ring in loops.rings(links)]
    if not (rings := g.rings(limits[0])):  # the land there is too small for such a loop
        return stay + _best(park, stay, list(more))
    points = routes.everywhere(net, rings, 250, 250)
    with _workers() as workers:
        there = workers.map(_through, points, chunksize=2)
    those = loops.Some(links, [ring for rings in there for ring in rings])
    of = np.repeat(np.arange(len(points)), [len(rings) for rings in there])
    some, pool = list(stay), {("mended", k): r for k, r in enumerate(more)}
    for number in itertools.count(1):
        fits, prices = Beside(park, some) if some else None, {}
        if fits:
            links.blame(routes.TOO_MUCH["fits"], fits.taken)
            prices = {routes.TOO_MUCH["fits"]: loops.DEARER}
        _now.update(prices=prices, rules=routes.Rules(fits=fits), seen={})
        begun = {}  # each loop once: most rings of a place grow into the same few
        with _workers() as workers:
            for (_, low, high), ring in zip(jobs, workers.map(_grow, jobs, chunksize=8)):
                if ring:
                    begun.setdefault((loops.same(ring), low), (ring, low, high))
            worth = those.worth(prices)
            for low, high in spans:
                long = (those.length >= low) & (those.length <= high)
                for k in range(len(points)):
                    for best in those.best(np.where(long & (of == k), worth, -np.inf), 2):
                        begun.setdefault((loops.same(those.rings[best]), low), (those.rings[best], low, high))
            found = dict(filter(None, workers.map(_settle, begun.values(), chunksize=2)))
        new = {ways: route for ways, route in found.items() if ways not in pool}
        pool |= dict(sorted(new.items(), key=lambda v: (-v[1].score, v[0])))
        # Twice from all that there is; then the last choice only gets better here and there.
        last, some = some, stay + _best(park, stay, list(pool.values()), some, 40 if number <= 2 else 4)
        km = sum(r.line.length for r in some) / 1000
        say(f"Search {number}: {len(begun)} loops, {len(new)} new ones fit; the best choice: {len(some)}, {km:.0f} km")
        if {id(r) for r in some} == {id(r) for r in last}:
            break
    beside = Beside(park, some, STRICTER) if some else None
    for k, route in enumerate(some):  # a last look for better ways, by the score itself, for each beside all others
        if k >= len(stay) and not route.was:
            rules = routes.Rules(fits=beside.without(k))
            better = routes.as_route(park, g, routes.last_look(park, g, links, list(route.nodes), rules, *limits))
            if better.score > route.score + 0.01 and not _alike(better.line, refused):
                some[k] = better
                beside = Beside(park, some, STRICTER)
    return some


def _workers():
    """Several processes, but a quarter of the computer at most: with half of it the fans of a laptop get loud."""
    return multiprocessing.get_context("fork").Pool(max(1, min(6, (os.cpu_count() or 4) // 4)))


# ------------------------------------------------------------------------------------------------ what the page shows


def _points(line) -> list[list[float]]:
    return np.round(shapely.get_coordinates(line), 1).tolist()


def _parts(park: Park, line: LineString) -> list[list]:
    """The line in pieces, each with the ground that it runs on: "hard" for asphalt and gravel, "" where no way is mapped."""
    net = park.network
    _, edges = checks.ground(park, line)
    ways = ["" if e < 0 else "hard" if net.surfaced[e] else WAY_NAMES[net.way[e]] for e in edges]
    out, begin = [], 0
    for i in range(1, len(ways) + 1):
        if i == len(ways) or ways[i] != ways[begin]:
            end = line.length if i == len(ways) else i * checks.STEP
            out.append([ways[begin], _points(substring(line, begin * checks.STEP, end).simplify(0.8))])
            begin = i
    return out


def _notes(look: list[str]) -> list[dict]:
    """The remarks of the check: for each what it says, and all stretches that it says it of, from km and to km."""
    out: dict[str, list] = {}
    for words in look:
        m, on = re.match(r"km (\d[^:]*): (.*)", words), []
        if m:
            on = re.findall(r"(\d+(?:\.\d+)?)(?: to (\d+(?:\.\d+)?))?", re.sub(r"\([^)]*\)", "", m[1]))
            on = [[float(a), float(b or a)] for a, b in on]
            words = re.sub(r" \(\d+\.\d+,\d+\.\d+\)$", "", m[2])  # the page shows the place
            if long := re.match(r"(\d+) m (in a wetland)$", words):
                on, words = [[on[0][0], round(on[0][0] + int(long[1]) / 1000, 2)]], long[2]
        out.setdefault(words, []).extend(on)
    return [{"on": on, "words": words} for words, on in out.items()]


def _off_the_forest_ways(full: dict) -> list[str]:
    """Where a loop runs on asphalt or gravel, or on a path over open land."""
    out: dict[str, list[str]] = defaultdict(list)
    for one in full["off_forest_ways"]:
        if one["to_km"] - one["from_km"] >= 0.03:
            out[one["ground"]].append(f"{one['from_km']} to {one['to_km']}")
    return [f"km {', '.join(on)}: on a{'n' * (ground[0] in 'aeiou')} {ground}" for ground, on in out.items()]


def _crossed(full: dict) -> list[str]:
    """The roads that a loop crosses: "km 3.93: crosses a gravel road Liivapõllu tee"."""
    told = [re.fullmatch(r"km ([\d.]+) (.+)", v) for v in full["other_roads_crossed"]]
    return [f"km {m[1]}: crosses a {m[2]}" for m in told if m] if full["other_roads_crossed"] != "none" else []


def _facts(route: Route) -> dict:
    """What the page tells about a loop. The check is that of `check_route`, for any day of the year."""
    park = _now["park"]
    full = checks.check(park, route, None)
    keep = (
        "km walking_hours climb_m ground along_ridges on_marked_trails walked_before private_parcels start start_place"
    )
    return {
        "id": route.id,
        "name": route.name,
        "metres": round(route.line.length, 1),
        **{k: full[k] for k in keep.split() if k in full},
        "unsure_km": full["km_unconfirmed"] if park.complete else 0,
        "zones": [
            {
                "name": z["zone"].split(", ", 1)[-1],
                "closed": z["closed"],
                "metres": z["metres_inside"],
                "on": z["from_km"],
            }
            for z in full["closed_zones_on_the_route"]
        ],
        "notes": _notes([*full["look_at_on_site"], *_off_the_forest_ways(full), *_crossed(full)]),
        "sights": [
            {"name": s["name"], "what": s["what"], "km": s["km"], "at": _points(Point(coords.parse(s["at"])))[0]}
            for s in full["sights"]
        ],
        "parts": _parts(park, route.line),
    }


def _chain(spots: dict[str, np.ndarray]) -> list[str]:
    """The places in an order in which each is near the one before, from the north-west on."""
    left, out = dict(spots), []
    at = min(left.values(), key=lambda p: p[0] - p[1], default=None)
    while left:
        out.append(min(left, key=lambda k: math.hypot(*(left[k] - at))))
        at = left.pop(out[-1])
    return out


def build(words: str, sets=SETS, say=lambda text: None) -> Path:
    """Search the loops of a part of the park and write them down for the page. Those that the owner called good stay on it, and of the
    others that they said something about, other than no, the ones that fit best; all of them as the rules want them now, and as
    `wishes.json` says that they want them. Returns the folder."""
    park, folder = parks.load(), _folder(words)
    kept, refused = _kept(park, folder, words, sets, say), _refused(folder)
    found = [one_set(park, words, spans, say, *kept[k], refused) for k, spans in enumerate(sets)]
    if not any(found):
        raise NoRoute(f"There is no loop of {sets[0][0][0]} km or more {words}.")
    found = [[r if r.id else replace(routes.save(r), was=r.was) for r in some] for some in found]
    _keep_links(park, folder, [r.line for some in found for r in some])
    return describe(words, found, sets, say)


def _refused(folder: Path) -> list[LineString]:
    """All loops there to which the owner has said no, also those that are no longer on the page."""
    if not (folder / "loops.json").exists():
        return []
    remarks = Remarks(folder)
    no = [v["route"] for v in remarks.table() if v["verdict"] == "no" and v["route"] != LAND]
    return [routes.read(route).line for route in no if (routes.DATA / "routes" / f"{route}.json").exists()]


def _kept(park: Park, folder: Path, words: str, sets, say) -> list[tuple[list[Route], list[Route]]]:
    """For each set the loops that stay, because the owner likes them, and those that may be chosen again, as they should be now."""
    out: list[tuple[list[Route], list[Route]]] = [([], []) for _ in sets]
    if not (folder / "loops.json").exists():
        return out
    remarks, wanted = Remarks(folder), _read(folder / "wishes.json", {})
    area, longest = places.part(park, words), 1000 * max(b for spans in sets for _, b in spans)
    jobs, number = [], {}
    for route, one in remarks.loops.items():
        spoken = remarks.last(route)  # of itself, or of what it was before it was mended: then that is worked in by now
        if not spoken or spoken["verdict"] == "no":
            continue
        k = min(one.get("set", 0), len(sets) - 1)
        low, high = 1000 * min(a for a, _ in sets[k]), 1000 * max(b for _, b in sets[k])
        liked, number[route] = spoken["verdict"] == "good", one["n"]
        hard = sum(LineString(points).length for kind, points in one["parts"] if kind == "hard" and len(points) > 1)
        jobs.append((route, wanted.get(route, {}), low, longest if liked else high, liked, k, hard))
    _now.update(park=park, graph=routes.graph(park, 0, "search", area), area=area)
    with _workers() as workers:
        mended = workers.map(_mend, jobs, chunksize=2)
    for (*_, low, high, liked, k, _), new in zip(jobs, mended):
        if new and (liked or low <= new.line.length <= high):
            out[k][0 if liked else 1].append(new)
    known = {job[0]: job for job in jobs}
    for stay, _ in out:
        _part(park, stay, lambda r, fits: _mend(known[r.was or r.id], fits))
    here = [r for stay, _ in out for r in stay]
    stay = {r.was or r.id for r in here}
    good = [job[0] for job in jobs if job[4]]
    none = [number[job[0]] for job, new in zip(jobs, mended) if job[4] and not new]
    alike = [number[route] for route in good if route not in stay and number[route] not in none]
    say(
        f"Of {len(good)} loops that you called good {len(here)} stay, {sum(not r.was for r in here)} of them as they are"
        + (f"; of {', '.join(map(str, sorted(none)))} too little would be left" if none else "")
        + (f"; {', '.join(map(str, sorted(alike)))} would repeat others" if alike else "")
        + f". Of the {len(jobs) - len(good)} others that you did not refuse {sum(len(some) for _, some in out)} can be mended"
    )
    return out


def _mend(job: tuple, fits=None) -> Route | None:
    """A loop that the owner has spoken of, as they want it: the same route if nothing has to change."""
    (route, wanted, low, high, liked, _, hard), park, g = job, _now["park"], _now["graph"]
    old, wishes = routes.read(route), _wishes(wanted)
    if not (nodes := mend.mend(park, old.line, wishes, low, high, liked, fits, _now["area"], hard)):
        return None
    new = routes.as_route(park, g, nodes, wishes.begin)
    begun = not wishes.begin or np.hypot(*np.subtract(new.line.coords[0], old.line.coords[0])) < 30
    if new.line.hausdorff_distance(old.line) < 2 and begun:
        return replace(old, score=new.score, nodes=new.nodes)
    return replace(new, was=route)


def _part(park: Park, some: list[Route], again: Callable[[Route, Callable], Route | None]) -> None:
    """Once they are mended, loops that the owner likes may repeat each other. Then one of the two is mended `again` with regard to the
    others: the one that has changed more, or else the other one. If that does not help, the better one stays; but none goes for a percent
    or two too much, the page tells what they share."""
    there, most = Beside(park, some, STRICTER) if some else None, 1.0
    while len(some) > 1:
        over, load = there.over()
        if max(over.max(), load.max()) <= most:
            return
        i = int(np.argmax(over.max(1) if over.max() > most else load))
        pair, worst = [i, int(np.argmax(there.common[i]))], max(over[i].max(), load[i]) - 1
        left = {k: mend.left(routes.read(some[k].was).line, some[k].line) if some[k].was else 1.0 for k in pair}
        for k in sorted(pair, key=lambda k: (left[k], some[k].score)):
            if new := again(some[k], there.without(k)):
                now = Beside(park, [*some[:k], new, *some[k + 1 :]], STRICTER)
                if now.too_much() < there.too_much() - 0.5 * worst:  # there may be others beside these two
                    some[k], there = new, now
                    break
        else:
            if worst <= LITTLE:
                most = 1 + worst  # nothing helps here: go on with what is worse than that, if there is any
                continue
            k = min(pair, key=lambda k: some[k].score)
            some.pop(k)
            there = there.without(k)


def _keep_links(park: Park, folder: Path, lines: list[LineString]) -> None:
    """Write down the links without a path on the loops of a page, so that the park has them the next time that it is built."""
    net, out = park.network, {}
    for line in lines:
        for piece in mend.trace(net, line):
            edges = [net.between[pair] for pair in zip(piece, piece[1:])]
            for free, some in itertools.groupby(zip(edges, piece, piece[1:]), lambda v: net.way[v[0]] == routes.FREE):
                if free:
                    run = list(some)
                    drawn = routes.line_of(net, [e for e, *_ in run], run[0][1])
                    out.setdefault(frozenset((run[0][1], run[-1][2])), np.round(drawn.coords, 2).tolist())
    shapes = [{"type": "LineString", "coordinates": points} for points in out.values()]
    features = [{"type": "Feature", "properties": {}, "geometry": shape} for shape in shapes]
    parks._write(folder / "links.geojson", json.dumps({"type": "FeatureCollection", "features": features}).encode())


def describe(words: str, sets_found: list[list[Route]], sets=SETS, say=lambda text: None) -> Path:
    """Write down what the page shows of the loops of each set. A loop that was there before keeps its number, and no other ever
    gets it, so that remarks such as "better than 12" stay true."""
    park, folder = parks.load(), _folder(words)
    old, keys = _read(folder / "loops.json", {"loops": []}), ("id", "n", "name", "km", "set")
    wanted, spoken = _read(folder / "wishes.json", {}), Remarks(folder) if old["loops"] else None
    was = {v["id"]: v["was"] for v in old["loops"] if "was" in v}  # of loops that were mended before
    known = {v["id"]: {k: v[k] for k in keys if k in v} for v in (*old["loops"], *old.get("before", []))}
    for v in (
        *old["loops"],
        *old.get("before", []),
    ):  # what it was before: the verdict on that still counts, see Remarks.last
        if "was" in v:
            known[v["id"]]["was"] = {"id": v["was"]["id"]}
    number, found = {k: v["n"] for k, v in known.items()}, [r for some in sets_found for r in some]
    _now.update(park=park)
    with _workers() as workers:
        facts = dict(zip([r.id for r in found], workers.map(_facts, found, chunksize=4)))
    out, last = [], max(number.values(), default=0)
    for k, some in enumerate(sets_found):
        by_place = defaultdict(list)
        for route in some:
            by_place[route.via[0]].append(route)
        middle = {v: shapely.centroid(shapely.union_all([r.line for r in some])) for v, some in by_place.items()}
        for place in _chain({v: shapely.get_coordinates(at)[0] for v, at in middle.items()}):
            for route in sorted(by_place[place], key=lambda r: -r.score):
                if route.was in number:
                    number[route.id] = number[route.was]
                elif route.id not in number:
                    last += 1
                    number[route.id] = last
                one = {"n": number[route.id], "set": k, "place": place, **facts[route.id]}
                if route.was:  # what the owner has seen and spoken of last: the loop before, or the one before that
                    first = route.was if route.was not in was or spoken.said.get(route.was) else was[route.was]["id"]
                    one["was"] = _was(route, first, known[first], wanted.get(first, {}))
                    one["was"]["verdict"] = (spoken.last(first) or NOTHING)["verdict"]
                elif route.id in was:
                    one["was"] = was[route.id]
                out.append(one)
    metres = common(park, [r.line for r in found])
    row, which = (
        {r.id: k for k, r in enumerate(found)},
        np.repeat(np.arange(len(sets_found)), list(map(len, sets_found))),
    )
    for one in out:  # the numbers of those that share a way with it, and how many metres; those of shorter sets apart
        near = metres[row[one["id"]]]
        order = [k for k in np.argsort(-near) if near[k] >= 50]
        for key, some in (("shares", which == one["set"]), ("over", which < one["set"])):
            one[key] = [[number[found[k].id], int(round(near[k], -1))] for k in order if some[k]]
    around = box(*shapely.total_bounds([r.line for r in found])).buffer(2000)
    zone = lambda z: {  # noqa: E731
        "name": z.name.split(", ", 1)[-1],
        "closed": z.season,
        "rings": [_points(r.simplify(2)) for r in _rings(z.shape)],
    }
    data = {
        "area": words,
        "made": dt.date.today().isoformat(),
        "data_date": park.date,
        # From km, to km. A loop that they like stays in its set, though it may be shorter now, or longer.
        "sets": [[min(a for a, _ in spans), max(b for _, b in spans)] for spans in sets],
        "ground": {w: ["#%02x%02x%02x" % c, text.split(": ")[-1]] for w, (c, text) in output.GROUND.items()},
        "wild": list(parks.WILD),  # where no way is mapped
        "zones": [zone(z) for z in park.zones if z.shape.intersects(around)],
        "trails": [_points(t) for t in _trails(park, around)],
        "loops": out,
        "before": [v for k, v in known.items() if k not in {o["id"] for o in out}],  # no longer among them
    }
    parks._write(folder / "loops.json", json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())
    say(f"{' and '.join(str(len(some)) for some in sets_found)} loops at {len({v['place'] for v in out})} places")
    return folder


def _wishes(wanted: dict) -> mend.Wishes:
    """What the owner wants of a loop, as `wishes.json` has it."""
    begin = wanted.get("begin")
    through, away = ([tuple(v) for v in wanted.get(key, [])] for key in ("through", "away"))
    return mend.Wishes(through, away, bool(wanted.get("longer")), tuple(begin) if begin else None)


def _was(route: Route, first: str, before: dict, wanted: dict) -> dict:
    """What a mended loop was before, and which of the owner's wishes it meets."""
    old = routes.read(first).line
    return {
        "id": first,
        "km": before["km"],
        "line": _points(old.simplify(2)),
        "left": round(mend.left(old, route.line), 2),
        "wishes": [{"at": list(spot), "met": bool(met)} for spot, met in _wishes(wanted).met(old, route.line)],
    }


def _rings(shape) -> list[LineString]:
    return [r for p in shapely.get_parts(shape) if p.geom_type == "Polygon" for r in (p.exterior, *p.interiors)]


def _trails(park: Park, area) -> np.ndarray:
    """The marked trails, as the maps of the server draw them."""
    net = park.network
    on = (
        (net.marked > 0.5)
        & ~net.own
        & (net.way != WAY_NAMES.index("forest ride"))
        & shapely.intersects(net.lines, area)
    )
    return shapely.simplify(shapely.get_parts(shapely.line_merge(shapely.multilinestrings(net.lines[on]))), 1.5)


def _folder(words: str) -> Path:
    return parks.DATA / "review" / re.sub(r"[^a-z0-9]+", "-", routes.plain(words)).strip("-")


def _read(file: Path, other):
    try:
        return json.loads(file.read_bytes())
    except FileNotFoundError:
        return other


# ------------------------------------------------------------------------------------------------ what the owner says


class Remarks:
    """A verdict on each loop, a comment, and spots on the map with words of their own; and the same of the land where no loop
    runs, under the name `LAND`.

    `remarks.log` has every version of each, one a line, and is only ever added to: what is said can't get lost, not even by a
    slip of the owner. `remarks.json` has the last ones, with the number and name of the loop, for agents and people to read.

    The page may be open in several windows, on the laptop and on a phone. Each tells only what was changed in it: so a verdict on
    the one does not undo a comment that was typed on the other. Of words that had to wait, because the program did not run, it tells
    how long: these do not take the place of newer ones, but are in the log under `late`.
    """

    def __init__(self, folder: Path):
        self.folder, self.lock, self.stamp = folder, threading.Lock(), None
        self.said: dict[str, dict] = {}
        self.times: dict[
            str, dict[str, dt.datetime]
        ] = {}  # when the verdict, the comment and the spots of each loop were said
        self.begun, self.number = time.time_ns(), 0
        for row in self._log().read_bytes().splitlines():
            try:
                one = json.loads(row)
                route = one.pop("route")
                last = self.said.get(route, NOTHING)
                one.pop("late", None)
                # An older row does not tell the times: what is another one than in the row before was said then.
                new = {part: one["changed"] for part in NOTHING if one[part] != last[part]}
                new = {part: dt.datetime.fromisoformat(v).astimezone() for part, v in one.pop("times", new).items()}
                self.times[route] = self.times.get(route, {}) | new
                self.said[route] = one
            except (ValueError, KeyError, TypeError, AttributeError):  # the computer went down while it was written
                continue

    def version(self) -> str:
        """Another one whenever the loops were searched anew or the page itself has changed, so that one that is open can tell."""
        return "-".join(str(file.stat().st_mtime_ns) for file in (self.folder / "loops.json", PAGE / "page.js"))

    def news(self, seen: str | None) -> tuple[str, bytes | None]:
        """A mark that is another one after every remark, and all that is said, or nothing for a window that has `seen` that mark."""
        with self.lock:
            mark = f'"{self.begun}-{self.number}"'
            return mark, None if seen == mark else json.dumps(self.said, ensure_ascii=False).encode()

    @property
    def loops(self) -> dict[str, dict]:
        """The loops of the page, read again when there are new ones."""
        file = self.folder / "loops.json"
        if (stamp := file.stat().st_mtime_ns) != self.stamp:
            data = json.loads(file.read_bytes())
            self._before = {v["id"]: v for v in data.get("before", [])}
            self._loops, self.stamp, self._area = {v["id"]: v for v in data["loops"]}, stamp, data["area"]
        return self._loops

    @property
    def area(self) -> str:
        """The part of the park that they are in."""
        return self.loops and self._area

    def known(self, route: str) -> dict | None:
        """What there is to know of a loop, also of one that is no longer on the page: it may still be open in a browser."""
        return self.loops.get(route) or self._before.get(route)

    def last(self, route: str) -> dict | None:
        """What was said last of a loop: of itself, and as long as that has no verdict, of what it was before it was mended."""
        own, was = self.said.get(route), (self.known(route) or {}).get("was")
        if own and not (own["verdict"] or own["comment"].strip() or own["spots"]):
            own = None
        before = self.last(was["id"]) if was and not (own and own["verdict"]) else None
        return {**own, "verdict": before["verdict"]} if own and before else own or before

    def _log(self) -> Path:
        file = self.folder / "remarks.log"
        os.close(os.open(file, os.O_CREAT | os.O_APPEND, 0o600))
        return file

    def _add(self, one: dict) -> None:
        """One more row in the log. The last one may have been cut, when the disk was full or the computer went down: then this one does
        not go on in the same row."""
        row = json.dumps(one, ensure_ascii=False).encode() + b"\n"
        with open(self._log(), "ab+") as log:
            if log.seek(0, os.SEEK_END):
                log.seek(-1, os.SEEK_END)
                row = row if log.read(1) == b"\n" else b"\n" + row
            log.write(row)
            log.flush()
            os.fsync(log.fileno())

    def put(self, route: str, said: dict) -> dict:
        """Keep what is said about a loop: its verdict, a comment, the spots, or some of these, each in place of what was said there
        before. If it could not be sent at once `ago` tells how many milliseconds ago each was typed: what was said later than that
        still counts, and this is only written down. It is on the disk when this returns what counts now."""
        loop = None if route == LAND else self.known(route)
        if route != LAND and not loop:
            raise KeyError(route)
        new = {part: said[part] for part in NOTHING if part in said}
        if new.get("verdict", "") not in VERDICTS or any(
            not isinstance(new.get(part, NOTHING[part]), type(NOTHING[part])) for part in NOTHING
        ):
            raise ValueError("no such remark")
        if "spots" in new:
            new["spots"] = [self._spot(loop, s) for s in new["spots"]]
        ago, now = said.get("ago") or 0, dt.datetime.now().astimezone()
        ago = {part: float(ago.get(part, 0) if isinstance(ago, dict) else ago) for part in new}
        typed = {part: now - dt.timedelta(milliseconds=max(0, v)) for part, v in ago.items()}
        with self.lock:
            times = self.times.get(route, {})
            late = {part: new.pop(part) for part, at in typed.items() if at < now and at < times.get(part, at)}
            times = times | {part: typed[part] for part in new}
            changed = max(times.values(), default=now).isoformat(timespec="seconds")
            one = {**self.said.get(route, NOTHING), **new, "changed": changed}
            told = {part: at.isoformat(timespec="microseconds") for part, at in times.items()}
            self._add({"route": route, **one, "times": told, **({"late": late} if late else {})})
            self.said[route], self.times[route], self.number = one, times, self.number + 1
            parks._write(self.folder / "remarks.json", json.dumps(self.table(), ensure_ascii=False, indent=1).encode())
        return one

    @staticmethod
    def _spot(loop: dict | None, spot: dict) -> dict:
        x, y, km = float(spot["x"]), float(spot["y"]), None
        if not (300_000 < x < 800_000 and 6_300_000 < y < 6_700_000):
            raise ValueError("no such place")
        if loop and "parts" in loop:
            line, here = LineString([p for _, points in loop["parts"] for p in points]), Point(x, y)
            if line.distance(here) <= 100:
                km = round(line.project(here, normalized=True) * loop["metres"] / 1000, 2)
        return {
            "x": round(x, 1),
            "y": round(y, 1),
            "at": coords.text(x, y),
            "km": km,
            "words": str(spot.get("words", "")),
        }

    def table(self) -> list[dict]:
        """What is said about each loop, in the order of their numbers, and about the land last. Loops with nothing said, or no
        more, are left out."""
        out = []
        for route, one in self.said.items():
            if one["verdict"] or one["comment"].strip() or one["spots"]:
                known = self.known(route) or {"name": "the land beside the loops"}
                spots = [{k: s[k] for k in ("km", "at", "words")} for s in one["spots"]]
                out.append(
                    {
                        "n": known.get("n"),
                        "route": route,
                        "name": known["name"],
                        "km": known.get("km"),
                        **one,
                        "spots": spots,
                    }
                )
        return sorted(out, key=lambda v: (v["n"] is None, v["n"] or 0))


# ------------------------------------------------------------------------------------------------ the page


HERE = "127.0.0.1"  # nobody else on any network can reach that


class _Server(ThreadingHTTPServer):
    """The page at one address of this computer, not at every one that it has."""

    daemon_threads = True
    request_queue_size = 64  # a browser asks for many things at once

    def __init__(self, folder: Path, port: int, address: str = HERE, remarks: Remarks | None = None, near: int = 8):
        super().__init__((address, port), _Page)
        self.near = ipaddress.ip_network(f"{address}/{near}", strict=False)
        self.folder, self.remarks = folder, remarks or Remarks(folder)
        self.names = {f"{name}:{self.server_port}" for name in ((HERE, "localhost") if address == HERE else (address,))}

    def verify_request(self, request, client_address) -> bool:
        """Only computers on the same network are answered: another one may have a way here too."""
        return ipaddress.ip_address(client_address[0]) in self.near


def _wlan() -> tuple[str, int] | None:
    """The address of this computer on the Wi-Fi that it is on now, and how many bits of it all computers there have in common."""
    for card in sorted(Path("/sys/class/net").glob("*/wireless")):
        told = subprocess.run(["ip", "-j", "-4", "addr", "show", "dev", card.parent.name], capture_output=True)
        for one in json.loads(told.stdout or "[]"):
            for address in one.get("addr_info", []):
                return address["local"], address["prefixlen"]
    return None


class _Page(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"
    timeout = 120  # seconds: a phone may leave without a word

    def log_message(self, *_) -> None:
        """Nothing: it would list every loop that the owner looks at."""

    def _send(self, status: int, body: bytes, kind: str = "application/json", **more: str) -> None:
        self.send_response(status)
        safe = {
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; "
            "img-src 'self' data: https://tiles.maaamet.ee https://kaart.maaamet.ee",
            "Cross-Origin-Resource-Policy": "same-origin",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
            "X-Loops": self.server.remarks.version(),
            "X-Area": urllib.parse.quote(self.server.remarks.area),
        }
        more = {key.replace("_", "-"): value for key, value in more.items()}
        for key, value in {"Content-Type": kind, "Content-Length": str(len(body)), **safe, **more}.items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _fail(self, status: int, words: str) -> None:
        # Closed, because the rest of a request that was not read must not pass for the next one.
        self._send(status, json.dumps({"error": words}).encode(), Connection="close")

    def _ours(self) -> bool:
        """Whether the page itself asks. Another site that is open in the same browser could try too, under its own name."""
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        return host in self.server.names and origin in (None, f"http://{host}")

    def do_GET(self) -> None:
        if not self._ours():
            return self._fail(403, "only for the page on this computer")
        what = self.path.partition("?")[0].lstrip("/") or "index.html"
        if what in FILES:
            return self._send(200, (PAGE / what).read_bytes(), FILES[what])
        if what == "loops.json":
            version = (
                self.server.remarks.version()
            )  # asked first: if there are new loops by the time that they are read, the page tells
            return self._send(200, (self.server.folder / what).read_bytes(), X_Loops=version)
        if what == "remarks.json":
            mark, said = self.server.remarks.news(self.headers.get("If-None-Match"))
            return self._send(304 if said is None else 200, said or b"", ETag=mark)
        route = what.removeprefix("gpx/").removesuffix(".gpx")
        if what.startswith("gpx/") and route in self.server.remarks.loops:
            try:
                r = routes.read(route)
                body = output.gpx(r, checks.check(parks.load(), r, None)).encode()
            except (NoRoute, parks.NotReady) as e:
                return self._fail(503, str(e))
            return self._send(
                200, body, "application/gpx+xml", Content_Disposition=f'attachment; filename="{route}.gpx"'
            )
        self._fail(404, "there is no such page")

    do_HEAD = do_GET

    def do_PUT(self) -> None:
        if not self._ours() or self.headers.get("Content-Type", "").partition(";")[0] != "application/json":
            return self._fail(403, "only for the page on this computer")
        route, size = self.path.removeprefix("/remarks/"), self.headers.get("Content-Length", "")
        if route != LAND and not self.server.remarks.known(route):
            return self._fail(404, "there is no such loop")
        if not size.isdigit() or int(size) > LONGEST:
            return self._fail(413, "too long")
        try:
            said = json.loads(self.rfile.read(int(size)))
            if said.get("area", (area := self.server.remarks.area)) != area:
                return self._fail(409, f"this program has the loops {area} now")
            one = self.server.remarks.put(route, said)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self._fail(400, str(e))
        except OSError as e:  # the disk is full, or the like: the page keeps the words and tries again
            return self._fail(500, f"not saved: {e.strerror}")
        self._send(200, json.dumps(one, ensure_ascii=False).encode())


def main(args: list[str]) -> None:
    """`review AREA`: all loops of a part of the park on a page in the browser; with `--wlan` for others on the Wi-Fi too."""
    again = "--again" in args
    port = next((int(a[7:]) for a in args if re.fullmatch(r"--port=\d+", a)), PORT)
    words = " ".join(a for a in args if not a.startswith("--")).strip()
    here = sorted(f.parent for f in (parks.DATA / "review").glob("*/loops.json"))
    if not words and len(here) == 1:
        words = _read(here[0] / "loops.json", {})["area"]
    if not words:
        sys.exit('Name a part of the park: review "west of Võsu", or "Harjumaa".')
    folder, say = _folder(words), lambda text: print(text, flush=True)
    if again or not (folder / "loops.json").exists():
        say(f"Searching all loops {words}. For a large part of the park this takes some minutes.")
        build(words, say=say)
    try:
        server = _Server(folder, port)
    except OSError:
        sys.exit(
            f"Port {port} is taken. Perhaps the page is there already: http://127.0.0.1:{port}/. Else add --port=8808."
        )
    say(
        f"http://127.0.0.1:{port}/ has {len(server.remarks.loops)} loops. What you say is kept in {folder}. Stop with Ctrl+C."
    )
    if "--wlan" in args:
        if wifi := _wlan():
            address, near = wifi
            other = _Server(folder, server.server_port, address, server.remarks, near)
            threading.Thread(target=other.serve_forever, daemon=True).start()
            say(f"http://{address}:{other.server_port}/ on the Wi-Fi: whoever is on it can read and change everything.")
        else:
            say("This computer is on no Wi-Fi now, so the page is only here.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        say("Stopped.")
