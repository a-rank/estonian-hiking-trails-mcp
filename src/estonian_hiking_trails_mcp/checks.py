"""Checks a route against the local copy of the map: may one walk there on that day, on what, and what is uncertain.

Everything is measured from the line alone, not from what the planner knew, so a GPX file made elsewhere gets the same
check, and the planner's own mistakes would show.
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point

from . import coords, tracks
from . import park as parks
from .park import WAY_NAMES, Park
from .routes import SAME_DITCH, NoRoute, Route, meets_itself, walked_again, with_exit

SOFT_NAMES = tuple(w for w, soft in zip(WAY_NAMES, parks.SOFT) if soft)
STEP = 10  # metres between the points where the ground is looked up
# How fast one walks, in km/h and with short stops, measured on 190 km of recorded walks. With no way on a map the land counts: among trees
# and in bogs it was 2.4 on the whole, but 2 and less along ridges, where trees lie fallen. The slower one is taken: better back too early
# than in the dark.
PACE = {"path": 3.7, "earth road": 4.3, "forest ride": 3.2, "power line": 3.2, "beach": 3.0, "shore": 3.0}
PACE |= {w: 4.5 for w in WAY_NAMES if w not in SOFT_NAMES}
ROUGH, OPEN = 2.0, 3.0  # with no way: among trees and in bogs, and over open land
UP = 600  # metres of climb that take an hour more
NOT_IN_DATA = (
    "Fences, private-road, no-entry and no-parking signs, fallen trees, fresh logging, and how wet the ground is on "
    "the day. Nobody has tried out this route as a whole: it is put together from maps, and from the owner's own tracks "
    "where the check says so."
)
APART = 200  # metres: a GPX track with a longer gap between its parts is no single walk


TO_START = "Way to the start from "  # how a GPX file names the way that is no part of a route
FROM_END = "Way from the end to "  # and one on to a stop, in files of before 2026-12-25, see `routes.with_exit`


def _one_walk(parts: list[list[tuple[float, float]]], file: Path) -> tuple[LineString | None, str]:
    """The parts of a GPX track as one line, and a remark about it. A receiver begins a new part after a pause: the line goes
    straight on over a short gap, and the remark tells where; nobody walked over a long one."""
    lines, jumps, at = [], [], 0.0
    for points in parts:
        lat, lon = np.array(points, dtype=float).T
        if not ((np.abs(lat - 58.5) < 2.5) & (np.abs(lon - 25) < 5)).all():
            raise NoRoute(f"{file} has points outside Estonia, or that are no coordinates.")
        xy = np.c_[coords.x_y(lat, lon)]
        if lines and (gap := float(np.hypot(*(xy[0] - lines[-1][-1])))) > 1:
            jumps.append((at, gap))
            at += gap
        lines.append(xy)
        at += float(np.hypot(*np.diff(xy, axis=0).T).sum())
    if jumps and (widest := max(gap for _, gap in jumps)) > APART:
        raise NoRoute(
            f"A track in {file} has {len(lines)} parts, up to {widest / 1000:.1f} km from each other. Save the part that you "
            "want to check as a file of its own."
        )
    xy = np.concatenate(lines) if lines else np.empty((0, 2))
    if at - sum(gap for _, gap in jumps) < 50:
        return None, ""
    told = ", ".join(f"{_km(m)} ({gap:.0f} m)" for m, gap in jumps if gap > 15)
    return LineString(xy), f"km {told}: the recording has a gap; a straight line was checked there" if told else ""


def from_gpx(path: str) -> Route:
    """The longest track or route of a GPX file. In a file that this server made, with the way to its start."""
    file = Path(path).expanduser()
    try:
        found = coords.gpx(file)
    except (OSError, ValueError) as e:
        raise NoRoute(f"Can't read {file}: {e if isinstance(e, OSError) else 'it is no GPX file'}.") from None
    lines, access, leave = [], None, None
    for name, parts in found:
        try:
            points = [[(float(lat), float(lon)) for lat, lon, _ in part] for part in parts]
        except (TypeError, ValueError):
            raise NoRoute(f"{file} has a point without coordinates.") from None
        name = name or file.stem
        points = [some for some in points if len(some) > 1]  # a part of one point is no walk
        if points and name.startswith((TO_START, FROM_END)):
            xy = np.c_[coords.x_y(*np.array(points[0]).T)]
            metres = round(float(np.hypot(*np.diff(xy, axis=0).T).sum()))
            way = {"place": name.removeprefix(TO_START), "metres": metres, "points": [tuple(v) for v in xy.tolist()]}
            access, leave = (way, leave) if name.startswith(TO_START) else (access, way)
        else:
            line, remark = _one_walk(points, file)
            if line:
                lines.append(Route(file.stem, name, [], line, remark=remark))
    if not lines:
        raise NoRoute(f"{file} has no track or route of 50 m or more.")
    best = max(lines, key=lambda r: r.line.length)
    rest = [f"{r.name} ({r.line.length / 1000:.1f} km)" for r in lines if r is not best]
    more = f"the file has more tracks, which were not checked: {', '.join(rest[:5])}" if rest else ""
    remark = "; ".join(v for v in (best.remark, more) if v)
    return with_exit(replace(best, access=access, remark=remark), leave)


WINTER = ("12", "01", "02", "03")


def _km(metres: float) -> float:
    return round(metres / 1000, 2)


def _stretches(labels: list, line: LineString) -> list[tuple[float, float, object]]:
    """Runs of equal labels along the line: (from km, to km, label)."""
    out, begin = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[begin]:
            out.append((_km(begin * STEP), _km(min(i * STEP, line.length)), labels[begin]))
            begin = i
    return out


def _where(flags: list, line: LineString, least: float = 0.0) -> str:
    """The stretches of so many km or more where something is so: "0.1 to 0.3, 1.2 to 1.5"; nothing if there are none."""
    return ", ".join(f"{a} to {b}" for a, b, on in _stretches(flags, line) if on and round(b - a, 2) >= least)


def ground(park: Park, line: LineString) -> tuple[np.ndarray, np.ndarray]:
    """The way under each point of the line: its edge number, or -1 where no way is mapped within 15 m.

    Where ways meet, the one counts that the line follows to both sides, and of two that are about as near the one to walk on.
    """
    at = np.arange(STEP / 2, line.length, STEP) if line.length > STEP / 2 else np.array([line.length / 2])
    points = shapely.line_interpolate_point(line, at)
    net, edges = park.network, np.full(len(points), -1)
    i, e = net.index.query_nearest(points, max_distance=15, all_matches=False)
    edges[i] = e
    i, e = net.index.query(points, predicate="dwithin", distance=1.0)
    aside = [shapely.line_interpolate_point(line, np.clip(at[i] + d, 0, line.length)) for d in (-4, 4)]
    i, best = coords.nearest(i, sum(shapely.distance(p, net.lines[e]) for p in aside) + 0.5 * ~net.good[e])
    edges[i] = e[best]
    return points, edges


def drawn(park: Park, line: LineString) -> list[str]:
    """What the line runs on, as a map shows it: "hard" for asphalt and gravel, "" where no way is mapped."""
    net = park.network
    return ["" if e < 0 else "hard" if net.surfaced[e] else WAY_NAMES[net.way[e]] for e in ground(park, line)[1]]


def hours(park: Park, line: LineString, points: np.ndarray, edges: np.ndarray, up: float) -> float:
    """How long the walk takes, with short stops: the ground under each point has its pace, and `up` are the metres of climb."""
    rough = park.woods.at(*shapely.get_coordinates(points).T)
    rough[park.wetlands.index.query(points, predicate="intersects")[0]] = True
    ways = [WAY_NAMES[park.network.way[e]] if e >= 0 else None for e in edges]
    pace = np.array([PACE.get(way, ROUGH if slow else OPEN) for way, slow in zip(ways, rough)])
    return line.length / 1000 * float(np.mean(1 / pace)) + up / UP


def climb(line: LineString) -> dict:
    """Heights along the line. The sum of small bumps depends on the smoothing, so the climb is a rough figure."""
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length, 20)))
    z = parks.heights(p[:, 0], p[:, 1])
    smooth = np.convolve(np.pad(z, 2, "edge"), np.ones(5) / 5, "valid")
    steps = np.diff(smooth)
    return {
        "climb_m": round(float(steps[steps > 0].sum())),
        "lowest_m": round(float(z.min())),
        "highest_m": round(float(z.max())),
    }


def _steep(line: LineString) -> list[str]:
    """Where it goes steeply up or down: the steepest 20 m of each such place."""
    at = np.arange(0, line.length - 20, 5.0)
    a, b = (parks.heights(*shapely.get_coordinates(shapely.line_interpolate_point(line, s)).T) for s in (at, at + 20))
    slope, found = (b - a) / 20, []
    for i in np.argsort(-np.abs(slope), kind="stable"):
        if abs(slope[i]) <= parks.STEEP:
            break
        if all(abs(at[i] - other) > 60 for other, _ in found):
            found.append((at[i], slope[i]))
    return [f"km {_km(m + 10)}: steep, {abs(s):.0%} {'up' if s > 0 else 'down'} over 20 m" for m, s in sorted(found)]


def _streams(park: Park, line: LineString) -> tuple[int, list[tuple[float, str, Point]]]:
    """How often it crosses a stream, and where it does so with no bridge, footbridge or culvert within 12 m on any map: metres,
    what it is, the place. A road bridges the streams that it crosses itself, but not one that it only runs beside."""
    net, (pieces, begin) = park.network, coords.legs(line)
    spots = []
    for a, b in zip(*park.streams.index.query(pieces, predicate="intersects")):
        for part in shapely.get_parts(pieces[a].intersection(park.streams.shapes[b])):
            p = shapely.point_on_surface(part)
            spots.append((float(begin[a] + pieces[a].project(p)), int(b), p))
    found, seen, last = [], 0, {}
    spots.sort(key=lambda v: v[0])
    places, which = np.array([p for *_, p in spots], dtype=object), np.array([i for _, i, _ in spots], dtype=int)
    bridged = parks.bridged(park.streams, park.crossings, places, which)
    for (at, i, p), bridge in zip(spots, bridged):
        if at - last.get(i, -9) < 1:  # a corner of the line lies on the stream
            continue
        last[i] = at
        seen += 1
        roads = net.index.query(p, predicate="dwithin", distance=12)
        roads = net.lines[roads[~parks.SOFT[net.way[roads]]]]
        # Nan where they don't meet.
        over = shapely.distance(p, shapely.intersection(roads, park.streams.shapes[i])) <= 12
        if not over.any() and not bridge:
            kind, width = park.streams.values[i]
            words = f"{kind}, { {1: '1-2 m', 2: '2-4 m', 4: '4-6 m', 6: '6-8 m'}.get(width, 'over 8 m') } wide"
            if found and at - found[-1][0] <= SAME_DITCH and words == found[-1][1]:
                seen -= 1  # where ditches meet, one jump gets over all
            else:
                found.append((at, words, p))
    return seen, found


def _bare(line: LineString, at: float, metres: float, covers: list[tuple[STRtree, float]]) -> float:
    """How many metres of a stretch lie further from all of some shapes than a distance that is given with each of them."""
    spots = shapely.line_interpolate_point(line, np.arange(at + 1, at + metres, 2))
    free = np.ones(len(spots), bool)
    for shapes, within in covers:
        free[shapes.query(spots, predicate="dwithin", distance=within)[0]] = False
    return 2.0 * int(free.sum())


def _in_water(park: Park, line: LineString, told: list[float]) -> list[tuple[float, str]]:
    """Where a line runs in a river, a lake or a quagmire, as the map draws it, with no bridge or road over that stretch;
    `told` are the crossings that are listed anyway."""
    out, net = [], park.network
    e = net.index.query(line, predicate="dwithin", distance=5)
    hard = STRtree(net.lines[e[~parks.SOFT[net.way[e]]]])
    near = park.crossings.shapes[park.crossings.index.query(line, predicate="dwithin", distance=12)]
    bridges = STRtree(near[parks.leads_over(near, park.water.index)])
    for at, metres, name in park.water.along(line):
        wet = _bare(line, at, metres, [(bridges, 12), (hard, 3)])
        if wet > 3 and not (metres < 45 and any(at - 15 < t < at + metres + 15 for t in told)):
            out.append((at, f"{wet:.0f} m lie in the water on the map ({name}): keep to the bank"))
    return out


def _in_bogs(park: Park, line: LineString, ways: list) -> list[tuple[float, float, str]]:
    """Where a line runs through a bog, but not on asphalt or gravel: after how many metres, for how many, and what bog it is, with a road or
    path or without one."""
    how = {way: "with no road or path" for way in (*SOFT_NAMES, None)} | dict.fromkeys(parks.FIRM, "on a road or path")
    out = []
    for at, metres, bog in park.wetlands.along(line):
        cuts = [at, *np.arange(at // STEP + 1, np.ceil((at + metres) / STEP)) * STEP, at + metres]
        steps = [(a, b, how.get(ways[min(int((a + b) / 2 // STEP), len(ways) - 1)])) for a, b in zip(cuts, cuts[1:])]
        for words, some in itertools.groupby(steps, lambda step: step[2]):
            if words:
                some = list(some)
                out.append((some[0][0], some[-1][1] - some[0][0], f"{bog} {words}"))
    return out


def _over_fields(park: Park, line: LineString) -> list[tuple[float, str]]:
    """Where a line leads over a field with no road or path of the official map."""
    net = park.network
    e = net.index.query(line, predicate="dwithin", distance=5)
    ways = STRtree(net.lines[e[net.official[e]]])
    stretches = [(at, _bare(line, at, metres, [(ways, 4)])) for at, metres, _ in park.fields.along(line)]
    return [(at, f"{m:.0f} m over a field, with no road or path on the official map") for at, m in stretches if m > 10]


def _roads(park: Park, line: LineString, loop: bool) -> tuple[list[str], list[str]]:
    """The roads that it crosses or walks along, or begins and ends at: the major ones of asphalt, and the others."""
    net, (pieces, begin) = park.network, coords.legs(line)
    i, e = net.index.query(pieces, predicate="dwithin", distance=0.2)  # a saved route is rounded to 1 cm
    hard = parks.ROADS[net.way[e]] | net.gravelled[e]
    i, e = i[hard], e[hard]
    parts, which = shapely.get_parts(
        shapely.intersection(pieces[i], shapely.buffer(net.lines[e], 0.25)), return_index=True
    )
    ends = [begin[i[which]] + shapely.line_locate_point(pieces[i[which]], shapely.get_point(parts, k)) for k in (0, -1)]
    size = np.where(parks.ROADS[net.way], net.way, -1)
    kind = lambda k: "gravel road by OpenStreetMap" if net.gravelled[k] else WAY_NAMES[net.way[k]]  # noqa: E731
    name = lambda k: f"{kind(k)} {net.road[k]}".strip()  # noqa: E731
    meets = sorted(zip(np.minimum(*ends).tolist(), np.maximum(*ends).tolist(), e[which].tolist()))

    def told(major: bool, taken: list) -> list[tuple]:
        """From, to, the road: one entry for each time that one walks along a road, and one for each junction, with its largest
        road. A small road at a crossing with a major one is left out."""
        mine: dict[str, list[list]] = defaultdict(list)
        for a, b, k in (v for v in meets if parks.MAJOR[net.way[v[2]]] == major):
            runs = mine[name(k)]
            if runs and a - runs[-1][1] <= 20:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b, k])
        runs = [run for some in mine.values() for run in some]
        along = [run for run in runs if run[1] - run[0] >= 30]
        out: list[list] = []
        for a, b, k in sorted(run for run in runs if run[1] - run[0] < 30):
            if any(c - 20 < b and a < d + 20 for c, d, _ in (*along, *taken)):
                continue
            if out and a - out[-1][1] <= 20:
                out[-1] = [out[-1][0], max(out[-1][1], b), max(out[-1][2], k, key=lambda n: size[n])]
            else:
                out.append([a, b, k])
        if loop and len(out) > 1 and out[0][0] + line.length - out[-1][1] <= 20:  # the start is the end
            last = out.pop()
            out[0][2] = max(out[0][2], last[2], key=lambda n: size[n])
        return sorted([*along, *out])

    def words(a: float, b: float, k: int) -> str:
        return f"km {_km((a + b) / 2)} {name(k)}" if b - a < 30 else f"km {_km(a)} to {_km(b)} along {name(k)}"

    major = told(True, [])
    return [words(*v) for v in major], [words(*v) for v in told(False, major)]


def _own_path(line: LineString) -> str:
    """Whether a route crosses or repeats its own path, and where."""
    again = [
        f"km {_km(a)} meets km {_km(b)}"
        if not metres
        else f"km {_km(a)} to {_km(a + metres)} is walked again about km {_km(b)}"
        for a, b, metres in meets_itself(line)
    ]
    return "no" if not again else "; ".join(again[:6]) + (f"; and {len(again) - 6} more" if len(again) > 6 else "")


def _closed(park: Park, line: LineString, day: dt.date | None, points: np.ndarray, ways: list) -> list[dict]:
    """The ban zones that a line runs through: how far, where, and how much of it off the roads, where the ban counts."""
    inside: dict[int, list] = defaultdict(list)
    for i, at, metres in coords.passes(line, np.array([z.shape for z in park.zones])):
        inside[i].append((at, metres))
    out = []
    for i, zone in enumerate(park.zones):
        if (metres := sum(m for _, m in inside[i])) <= 1:
            continue
        within = shapely.covered_by(points, zone.shape)
        off = (None, "path", "own track", "forest ride", *parks.WILD)  # None: no way is mapped there at all
        out.append(
            {
                "zone": zone.name,
                "closed": zone.season,
                "metres_inside": round(metres),
                "metres_off_the_roads": STEP * sum(w in off for w, on in zip(ways, within) if on),
                "from_km": [_km(at) for at, _ in inside[i]],
                "wording": zone.wording,
                **({"closed_that_day": zone.closed_on(day)} if day else {}),
            }
        )
    return out


# One can walk over a raised bog, but hardly over another one where no road or path leads.
SOAKED = tuple(f"{bog} with no" for name, bog in parks.WETLANDS.items() if name != "Raba")
# What a choice between routes has to know.
DANGER = ("no bridge", "in the water", "through a yard", "over a field", *SOAKED)
SMALL = "1-2 m wide"  # a ditch that one steps over


def _on_the_way(park: Park, way: dict, day: dt.date | None) -> dict:
    """The way between a route and a stop or the car, put through the same check as the route itself."""
    full = check(park, Route("", "", [], LineString(way["points"])), day)
    keep = ("major_asphalt_roads_crossed", "closed_zones_on_the_route", "closed_zones_at_its_edge", "ground")
    return {"place": way["place"], "metres": way["metres"], **{k: full[k] for k in (*keep, "look_at_on_site")}}


def _road(net, e: int) -> str:
    return f"{WAY_NAMES[net.way[e]]} {net.road[e]}".strip()


def _roads_beside(net, here: Point) -> tuple[np.ndarray, np.ndarray]:
    """The roads for cars, and how far each is from a spot."""
    roads = np.flatnonzero(net.open & parks.ROADS[net.way])
    return roads, shapely.distance(net.lines[roads], here)


def _parking(park: Park, spot: tuple[float, float]) -> tuple[str, list[str]]:
    """Where the car stands, in words, and what to look at there."""
    net, here = park.network, Point(spot)
    roads, gaps = _roads_beside(net, here)
    e = min(roads[gaps <= gaps.min() + 1], key=lambda e: net.way[e])  # at a junction the smaller road
    look = []
    if any(park.parcels.values[i][0] == "private" for i in park.parcels.index.query(here, predicate="intersects")):
        look.append("the car: it stands on private land, where it needs the owner's permission")
    if WAY_NAMES[net.way[e]] == "main road":
        look.append("the car: this is a main road, so leave it well off the carriageway")
    return f"{coords.text(*spot)}, on a {_road(net, e)}", look


def _with_no_path(ways: list, days: list[str], line: LineString) -> list[str]:
    """Where the line follows land and not a path of a map, and where only a track of the owner shows the way."""
    out = []
    for kind, words in (
        ("no path", "no path, straight on to the next way"),
        ("ditch bank", "no path on the map, along the bank of a ditch"),
        ("river bank", "no path on the map, along the bank of a river or stream; it may be wet or overgrown"),
        ("ridge", "no path on the map, along a ridge or the edge of a terrace"),
        ("power line", "no path on the map, along the open strip under a power line"),
        ("beach", "no path on the map, along a sandy beach; high water may cover it"),
        ("shore", "no path on the map, along the sea shore, over stones or wet meadow; high water may cover it"),
    ):
        if some := _where([w == kind for w in ways], line, 0.03):
            out.append(f"km {some}: {words}")
    for day in sorted(set(days) - {""}):
        frost = "; that was in winter, and without frost a bog or a ditch may stop you" if day[5:7] in WINTER else ""
        when = "in a track of yours that has no date" if day == tracks.UNDATED else f"in your own track of {day}"
        if some := _where([d == day for d in days], line, 0.05):
            out.append(f"km {some}: on no map, but {when}{frost}")
    return out


def check(park: Park, route: Route, day: dt.date | None) -> dict:
    """Everything the map data can say about a route. The user decides about closed zones, so they are told in full."""
    line, net = route.line, park.network
    points, edges = ground(park, line)
    ways = [WAY_NAMES[net.way[e]] if e >= 0 else None for e in edges]
    way_at = lambda metres: ways[min(int(metres // STEP), len(ways) - 1)]  # noqa: E731
    share = lambda flags: round(float(np.mean(flags)), 2)  # noqa: E731

    closed, beside = _closed(park, line, day, points, ways), []
    for zone in park.zones:
        if zone.name in {z["zone"] for z in closed} or (gap := line.distance(zone.shape)) >= 100:
            continue
        near = shapely.shortest_line(line, zone.shape).coords[0]
        along = STEP * int(shapely.dwithin(points, zone.shape, 15).sum())
        fact = {"zone": zone.name, "closed": zone.season, "metres_away": round(gap)}
        fact |= {"km": _km(line.project(Point(near))), "metres_along": along}
        beside.append(fact | ({"closed_that_day": zone.closed_on(day)} if day else {}))

    land, private = defaultdict(float), set()
    for _, metres, (owner, number) in park.parcels.along(line):
        land[owner] += metres
        if owner == "private" and metres > 5:
            private.add(number)
    yards = [
        f"{_km(at)} ({metres:.0f} m)"
        for at, metres, _ in park.yards.along(line)
        if metres > 5 and way_at(at + metres / 2) not in ("public road", "main road")
    ]
    crossed, open_streams = _streams(park, line)
    wet, bogs = _in_bogs(park, line, ways), defaultdict(float)
    for _, metres, kind in wet:
        bogs[kind] += metres / 1000
    outside = lambda e, w: (  # noqa: E731
        "no way mapped"
        if e < 0
        else f"{w}, hard in OpenStreetMap"
        if net.gravelled[e]
        else f"{w} through a fen"
        if net.soaked[e]
        else f"{w} outside the forest"
        if w in SOFT_NAMES
        else _road(net, e)
    )
    other = [
        {"from_km": a, "to_km": b, "ground": label}
        for a, b, label in _stretches(
            [None if e >= 0 and net.good[e] else outside(e, w) for e, w in zip(edges, ways)], line
        )
        if label
    ]
    unmapped = [
        {"from_km": a, "to_km": b}
        for a, b, none in _stretches([w is None for w in ways], line)
        if none and b - a >= 0.03
    ]
    doubt = [e >= 0 and net.sure[e] == 0 for e in edges]
    # By the tracks themselves.
    been = tracks.follow(np.array([line], dtype=object), park.walks.shapes, tracks.BESIDE)[2] >= 0
    broken = [e >= 0 and net.broken[e] for e in edges]
    beyond = line.difference(park.covered).length
    sights, camps = _beside(park, line)

    look = [f"{route.remark}"] if route.remark else []
    look += [f"km {_km(at)}: {s}, no bridge or culvert mapped ({coords.text(p.x, p.y)})" for at, s, p in open_streams]
    look += [f"km {u['from_km']} to {u['to_km']}: no way is mapped here" for u in unmapped]
    look += [
        f"km {a} to {b}: no way is mapped here; the clearing goes on straight ahead, {(b - a) * 1000:.0f} m further"
        for a, b, off in _stretches(broken, line)
        if off
    ]
    look += _with_no_path(ways, [net.walked[e] if e >= 0 and net.own[e] else "" for e in edges], line)
    if alone := _where([d and not b for d, b in zip(doubt, broken)], line, 0.05):
        look.append(
            f"km {alone}: only one map shows a way here, the other and the trees do not; look at the backgrounds "
            "relief and trees"
        )
    if rides := _where([w == "forest ride" for w in ways], line, 0.05):
        look.append(f"km {rides}: along forest rides, cleared lines that may be overgrown or wet")
    if perhaps := _where([e >= 0 and net.good[e] and net.graded[e] >= 0.5 for e in edges], line, 0.05):
        look.append(f"km {perhaps}: earth in the official map, but a good track in OpenStreetMap: perhaps gravel")
    look += _steep(line)
    look += [
        f"km {_km(at)}: {metres:.0f} m of {kind}"
        for at, metres, kind in wet
        if metres > (parks.FEN if kind.startswith(SOAKED) else 20)
    ]
    look += [f"km {_km(at)}: {words}" for at, words in _in_water(park, line, [at for at, *_ in open_streams])]
    look += [f"km {_km(at)}: {words}" for at, words in _over_fields(park, line)]
    if yards:
        look.append(
            f"km {', '.join(yards)}: through a yard; if the road there is private, it is closed unless the owner agrees"
        )
    look += [
        f"km {_km(line.project(shapely.centroid(park.barriers.shapes[i])))}: a barrier for vehicles"
        for i in park.barriers.index.query(line, predicate="dwithin", distance=5)
    ]
    look += [
        f"km {z['km']}: the edge of {z['zone']} is {z['metres_away']} m away, closed off the road {z['closed']}; "
        "stay on the way"
        for z in beside
    ]
    major, others = _roads(park, line, route.is_loop)
    stands, about_car = _parking(park, route.car) if route.car else ("", [])
    look += about_car
    if beyond > 1:
        look.append(f"{_km(beyond)} km lie more than {parks.MARGIN} m outside the park: nothing was checked there")

    length = line.length
    height = climb(line)
    return {
        "route": route.id,
        "name": route.name,
        "km": round(length / 1000, 1),
        "loop": route.is_loop,
        "crosses_itself": _own_path(line),
        "major_asphalt_roads_crossed": major or "none",
        "other_roads_crossed": others or "none",
        "walking_hours": round(hours(park, line, points, edges, height["climb_m"]), 1),
        **({"parking": stands} if stands else {}),
        "start": coords.text(*line.coords[0]),
        "start_place": _arrive(park, line.coords[0], route.access, bool(stands), route.is_loop),
        "end": coords.text(*line.coords[-1]),
        "end_place": "back at the start" if route.is_loop else _arrive(park, line.coords[-1], None),
        "date": day.isoformat() if day else "any day of the year",
        "closed_zones_on_the_route": closed,
        "closed_zones_at_its_edge": [z for z in beside if z["metres_along"]],
        "ground": {w: share([v == w for v in ways]) for w in WAY_NAMES if w in ways}
        | ({"no way mapped": share([v is None for v in ways])} if None in ways else {}),
        "along_ridges": share([net.high[e] if e >= 0 else 0 for e in edges]),
        "km_in_bogs": {kind: v for kind, km in sorted(bogs.items()) if (v := round(km, 2))} or "none",
        "km_off_forest_ways": round(sum(o["to_km"] - o["from_km"] for o in other), 2),
        "off_forest_ways": other,
        "km_unconfirmed": round(sum(doubt) * STEP / 1000, 2)
        if park.complete
        else "not compared with a second source yet",
        "on_marked_trails": share([e >= 0 and net.marked[e] > 0.5 for e in edges]),
        **({"walked_before": share(been)} if len(park.walks.shapes) else {}),
        "walked_twice": round(walked_again(line), 2),
        **height,
        "forest": round(float(park.woods.share(np.array([line]))[0]), 2),
        "land_km": {k: round(v / 1000, 1) for k, v in sorted(land.items(), key=lambda v: -v[1])},
        "private_parcels": len(private),
        "streams": "none crossed"
        if not crossed
        else f"{crossed} crossed, "
        + (
            f"{len(open_streams)} of them with no bridge or culvert mapped"
            if open_streams
            else "each with a bridge, a culvert or a road over it"
        ),
        "sights": sights,
        "camp_sites_within_500_m": camps,
        "look_at_on_site": look,
        **({"the_way_to_the_start": _on_the_way(park, route.access, day)} if route.access else {}),
        "not_in_data": NOT_IN_DATA,
        "data_date": park.date,
    }


def _arrive(park: Park, spot: tuple[float, float], way: dict | None, car: bool = False, loop: bool = False) -> str:
    """How one gets to an end of the route, so that an agent need not look it up."""
    if car and not way:
        return "right at the car"
    net, here = park.network, Point(spot)
    stops = [p for p in park.places if p.kind == "bus stop" or p.kind == "car park" and car]
    stop = min(stops, key=lambda p: (np.hypot(p.x - spot[0], p.y - spot[1]), p.kind, p.name))
    gap = np.hypot(stop.x - spot[0], stop.y - spot[1])
    if gap <= 100 and not car and not park.beyond_a_river(spot, (stop.x, stop.y)):
        return f"at {stop.kind} {stop.name}".replace("car park car park", "a car park")
    if way:
        return (
            f"{way['metres']} m on foot from {way['place']}".replace("car park car park", "a car park")
            + (f", {way['off_forest_ways']} m of it on other ground" if "off_forest_ways" in way else "")
            + (", and the same way back" if loop else "")
        )
    roads, gaps = _roads_beside(net, here)
    road, straight = roads[np.argmin(gaps)], float(gaps.min())
    wet = park.beyond_a_river(*shapely.get_coordinates(shapely.shortest_line(here, net.lines[road])))
    node = int(np.argmin(np.hypot(*(net.nodes - spot).T)))
    beside = float(np.hypot(*(net.nodes[node] - spot)))
    far, leaves = (v[node] for v in park.from_road)
    stop = f"the nearest {stop.kind} is {stop.name}, {gap:.0f} m away"
    # A straight line says little where a river lies between, or where the ways lead round something else.
    if wet or straight > 50 and far + beside > straight + 100:
        if np.isfinite(far) and beside <= 60 and not park.beyond_a_river(spot, net.nodes[node]):
            road = min(roads[(net.ends[roads] == leaves).any(1)], key=lambda e: net.way[e])
            words = f"{far + beside:.0f} m on foot from a {_road(net, road)}, by the ways on the map"
            return f"{words}; {stop} in a straight line"
        if wet:
            words = f"{straight:.0f} m from a {_road(net, road)} in a straight line, but beyond a river, and no way leads there"
            return f"{words}; {stop} in a straight line"
    return f"{straight:.0f} m from a {_road(net, road)}; {stop}, both in a straight line"


def _beside(park: Park, line: LineString) -> tuple[list[dict], list[dict]]:
    spots = [p for p in park.places if p.kind in ("sight", "camp site")]
    gaps = shapely.distance(shapely.points([(p.x, p.y) for p in spots]), line)
    describe = lambda p, gap: {
        "km": _km(line.project(Point(p.x, p.y))),
        "name": p.name,
        "what": p.what,  # noqa: E731
        "metres_away": round(float(gap)),
        "at": coords.text(p.x, p.y),
    }
    sights = [describe(p, g) for p, g in zip(spots, gaps) if p.kind == "sight" and g <= 80]
    camps = [describe(p, g) for p, g in zip(spots, gaps) if p.kind == "camp site" and g <= 500]
    return sorted(sights, key=lambda v: v["km"]), sorted(camps, key=lambda v: v["km"])


def summary(full: dict) -> dict:
    """The part of a check that helps to choose between routes."""
    keep = (
        "route",
        "name",
        "km",
        "loop",
        "crosses_itself",
        "major_asphalt_roads_crossed",
        "other_roads_crossed",
        "walking_hours",
        "parking",
        "start",
        "start_place",
        "ground",
        "along_ridges",
        "km_in_bogs",
        "km_off_forest_ways",
        "km_unconfirmed",
        "on_marked_trails",
        "walked_before",
        "climb_m",
        "private_parcels",
    )
    out = {k: full[k] for k in keep if k in full}
    if not full["loop"]:
        out |= {"end": full["end"], "end_place": full["end_place"]}
    out["sights"] = list(dict.fromkeys(re.sub(r" \(\d+\)$", "", s["name"]) for s in full["sights"]))[:8]
    out["closed_zones"] = zones_in_words(full)
    out["things_to_look_at_on_site"] = len(full["look_at_on_site"])
    if part := full.get("the_way_to_the_start"):
        roads = part["major_asphalt_roads_crossed"]
        told = [
            *(roads if roads != "none" else []),
            *(s for s in part["look_at_on_site"] if any(d in s for d in DANGER) and SMALL not in s),
        ]
        out["the_way_to_the_start"] = told or "nothing special"
    return out


def zones_in_words(full: dict) -> list[str] | str:
    """The closed zones of a check, one line each, those on the way to the start too; "none" if there are none."""
    out = []
    that_day = {True: ", also on that day", False: ", but not on that day", None: ""}
    season = lambda z: f"{z['zone']}: closed {z['closed']}{that_day[z.get('closed_that_day')]}"  # noqa: E731
    for name, part in (("the route", full), ("the way to the start", full.get("the_way_to_the_start"))):
        if not part:
            continue
        for z in part["closed_zones_on_the_route"]:
            out.append(f"{season(z)}; {z['metres_inside']} m of {name}, from km {z['from_km'][0]}")
        for z in part["closed_zones_at_its_edge"]:
            along = f"runs along its edge for {z['metres_along']} m at km {z['km']}"
            out.append(f"{season(z)}; {name} is outside, but {along}")
    return out or "none"
