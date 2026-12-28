"""Land that one can follow though no map has a way there: beaches, the banks of ditches and rivers, the open strips under
power lines, ridges, and short straight links from one way to the next.

Every function takes the plain layers and gives lines in easting and northing.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from . import coords
from .loops import trail

NARROW = ("1-2 m", "2-4 m")  # streams that one gets over without a bridge
CELL = 10  # metres between the heights
# Metres above the water, by heights every 10 m: a river bank that lies lower is too wet to walk for much of the year. This is what 0.3 m
# on the ground comes to: with heights every metre, as many km turn out to be higher than that as are missed. Of the low banks on wet soil
# it finds 93 %.
SWAMP = 0.25
RING = 500  # a link that closes a smaller ring than this, in metres, leads nowhere new


def _merged(lines) -> np.ndarray:
    """Lines joined end to end, up to where three or more meet."""
    whole = shapely.union_all(lines)
    return shapely.get_parts(shapely.line_merge(whole) if whole.geom_type != "LineString" else whole)


def beaches(shore: np.ndarray, sands: np.ndarray, sandy: bool = True, shortest: float = 60) -> np.ndarray:
    """The edge of the sea where there is sand, or where there is none."""
    cut = shapely.intersection if sandy else shapely.difference
    lines = _merged(cut(shapely.union_all(shore), shapely.buffer(shapely.union_all(sands), 15)))
    return shapely.simplify(lines[shapely.length(lines) >= shortest], 3)


def _strokes(lines: np.ndarray, turn: float = 35) -> np.ndarray:
    """Lines joined end to end, also through a junction, where one goes straight on into another."""
    parts = _merged(lines)
    parts = parts[shapely.length(parts) > 0.5]
    long, n = shapely.length(parts), len(parts)
    tips = coords.tips(parts)
    before = shapely.line_interpolate_point(np.repeat(parts, 2), np.c_[np.minimum(20, long), long - 20].clip(0).ravel())
    out = tips - shapely.get_coordinates(before)
    out /= np.maximum(np.hypot(*out.T), 1e-6)[:, None]
    i, j = cKDTree(tips).query_pairs(1.0, output_type="ndarray").T
    i, j = i[i // 2 != j // 2], j[i // 2 != j // 2]
    ahead, mate = -(out[i] * out[j]).sum(1), np.full(2 * n, -1)
    for k in np.argsort(-ahead, kind="stable"):  # the straightest first
        if ahead[k] >= np.cos(np.radians(turn)) and mate[i[k]] < 0 and mate[j[k]] < 0:
            mate[i[k]], mate[j[k]] = j[k], i[k]
    seen, whole = np.zeros(n, bool), []
    for tip in [*np.flatnonzero(mate < 0), *range(2 * n)]:  # from loose ends; what is left are rings
        points = []
        while tip >= 0 and not seen[tip // 2]:
            seen[tip // 2] = True
            points += parts[tip // 2].coords[:: -1 if tip % 2 else 1]
            tip = mate[tip ^ 1]
        if points:
            whole.append(LineString(points))
    return np.array(whole, dtype=object)


def ditch_banks(streams: np.ndarray, props: list[dict], shortest: float = 300) -> np.ndarray:
    """The banks of long ditches 2 m wide or more: on the side where fewer other ditches come in."""
    wide = [p["tyyp_tekst"] in ("Kraav", "Peakraav") and p["laius_tekst"] in ("2-4 m", "4-6 m", "6-8 m") for p in props]
    whole = _strokes(streams[wide])
    whole = shapely.simplify(whole[shapely.length(whole) >= shortest], 3)
    index, out = STRtree(streams), []
    for line in whole:
        sides = [s for d in (5, -5) if (s := shapely.offset_curve(line, d)).geom_type == "LineString" and s.length > 0]
        if sides:
            out.append(min(sides, key=lambda s: len(index.query(s, predicate="intersects"))))
    return np.array(out, dtype=object)


def strips(pieces: np.ndarray, in_forest: np.ndarray, shortest: float = 200) -> np.ndarray:
    """Power lines through the forest, where a strip is kept open under them. They come in short pieces."""
    whole = _merged(pieces[in_forest >= 0.8])
    return whole[shapely.length(whole) >= shortest]


def river_banks(areas: np.ndarray, streams: np.ndarray, props: list[dict], shortest: float = 200) -> np.ndarray:
    """The banks of rivers and streams, 7 or 8 m from the water and from bend to bend, so that none crosses its own river.

    Both banks of what is over 4 m wide. Of a narrower stream one: that with fewer other waters to cross.
    """
    natural = np.array([p["tyyp_tekst"] in ("Jõgi", "Oja") and p["laius_tekst"] != "Torus" for p in props])
    narrow = np.array([p["laius_tekst"] in NARROW for p in props])
    around = lambda shape, away, bend: shapely.buffer(shapely.buffer(shape, away + bend), -bend)  # noqa: E731
    water = shapely.union_all([*areas, *shapely.buffer(streams[natural & ~narrow], 3)])
    rings = shapely.get_parts(shapely.boundary(around(water, 8, 20)))
    out, index = [*rings[shapely.length(rings) >= shortest]], STRtree(streams)
    for line in _merged(streams[natural & narrow]):
        if line.length < shortest:
            continue
        ring = shapely.get_exterior_ring(max(shapely.get_parts(around(line, 7, 15)), key=shapely.area))
        a, b = sorted(ring.project(Point(line.coords[k])) for k in (0, -1))
        rest = shapely.line_merge(shapely.union_all([substring(ring, b, ring.length), substring(ring, 0, a)]))
        sides = [
            s for s in (substring(ring, a, b), rest) if s.geom_type == "LineString" and s.length > 0.3 * line.length
        ]
        if sides:
            out.append(min(sides, key=lambda s: (len(index.query(s, predicate="intersects")), s.length)))
    return shapely.simplify(np.array(out, dtype=object), 2)


def over_the_water(line: LineString, step: float, heights: np.ndarray, west: float, north: float) -> np.ndarray:
    """How many metres the land at a river bank stands above the water, every `step` metres: the upper quarter of the ground within 15 m
    against the lowest within 20 m. Heights every 10 m say little of one place, so the middle one of five in a row counts: what lies low
    for no more than 20 m does not show."""
    n = max(round(line.length / step), 1)
    spots = shapely.get_coordinates(shapely.line_interpolate_point(line, (np.arange(n) + 0.5) / n, normalized=True))

    def ground(within):
        some = [(a, b) for a in range(-20, 21, 5) for b in range(-20, 21, 5) if a * a + b * b <= within * within]
        x, y = np.moveaxis(spots[:, None] + np.array(some), 2, 0)
        row = np.clip((north - y) // CELL, 0, heights.shape[0] - 1).astype(int)
        return heights[row, np.clip((x - west) // CELL, 0, heights.shape[1] - 1).astype(int)]

    high = np.quantile(ground(15), 0.75, axis=1) - ground(20).min(axis=1)
    return ndimage.median_filter(high, 5, mode="nearest")


def dry_banks(
    banks: np.ndarray, heights: np.ndarray, west: float, north: float, shortest: float = 50
) -> tuple[np.ndarray, np.ndarray]:
    """River banks where they stand at least `SWAMP` above the water, and the swampy parts apart. A dry one of under `shortest` metres
    beside a swampy one is no use."""

    def parts(low):
        cuts = np.r_[0, np.flatnonzero(np.diff(low)) + 1, len(low)]
        return [(int(a), int(b)) for a, b in zip(cuts, cuts[1:])]

    dry, wet = [], []
    for bank in banks:
        low = over_the_water(bank, CELL, heights, west, north) < SWAMP
        n = len(low)
        for a, b in parts(low):
            low[a:b] |= b - a < n and (b - a) * bank.length / n < shortest
        for a, b in parts(low):
            (wet if low[a] else dry).append(substring(bank, a / n, b / n, normalized=True))
    return np.array(dry, dtype=object), np.array(wet, dtype=object)


def _crests(surface: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where a surface, looked at across, stops rising (Steger's detector of lines): the column and row of each such
    point, and the direction across it."""
    smooth = lambda *order: ndimage.gaussian_filter(surface, 1.5, order=order)  # noqa: E731
    east, south, xx, yy, xy = smooth(0, 1), smooth(1, 0), smooth(0, 2), smooth(2, 0), smooth(1, 1)
    bend = (xx + yy) / 2 - np.hypot((xx - yy) / 2, xy)  # of the surface across the line, below 0 on a crest
    turn = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    x, y = np.cos(turn), np.sin(turn)
    off = -(east * x + south * y) / np.minimum(bend, -1e-3)  # cells from here to the crest
    row, column = np.nonzero((bend < -0.02) & (np.abs(off * x) <= 0.55) & (np.abs(off * y) <= 0.55))
    x, y, off = x[row, column], y[row, column], off[row, column]
    return column + off * x, row + off * y, x, y


def ridges(heights: np.ndarray, west: float, north: float, drop: float = 1.0, shortest: float = 200) -> np.ndarray:
    """The crests of ridges, dunes and old beach walls: where the ground falls `drop` metres or more to both sides within
    50 m, over at least half of the line, and 0.7 of that everywhere. `heights` are in metres, from the north-west corner.
    The longest ways over the points of a crest are the lines.
    """
    column, row, x, y = _crests(heights)
    fall = np.min(_falls(heights, column, row, x, y), axis=0)
    return _lines_over(column, row, x, y, fall, drop, west, north, shortest)


def bog_ridges(heights: np.ndarray, west: float, north: float, bogs: np.ndarray, others: np.ndarray) -> np.ndarray:
    """In bogs, and between two that lie close together, ridges half as high and half as long as those of `ridges`: there such a one is the
    dry way through, with taller trees. Elsewhere the ground is full of such waves. Without what the `others` cover."""
    wet = shapely.get_parts(shapely.buffer(shapely.buffer(shapely.union_all(bogs), 100), -100))
    whole = shapely.union_all([shapely.Polygon(p.exterior) for p in wet if p.area > 10e4])  # with the islands in it
    low = shapely.intersection(ridges(heights, west, north, drop=0.5, shortest=100), whole)
    parts = shapely.get_parts(shapely.difference(low, shapely.union_all(shapely.buffer(others, 20))))
    return parts[(shapely.get_type_id(parts) == 1) & (shapely.length(parts) > 50)]


def edges(heights: np.ndarray, west: float, north: float, drop: float = 2.0, shortest: float = 200) -> np.ndarray:
    """The edges of terraces, escarpments and valleys: on one side the ground falls `drop` metres or more within 50 m, on
    the other it is level, and at most half a metre higher within 20 m. They are the crests of the ground less what it is
    like around, so that a step in a slope is one too. Given like `ridges`.
    """
    column, row, x, y = _crests(heights - ndimage.gaussian_filter(heights, 5))
    falls = _falls(heights, column, row, x, y)
    down, n = np.argmax(falls, axis=0), np.arange(len(column))
    rise = _falls(-heights, column, row, x, y, (1, 2))[1 - down, n]
    on_land = heights[row.astype(int), column.astype(int)] > 0.5
    fall = np.where((rise <= 0.5) & on_land, falls[down, n], 0)
    return _lines_over(column, row, x, y, fall, drop, west, north, shortest)


def _falls(heights, column, row, x, y, cells=(2, 3, 4, 5)) -> np.ndarray:
    """How far the ground falls from each point to the lowest of some cells ahead and behind, across the line."""
    ground = ndimage.gaussian_filter(heights, 0.7)
    at = lambda c, r: ndimage.map_coordinates(ground, [r, c], order=1, mode="nearest")  # noqa: E731
    lowest = [np.min([at(column + s * k * x, row + s * k * y) for k in cells], axis=0) for s in (1, -1)]
    return at(column, row) - np.array(lowest)


def _lines_over(column, row, x, y, fall, drop, west, north, shortest) -> np.ndarray:
    keep = fall >= 0.7 * drop
    points = np.c_[west + (column[keep] + 0.5) * CELL, north - (row[keep] + 0.5) * CELL]
    return _longest_ways(points, np.c_[-y[keep], -x[keep]], fall[keep] >= drop, shortest)


def _longest_ways(points: np.ndarray, along: np.ndarray, high: np.ndarray, shortest: float) -> np.ndarray:
    """Lines over points that lie one after the other in the direction `along`; at least half of each one's are `high`."""
    if len(points) < 2:
        return np.array([], dtype=object)
    pairs = cKDTree(points).query_pairs(2.1 * CELL, output_type="ndarray")
    step = points[pairs[:, 1]] - points[pairs[:, 0]]
    metres = np.maximum(np.hypot(*step.T), 0.1)
    straight = [np.abs((step * along[pairs[:, k]]).sum(1)) / metres > np.cos(np.radians(40)) for k in (0, 1)]
    pairs, metres = pairs[straight[0] & straight[1]], metres[straight[0] & straight[1]]
    tree = minimum_spanning_tree(csr_matrix((metres, pairs.T), shape=(len(points),) * 2))
    tree = tree + tree.T
    fewest, out = shortest / (1.5 * CELL), []
    todo = [np.arange(len(points))]
    while todo:
        some = todo.pop()
        here = tree[some][:, some]
        count, part = connected_components(here, directed=False)
        if count > 1:
            order, size = np.argsort(part, kind="stable"), np.bincount(part)
            groups = np.split(some[order], np.cumsum(size)[:-1])
            todo += [g for g, n in zip(groups, size) if n >= fewest]
            continue
        a = int(np.argmax(dijkstra(here, indices=0)))
        far, before = dijkstra(here, indices=a, return_predecessors=True)
        if far.max() < shortest:
            continue
        way = trail(before, a, np.argmax(far))[::-1]
        if high[some[way]].mean() >= 0.5:
            out.append(LineString(_no_hooks(points[some[way]])).simplify(5))
        if len(rest := np.setdiff1d(np.arange(len(some)), way)) >= fewest:
            todo.append(some[rest])
    return np.array(out, dtype=object)


def _no_hooks(points: np.ndarray) -> np.ndarray:
    """A line without the points where it turns back on itself."""
    while True:
        step = np.diff(points, axis=0)
        back = np.flatnonzero((step[:-1] * step[1:]).sum(1) < 0)
        if not len(back) or len(points) < 4:
            return points
        points = np.delete(points, back[0] + 1, axis=0)


def without(lines: np.ndarray, area, shapes: np.ndarray) -> np.ndarray:
    """The parts of the lines in the area that lie in none of the shapes. Much quicker than to cut the shapes out first."""
    lines = np.where(shapely.covered_by(lines, area), lines, shapely.intersection(lines, area))
    i, j = STRtree(shapes).query(lines, predicate="intersects")
    for k in np.unique(i):
        lines[k] = lines[k].difference(shapely.union_all(shapes[j[i == k]]))
    return lines[~shapely.is_empty(lines)]


def _back(
    ways: np.ndarray,
    index: STRtree,
    which: np.ndarray,
    starts: np.ndarray,
    k: np.ndarray,
    j: np.ndarray,
    at: np.ndarray,
):
    """For each place `at` which a link from the end of way `which[k]` reaches way j: how many metres it is from there back to where the
    first one starts, if that is on way j too, or on a way that goes on as way j where it ends, as one path may be drawn; else inf."""
    here = shapely.distance(starts[k], ways[j]) < 0.6
    far = np.where(here, np.abs(shapely.line_locate_point(ways[j], starts[k]) - at), np.inf)
    long, tips = shapely.length(ways), shapely.get_point(np.repeat(ways, 2), np.tile([0, -1], len(ways)))
    goes_on = defaultdict(list)  # way: another one, and how far along each of them they meet
    for a, b in STRtree(tips).query(tips, predicate="dwithin", distance=0.6).T.tolist():
        if a // 2 != b // 2:
            goes_on[a // 2].append((b // 2, long[a // 2] * (a % 2), long[b // 2] * (b % 2)))
    ways_back = defaultdict(list)
    for tip, home in index.query(starts, predicate="dwithin", distance=0.6).T.tolist():
        if home != which[tip]:
            begin = ways[home].project(starts[tip])
            for other, end, its_end in goes_on[home]:
                ways_back[tip, other].append((abs(end - begin), its_end))
    for n, pair in enumerate(zip(k.tolist(), j.tolist())):
        far[n] = min([far[n], *(metres + abs(its_end - at[n]) for metres, its_end in ways_back.get(pair, ()))])
    return far


def lead_on(
    ways: np.ndarray, follows: np.ndarray, soft: np.ndarray, wild, barriers: STRtree, level, within: float
) -> list[tuple[LineString, int, float]]:
    """From each loose end of land that one `follows`, such as a ridge, straight to the nearest way that one walks on: the line, the
    number of that way, and how many metres along it they meet. Not back to the way that it came from, unless that makes a ring of
    `RING` metres or more. Not over another way or one of the `barriers`, and only over natural land that is not too steep, see
    `short_cuts`."""
    index, some = STRtree(ways), np.flatnonzero(follows)
    which = np.repeat(some, 2)
    tips, starts = (shapely.get_point(np.repeat(ways[some], 2), np.tile(end, len(some))) for end in ([0, -1], [-1, 0]))
    k, j = index.query(tips, predicate="dwithin", distance=0.6)
    loose = np.bincount(k[j != which[k]], minlength=len(tips)) == 0
    which, tips, starts = which[loose], tips[loose], starts[loose]
    k, j = index.query(tips, predicate="dwithin", distance=within)
    other = soft[j] & (j != which[k])
    k, j = k[other], j[other]
    gap, at = shapely.distance(tips[k], ways[j]), shapely.line_locate_point(ways[j], tips[k])
    onward = shapely.length(ways[which[k]]) + gap + _back(ways, index, which, starts, k, j, at) >= RING
    k, j, gap = k[onward], j[onward], gap[onward]
    k, best = coords.nearest(k, gap)
    j = j[best]
    at = shapely.line_locate_point(ways[j], tips[k])
    ends = shapely.line_interpolate_point(ways[j], at)
    lines = shapely.linestrings(np.stack([shapely.get_coordinates(tips[k]), shapely.get_coordinates(ends)], axis=1))
    keep = (wild(lines) >= 0.95) & level(lines)
    keep[barriers.query(lines, predicate="intersects")[0]] = False
    a, b = index.query(lines, predicate="crosses")
    keep[a] = False
    # Of two that cross, or that run side by side, the shorter one.
    long, among = shapely.length(lines), STRtree(lines)
    middle = shapely.line_interpolate_point(lines, 0.5, normalized=True)
    pairs = np.concatenate(
        [among.query(lines, predicate="crosses"), STRtree(middle).query(middle, "dwithin", 5)], axis=1
    )
    others: list[list[int]] = [[] for _ in lines]
    for a, b in pairs.T.tolist():
        if a != b:
            others[a].append(b)
    for a in np.argsort(long, kind="stable"):
        if keep[a]:
            keep[others[a]] = False
    return [(line, int(i), float(m)) for line, i, m, good in zip(lines, j, at, keep) if good]


def _far_apart(graph, a: np.ndarray, b: np.ndarray, gap: np.ndarray, within: float) -> np.ndarray:
    """Whether it is much further from a to b along the ways than straight across; both are node numbers."""
    around = np.empty(len(a))
    sources, where = np.unique(a, return_inverse=True)
    for k in range(0, len(sources), 400):
        far = dijkstra(graph, indices=sources[k : k + 400], limit=5 * within)
        some = (where >= k) & (where < k + 400)
        around[some] = far[where[some] - k, b[some]]
    return around > np.maximum(5 * gap, RING)


def _graph(lines, ends, usable, size: int) -> csr_matrix:
    a, b = ends[usable].T
    long = shapely.length(lines[usable])
    return csr_matrix((np.r_[long, long], (np.r_[a, b], np.r_[b, a])), shape=(size, size))


def short_cuts(nodes, ends, lines, usable, wild, barriers: STRtree, level, within: float) -> list[tuple[int, int]]:
    """Where one can cut straight across from one way to the next: pairs of nodes up to `within` metres apart that are far
    apart along the ways. `wild` gives the share of natural land of a line and `level` whether it is not too steep;
    `barriers` are not crossed."""
    graph, on = _graph(lines, ends, usable, len(nodes)), np.unique(ends[usable])
    _, first = np.unique(np.floor(nodes[on] / 90), axis=0, return_index=True)  # one node in each square of 90 m
    on = on[np.sort(first)]
    i, j = cKDTree(nodes[on]).query_pairs(within, output_type="ndarray").T
    a, b = on[i], on[j]
    gap = np.hypot(*(nodes[a] - nodes[b]).T)
    straight = shapely.linestrings(np.stack([nodes[a], nodes[b]], axis=1))
    step = 2 * (nodes[b] - nodes[a]) / np.maximum(gap, 4)[:, None]
    inner = shapely.linestrings(np.stack([nodes[a] + step, nodes[b] - step], axis=1))
    free, index = np.ones(len(a), bool), STRtree(lines)
    free[index.query(inner, predicate="intersects")[0]] = (
        False  # another way lies between, or it crosses its own at the end
    )
    some = np.flatnonzero(free)
    spots = shapely.line_interpolate_point(
        np.repeat(straight[some], 3), np.tile([0.3, 0.5, 0.7], len(some)), normalized=True
    )
    free[some[index.query(spots, predicate="dwithin", distance=8)[0] // 3]] = False  # or runs right beside it
    free[STRtree(straight).query(barriers.geometries, predicate="intersects")[1]] = False
    some = np.flatnonzero(free)
    some = some[np.argsort(a[some], kind="stable")]
    some = some[_far_apart(graph, a[some], b[some], gap[some], within)]  # what takes longest for each comes last
    some = some[wild(straight[some]) >= 0.95]
    some = some[level(straight[some])]
    a, b, gap, straight = (v[some] for v in (a, b, gap, straight))
    middle, out = (nodes[a] + nodes[b]) / 2, []
    beside, crossing, dropped = cKDTree(middle), STRtree(straight), np.zeros(len(a), bool)
    for k in np.argsort(gap, kind="stable"):  # the short ones first, and none beside or across another
        if not dropped[k]:
            out.append((int(a[k]), int(b[k])))
            dropped[beside.query_ball_point(middle[k], 150)] = True
            dropped[crossing.query(straight[k], predicate="crosses")] = True
    return out
