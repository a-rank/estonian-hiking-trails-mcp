"""A loop that is there already, changed: led where the owner showed, off the places that they did not like, and off what is no longer
allowed. The rest of it stays as it is."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point
from shapely.ops import substring

from . import loops, routes
from .park import SHORT_CUT, WADE, Park

GONE = "leads where no way is allowed"  # what is wrong with a loop until its last such piece is led another way
SAME_WAY = 12  # metres from an old loop to a way that counts as the one that it was on
AROUND = 300  # metres to all sides of a place where a loop was changed, in which it may change further
SHOWN = 30  # metres from a spot to the way that is meant
BEGIN = 150  # and from the spot at a road where a loop could begin
ROOM = 2500  # metres around a loop in which ways are looked at
# For a loop that the owner likes:
GIVE_UP = 0.6  # what it has to be worth to give up a km of it, or to add one, where a piece is not allowed any more
DROP = 0.15  # the same where they did not like what it does there: that may be a detour of 2 km
SHOW = 0.03  # and where they showed the way
WORSE = 0.15  # how much worse a loop may get by a way that they showed
WISH = 0.4  # what it is worth in all to do what they want at one place
SAME = (0.75, 1.35)  # how short and how long it may get, against what it was
HALF = 0.5  # how much of it has to be left: else it is another loop
THIRD = 1 / 3  # the same for a loop that they do not like as it is
ON_ROAD = 600  # metres of asphalt or gravel at a time where they showed such a road themselves
LONGER = 1.2, 1.8, 7000  # if they want it longer: so many times at least, and at most so many times or so many metres


@dataclass
class Wishes:
    """What the owner wants of a loop, each place as easting and northing."""

    through: list[tuple[float, float]] = field(default_factory=list)  # over the way that is there
    away: list[tuple[float, float]] = field(default_factory=list)  # not like this: a detour, a backyard
    longer: bool = False
    begin: tuple[float, float] | None = None  # where they would start: the loop comes near that, if it can

    def met(self, old: LineString, new: LineString) -> list[tuple[tuple[float, float], bool]]:
        """For each of these places whether a loop that was changed does there what they want."""
        spots = [(v, new.distance(Point(v)) <= SHOWN) for v in self.through]
        spots += [(v, new.distance(old.interpolate(old.project(Point(v)))) > 15) for v in self.away]
        return spots + [(v, Point(new.coords[0]).distance(Point(v)) <= routes.NEAR_SPOT) for v in (self.begin,) if v]


def mend(
    park: Park,
    line: LineString,
    wishes: Wishes,
    low: float,
    high: float,
    liked: bool = False,
    fits=None,
    area=None,
    hard: float = 0,
) -> list[int] | None:
    """The loop as the owner wants it, by its nodes, or None if there is no such loop that keeps the rules, or too little is left of
    this one. Of a loop that they `liked` only what they named changes, and what is no longer allowed. Of another one the rest gets as
    good as it can too, `low` to `high` metres long. With an `area` it stays in it. So many metres on `hard` roads were on it already
    when they saw it."""
    g, net = routes.graph(park, 0, "search", area), park.network
    loop = _Loop(park, g, line, fits)
    if loop.ring is None:
        return None
    here = None if loop.gone else loop.links.nodes(loop.ring)
    seen = here and routes._figures(
        net, g.ways(here), here
    )  # what it runs on; nothing if the map shows them something new there
    seen = None if not seen or _spoilt(seen, hard) else seen
    if liked and seen and wishes == Wishes() and (not fits or fits(g.ways(here))):
        return here  # nothing forbids it, and they want it as it is

    def fault(nodes: list[int]) -> str:
        if any(pair not in net.between for pair in zip(nodes, nodes[1:])):
            return GONE
        return rules.fault(net, nodes, g.ways(nodes))

    shape = np.array(line.coords)
    square = max(routes._square(shape, line.length), routes._square(shape, line.length, (10, 15, 20, 25)))
    square, hooks = max(routes.SQUARE, square + 0.05), max(routes.HOOKS, loops.hooks(*loops.evenly(shape)) + 0.05)
    shown, first = [(v, SHOWN) for v in wishes.through] + [(v, BEGIN) for v in (wishes.begin,) if v], loop.ring
    # One that can't be made longer may stay as long as it is. One that they like may come near its own path, if there is no other way.
    # And only if there is none either does more change than what lies near the places that they named. Last, a loop stays rather with a
    # place that they did not like than not at all, and then as it is there.
    for off, longer, pinch, holds in itertools.product(
        _some(wishes.away),
        (True, False) if wishes.longer else (False,),
        (routes.PINCH, 10.0) if liked else (routes.PINCH,),
        (("all", "far"), ("none",)) if liked else (("none",),),
    ):
        # They have seen what a loop that they like looks like: its shape and its longest stretch on a road may stay, but not get worse.
        rules = replace(routes.LIKED, square=square, hooks=hooks, pinch=pinch) if liked else routes.Rules()
        if liked and seen:
            rules = replace(rules, run=max(rules.run, seen["hard_run"]), idle=max(rules.idle, seen["idle_run"]))
        if loop.on_road(wishes.through):
            rules = replace(rules, run=ON_ROAD, idle=ON_ROAD)
        rules = replace(rules, fits=fits)
        loop.run = rules.run
        best, most = None, -np.inf
        # A way that they showed may break a rule, or bend the loop: then it may be better to follow only some of them.
        for hold, some in itertools.product(holds, _some(shown)):
            loop.begin(first)
            if not (ring := _follow(loop, some, off, longer, low, high, fault, not liked, hold)):
                continue
            nodes = routes.begun(park, loop.links.nodes(ring), wishes.begin)
            new = routes.line_of(net, g.ways(nodes), nodes[0])
            if (kept := left(line, new)) < (HALF if liked else THIRD):
                continue
            value = loop.links.worth(ring) + WISH * sum(met for _, met in wishes.met(line, new))
            value -= DROP * (1 - kept) * line.length / 1000 if liked else 0
            if value > most:
                best, most = nodes, value
        if best:
            return best
    return None


def _spoilt(f: dict, hard: float) -> bool:
    """Whether the map shows something on a loop by now that the owner never saw there: more asphalt or gravel than so many metres of
    `hard` roads, or water with no bridge. Its shape is as it was when they said that it is good."""
    whole = f["metres"]
    roads = (f["hard"] * whole, routes.HARD * whole), (f["hard_run"], routes.HARD_RUN), (f["idle_run"], routes.ACROSS)
    return any(now > max(most, hard + 50) for now, most in roads) or f["ford"] >= WADE or f["jumps"] > routes.JUMPS


def _some(shown: list) -> list[list]:
    """All of them, all but one, one, none."""
    out = [shown, *([v for v in shown if v != w] for w in shown), *([v] for v in shown), []]
    return [some for k, some in enumerate(out) if some not in out[:k]]


def left(old: LineString, new: LineString) -> float:
    """The share of a loop that is still there."""
    return old.intersection(new.buffer(3)).length / old.length


def _follow(
    loop: _Loop,
    shown: list[tuple[tuple[float, float], float]],
    away: list[tuple[float, float]],
    longer: bool,
    low: float,
    high: float,
    fault: Callable[[list[int]], str],
    free: bool,
    hold: str,
) -> list[int] | None:
    """The loop led over the ways that are `shown`, each by a spot and how many metres from it at most, and off the places in `away`;
    None if one of these can't be left out. What stays of the rest in any case is what lies `far` from the changes, or `all` that is left
    of it, or `none`."""
    metres = loop.links.metres(loop.ring)
    if free:
        least, most = low, high
    elif longer:
        least = max(low, LONGER[0] * metres)
        most = max(least, min(high, max(LONGER[1] * metres, LONGER[2])))
    else:  # it may get shorter, but not too short, unless it was that before
        least = max(SAME[0] * metres, low if metres >= low else 0)
        most = max(metres, min(SAME[1] * metres, high))
    loop.stay = (THIRD if free else HALF) * metres
    for spot, within in shown:
        loop.lead_over(spot, within)
    for pair in loop.gone:
        if pair in loop.pairs() and not loop.change(pair, least, most, 0 if free else GIVE_UP):
            loop.change(pair, 0.6 * least, 1.5 * most, DROP)
    off = set()
    for spot in away:
        # Where the loop has been led another way by now, that is done.
        if (pair := loop.nearest(spot)) in loop.first - loop.must:
            loop.shun(pair)
            off.add(pair)
            if not loop.change(pair, 0.7 * least, most, 0 if free else DROP):
                return None
    while loop.links.metres(loop.ring) < least:
        if not loop.change(None, least, most, 0 if free else 2 * DROP):
            return None
    now = loop.links.metres(loop.ring)
    keep = {v for pair in loop.must for v in pair}
    fixed = loop.must | (loop.untouched(AROUND if hold == "far" else 0) if hold != "none" else set())
    ring = loops.settle(loop.links, loop.ring, least, max(most, now), fault, keep, fixed=fixed, wide=True)
    # The rules may have sent it back there. Beside a link so dear every detour looks cheap, so this is no loop to go on with.
    return None if ring and off & {frozenset(pair) for pair in zip(ring, ring[1:])} else ring


class _Loop:
    """A loop on the links of the network, with what is left of it there, and pieces that have to go."""

    def __init__(self, park: Park, g: routes.Graph, line: LineString, fits=None):
        self.net, self.line, net = park.network, line, park.network
        x0, y0, x1, y1 = line.bounds
        near = ((net.nodes > (x0 - ROOM, y0 - ROOM)) & (net.nodes < (x1 + ROOM, y1 + ROOM))).all(1)
        use = g.use & near[net.ends].all(1)
        kept = np.zeros(len(net.lines), bool)
        kept[routes.as_links(park, use, g.cost).edges] = True  # what has become a dead end can't be part of a loop
        pieces: list[list[int]] = []
        for piece in trace(net, line):
            on = False
            for a, b in zip(piece, piece[1:]):
                if kept[net.between[a, b]]:
                    if not on:
                        pieces.append([a])
                    pieces[-1].append(b)
                on = bool(kept[net.between[a, b]])
        if len(pieces) > 1 and pieces[0][0] == pieces[-1][-1]:  # the loop begins within a piece
            pieces[0] = pieces.pop()[:-1] + pieces[0]
        pieces = self._joined(pieces, kept)
        ends = {v for piece in pieces for v in (piece[0], piece[-1])}
        self.links = links = routes.as_links(park, use, g.cost, ends)
        links.dear[GONE] = np.zeros(len(links.chains))
        if fits:
            links.blame(routes.TOO_MUCH["fits"], fits.taken)
        self.ring: list[int] | None = None  # None: there is not enough left of it
        self.gone: list[frozenset] = []
        # Its points, piece by piece. Where one link leads straight over a gap, the gap begins earlier: that link is not the way
        # that the loop had, and has to be chosen like any other.
        parts = [[v for v in piece if links.point[v]] for piece in pieces]
        for last, part in zip([parts[-1], *parts], parts) if parts else ():
            while len(last) > 1 and last[-1] != part[0] and (last[-1], part[0]) in links.between:
                last.pop()
        ring = [v for part in parts for v in part]
        ring = [v for v, last in zip(ring, [None, *ring]) if v != last]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) < 4 or len(set(ring)) < len(ring) - 1:
            return
        gaps = {(last[-1], part[0]) for last, part in zip([parts[-1], *parts], parts) if last[-1] != part[0]}
        for a, b in zip(ring, ring[1:]):
            if (a, b) in gaps or (a, b) not in links.between:
                if (a, b) in links.between:
                    return
                old = self._between(a, b)
                links.add([a, b], 30 * old.length + 500, np.array(old.coords), [GONE])
                self.gone.append(frozenset((a, b)))
        self.begin(ring)

    def _joined(self, pieces: list[list[int]], kept: np.ndarray) -> list[list[int]]:
        """The pieces, with those made one between which there still is a way within a few metres of the old line: a link may end some
        metres farther along in a newer network."""
        net, k = self.net, 0
        while k < len(pieces):
            a, b = pieces[k][-1], pieces[(k + 1) % len(pieces)][0]
            old = self._between(a, b) if a != b else None
            way = [a, b][: 1 + (a != b)]
            if old is not None:
                e = net.index.query(old.buffer(SAME_WAY), predicate="contains")
                e = e[kept[e]]
                ends, long = net.ends[e], net.length[e]
                far, before = dijkstra(
                    csr_matrix(
                        (np.r_[long, long], (ends.T.ravel(), ends[:, ::-1].T.ravel())), shape=(len(net.nodes),) * 2
                    ),
                    indices=a,
                    return_predecessors=True,
                )
                way = [b]
                while way[-1] != a and far[b] < 1.2 * old.length + SAME_WAY:
                    way.append(int(before[way[-1]]))
                way = way[::-1]
            others = {v for piece in pieces for v in piece} - {a, b}
            if way[0] != a or others & set(way):
                k += 1
            elif len(pieces) == 1:
                return [pieces[0] + way[1:]]
            else:
                after = pieces.pop((k + 1) % len(pieces))
                k -= k == len(pieces)  # the first piece has gone to the end of the last one
                pieces[k] = pieces[k] + way[1:] + after[1:]
        return pieces

    run = routes.HARD_RUN  # metres of asphalt or gravel that a change may bring
    true: np.ndarray | None = None
    stay = 0.0  # metres of it that have to be left

    def begin(self, ring: list[int]) -> None:
        self.ring = list(ring)
        self.links.cost = self.links.cost if self.true is None else self.true
        self.true = self.links.cost.copy()  # before anything is shunned
        self.first = set(self.pairs())  # its links before anything was changed
        self.must: set[frozenset] = set()  # those that the owner showed, once it is led over them
        self.changed: list[Point] = []

    def shun(self, pair: frozenset) -> None:
        """Make a link so dear that the loop does not come back to it, if it can help it."""
        k = self.links.between[tuple(pair)]
        self.links.cost[k] = 50 * self.true[k]

    def pairs(self) -> list[frozenset]:
        return [frozenset(pair) for pair in zip(self.ring, self.ring[1:])]

    def _numbers(self, ring: list[int]) -> list[int]:
        return [self.links.between[pair] for pair in zip(ring, ring[1:])]

    def _between(self, a: int, b: int) -> LineString:
        """The old line from one of its points to the next."""
        begin, end = (self.line.project(Point(self.net.nodes[v])) for v in (a, b))
        parts = [(begin, end)] if end > begin else [(begin, self.line.length), (0, end)]
        inner = [c for part in parts if part[1] - part[0] > 1 for c in substring(self.line, *part).coords[1:-1]]
        return LineString([self.net.nodes[a], *inner, self.net.nodes[b]])

    def on_road(self, spots: list[tuple[float, float]]) -> bool:
        """Whether one of some spots is on a road of asphalt or gravel."""
        ways = self.net.lines[self.links.edges]
        hard = self.net.surfaced[self.links.edges]
        return any(
            hard[k] and ways[k].distance(p) <= SHOWN
            for p in map(Point, spots)
            for k in [int(np.argmin(shapely.distance(ways, p)))]
        )

    def _drawn(self, number: int) -> LineString:
        nodes, edges = self.links.chains[number]
        return routes.line_of(self.net, edges, nodes[0]) if edges else self._between(*nodes)

    def nearest(self, spot: tuple[float, float]) -> frozenset:
        """The link of the loop that is nearest to a spot."""
        far = [self._drawn(k).distance(Point(spot)) for k in self._numbers(self.ring)]
        return self.pairs()[int(np.argmin(far))]

    def untouched(self, around: float) -> set[frozenset]:
        """The links that the loop had from the beginning, and that lie so many metres off all places where it was changed."""
        lines = [self._drawn(k) for k in self._numbers(self.ring)]
        far = [not around or all(line.distance(spot) > around for spot in self.changed) for line in lines]
        return {pair for pair, off in zip(self.pairs(), far) if off and pair in self.first}

    def _fine(self, ring: list[int]) -> bool:
        """Whether what is new on a loop has no long stretch of asphalt or gravel, or without a path."""
        old, net = set(self.pairs()), self.net
        new = [self.links.between[pair] for pair in zip(ring, ring[1:]) if frozenset(pair) not in old]
        e = np.array([k for number in new for k in self.links.chains[number][1]], dtype=int)
        metres = net.length[e]
        return metres[net.surfaced[e]].sum() <= self.run and metres[net.way[e] == routes.FREE].sum() <= SHORT_CUT

    def _take(self, ring: list[int]) -> None:
        """Make it this loop, and remember where that differs from the one before."""
        old = set(self.pairs())
        self.ring = ring
        new = [set(pair) for pair in zip(ring, ring[1:]) if frozenset(pair) not in old]
        ends = {v for v in set().union(*new) if any(v in pair for pair in old)} if new else set()
        self.changed += [Point(self.net.nodes[v]) for v in ends]

    def change(self, pair: frozenset | None, low: float, high: float, spare: float) -> bool:
        """The best change that takes one link off the loop, or without one the best that makes it longer. To give up a km of the loop
        has to be worth `spare`."""
        links, new = (
            self.links,
            loops._Changes(loops._Around(self.links, self.ring, {}, room=loops.WIDER[0]), self.ring),
        )
        now = new.now[1]
        fits = np.isfinite(new.cost) & (new.length <= max(high, now))
        if pair:
            fits &= (new.length >= min(low, now)) & ~new.leaves((), [pair])
        else:
            fits &= new.length >= min(low, 1.08 * now)
        fits &= new.leaves({v for link in self.must for v in link}, self.must)
        # Enough of what it was has to be left.
        old = np.array([pair in self.first for pair in self.pairs()]) * links.length[self._numbers(self.ring)]
        up_to = np.r_[0, np.cumsum(old)]
        x, y = np.ogrid[: len(old), : len(old)]
        fits &= up_to[-1] - (up_to[y] - up_to[x] + np.where(y > x, 0, up_to[-1])) >= min(self.stay, up_to[-1])
        i, j = np.nonzero(fits)
        if not len(i):
            return False
        at = np.r_[0, np.cumsum(links.length[self._numbers(self.ring)])]
        lost = at[j] - at[i] + np.where(j > i, 0, at[-1])
        added = new.length[i, j] - now + lost
        gone = links.length[links.between[tuple(pair)]] if pair else added  # to make it longer is what is wanted
        moved = np.maximum(lost - (gone if pair else 0), 0) + np.maximum(added - gone, 0)
        value = loops.worth(new.cost[i, j], new.length[i, j], new.area[i, j], new.doors[i, j]) - spare * moved / 1000
        best, most = None, -np.inf
        for k in np.argsort(-value, kind="stable")[:100]:
            if value[k] <= most:
                break
            ring = new.loop(int(i[k]), int(j[k]))
            if (good := value[k] - links.bent(ring)) > most and self._fine(ring):
                best, most = ring, good
        if best is None:
            return False
        self._take(best)
        return True

    def lead_over(self, spot: tuple[float, float], within: float = SHOWN) -> bool:
        """Lead the loop over the way at a spot, and by the cheapest ways from there back to it: of all such loops the best one."""
        links, net, here = self.links, self.net, Point(spot)
        lines = net.lines[links.edges]
        near = np.flatnonzero(shapely.dwithin(lines, here, within))
        mapped = near[~routes.LAND[net.way[links.edges[near]]]]
        if not len(near := mapped if len(mapped) else near):
            return False
        target = int(links.which[near[np.argmin(shapely.distance(lines[near], here))]])
        a, b = int(links.a[target]), int(links.b[target])
        if frozenset((a, b)) in self.pairs():
            self.must.add(frozenset((a, b)))
            return True
        # The ways from both ends of the link: they stop where they meet the loop.
        n = len(net.nodes)
        on = np.zeros(n, bool)
        on[self.ring] = True
        others = np.arange(len(links.a)) != target
        rows, columns = np.r_[links.a[others], links.b[others]], np.r_[links.b[others], links.a[others]]
        free = ~on[rows]
        matrix = csr_matrix((np.tile(links.cost[others], 2)[free], (rows[free], columns[free])), shape=(n, n))
        far, before = dijkstra(matrix, indices=[a, b], limit=6000, return_predecessors=True)
        for k, v in enumerate((a, b)):
            if on[v]:
                far[k], far[k, v] = np.inf, 0

        def way(k: int, v: int) -> list[int]:
            out = [v]
            while (last := int(before[k, out[-1]])) >= 0:
                out.append(last)
            return out[::-1]

        ring, pairs = self.ring[:-1], self.pairs()
        metres, at = links.length[self._numbers(self.ring)], np.r_[0, np.cumsum(links.cost[self._numbers(self.ring)])]
        i, j = np.nonzero(np.isfinite(far[0, ring][:, None] + far[1, ring][None, :]))
        i, j = i[i != j], j[i != j]
        part = np.abs(at[j] - at[i])
        more = far[0, np.array(ring)[i]] + far[1, np.array(ring)[j]] - np.minimum(part, at[-1] - part)
        best, value = None, links.worth(self.ring) - WORSE
        for k in np.argsort(more, kind="stable")[:80]:
            x, y = int(i[k]), int(j[k])
            there, back = way(0, ring[x]), way(1, ring[y])
            if set(there) & set(back):
                continue
            new = there[::-1] + back
            if x > y:
                new, x, y = new[::-1], y, x
            inner, outer = slice(x, y), [*range(y, len(ring)), *range(x)]
            for loop, gone in (
                ([*ring[:x], *new, *ring[y + 1 :]], list(range(len(ring)))[inner]),
                ([*new, *ring[x + 1 : y][::-1]], outer),
            ):
                lost = float(metres[gone].sum())
                if len(set(loop)) < len(loop) or lost > 0.5 * metres.sum() or any(pairs[g] in self.must for g in gone):
                    continue
                loop = [*loop, loop[0]]
                if self._fine(loop) and (good := links.worth(loop) - SHOW * lost / 1000) > value:
                    best, value = loop, good
        if best is None:
            return False
        self._take(best)
        self.must.add(frozenset((a, b)))
        return True


def trace(net, line: LineString) -> list[list[int]]:
    """The pieces of a loop that lie on ways of the network, in the order in which it runs over them, each given by its nodes. The
    loop may come from an older network. A saved line is rounded to 0.1 m, and a node may lie 0.6 m beside the end of its way. A
    link that left a way at a flat angle has a hook of 2 m there when it is taken over into a new network: so much of a corner
    may be cut."""
    e = net.index.query(line, predicate="dwithin", distance=1)
    spots = shapely.line_interpolate_point(
        np.repeat(net.lines[e], 5), np.tile(np.linspace(0, 1, 5), len(e)), normalized=True
    )
    e = e[(shapely.distance(spots, line).reshape(-1, 5) <= (2.5, 1, 1, 1, 2.5)).all(1)]
    whole, long = line.length, net.length[e]
    at = shapely.line_locate_point(line, shapely.points(net.nodes[net.ends[e]]))
    # The start of a loop is its end too: there the end counts that makes the piece as long as the way.
    far = np.abs(at[:, 1] - at[:, 0]) > whole / 2
    at[far, at.argmin(1)[far]] += whole
    turned = (at[:, 1] < at[:, 0])[:, None]
    ends, at = np.where(turned, net.ends[e][:, ::-1], net.ends[e]), np.where(turned, at[:, ::-1], at)
    fits = np.abs(at[:, 1] - at[:, 0] - long) <= np.maximum(2, 0.1 * long)
    # The chain of ways that covers most of it: for each node the most metres on ways up to there, and what led to it.
    best: dict[int, float] = {}
    before: dict[int, tuple[int, bool]] = {}  # the node before, and whether a way leads from there, or there is a gap
    done: list[tuple[float, float, int]] = []  # how far along, the most metres up to there, the node
    for k in np.argsort(at[:, 0], kind="stable"):
        if not fits[k]:
            continue
        a, b = ends[k].tolist()
        gap = max((v for v in done if v[0] <= at[k, 0] + 0.7 and v[2] != a), key=lambda v: v[1], default=None)
        if gap and gap[1] - 2 > best.get(a, 0):
            best[a], before[a] = gap[1] - 2, (gap[2], False)
        if (metres := best.get(a, 0) + long[k]) > best.get(b, 0):
            best[b], before[b] = metres, (a, True)
            done.append((at[k, 1], metres, b))
    if not done:
        return []
    node = max(done, key=lambda v: v[1])[2]
    out, seen = [[node]], set()
    while node in before and node not in seen:
        seen.add(node)
        node, way = before[node]
        if way:
            out[-1].append(node)
        else:
            out.append([node])
    pieces = [piece[::-1] for piece in out[::-1] if len(piece) > 1]
    if len(pieces) > 1 and pieces[0][0] == pieces[-1][-1]:
        pieces[0] = pieces.pop()[:-1] + pieces[0]
    return pieces
