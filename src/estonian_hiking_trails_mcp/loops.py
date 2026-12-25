"""Loops: grown around the small rings that ways form, and made better piece by piece.

As a search first finds them, loops have detours. So a piece of a loop is led another way as long as that makes the loop better, and
`worth` says what better is. If a finished loop does not take some other path, that was tried, and the loop with it is worse, or breaks
a rule.
"""

from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from collections.abc import Callable, Collection, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROUND = 0.7  # what the shape counts for in `worth`, and
LONG = 0.5  # what the length does
DOOR = 0.15  # and that one can begin at an asphalt road: about as much as a detour of 500 m on a loop of 6 km
BENT = 1.5  # what it takes off that the whole of a loop lies in hooks, see `hooks`; most have less than a fifth there
ENOUGH = 15.0  # metres of path that a change has to be worth
ROOM = 1000  # metres around a loop in which other ways for it are looked for
WIDER = 1500, 4000  # and where a small ring grows: first in the one, and if that is not enough in the other
SMALL = 3000  # metres: the longest ring that a loop is grown from
DEARER = 4  # how many times more a kind of ground costs, each time that a loop has too much of it
FEW, STEPS = 150, 400_000  # links of land on which all loops can be counted, and how long that may take
TRIES = 20  # and each step before that: with 60 of them the loops get no better
LOOK = 400  # so many changes the last look tries at most, each time
# A hook: of so many metres, up to so many, that end less than a third of them from where they begin.
HOOK = (
    200,
    1000,
    3,
)


def worth(cost, length, area, doors=0):
    """How good a loop is: round, on good ways, long, and with a place to begin. The logarithm makes a change of 1 % count the same
    in a small loop and in a large one, so that a loop does not get better by getting smaller. Hooks come off besides, see `BENT`.

    `cost` is the length in metres of path that are as good, `area` the land inside, `doors` how many of its points are at an asphalt
    road. The numbers were chosen by a review of 190 loops, see tests/test_owner.py. Chosen on half of the places where a better way was
    shown there, they agree with 86 % of the others; and of a good loop and a refused one this prefers the good one in 88 of 100 pairs
    of short loops, and in 98 of the long."""
    with np.errstate(divide="ignore", invalid="ignore"):
        shape = np.log(np.maximum(4 * np.pi * np.abs(area) / length**2, 1e-6))
        return ROUND * shape - 2 * np.log(cost / length) + LONG * np.log(length / 1000) + DOOR * (np.asarray(doors) > 0)


def trail(before: np.ndarray, a: int, b: int) -> list[int]:
    """The points from a to b in a tree that starts at a, given by the point before each."""
    out = [int(b)]
    while out[-1] != a:
        out.append(int(before[out[-1]]))
    return out[::-1]


def steps(net, nodes: list[int]) -> list[int]:
    """The ways of a network, or the links, between points that follow each other."""
    return list(map(net.between.__getitem__, zip(nodes, nodes[1:])))


def without_dead_ends(ends: np.ndarray, use: np.ndarray, size: int) -> np.ndarray:
    """The ways in use that are left when all dead ends are gone, taken off from their tips. `ends` has the two points of each way."""
    use, e = use.copy(), np.flatnonzero(use)
    both, ways = ends[e].ravel(), np.repeat(e, 2)
    degree, total = np.bincount(both, minlength=size), np.zeros(size, dtype=int)
    np.add.at(total, both, ways)
    tips = np.flatnonzero(degree == 1)
    while len(tips):
        e = np.unique(total[tips])  # where one way is left the sum of their numbers is that way
        use[e], both, ways = False, ends[e].ravel(), np.repeat(e, 2)
        np.subtract.at(degree, both, 1), np.subtract.at(total, both, ways)
        tips = np.unique(both[degree[both] == 1])
    return use


class Links:
    """The ways that a loop may use, as few long links: without dead ends, and without the points where only two ways meet, because a
    loop runs over such a chain as a whole. There is at most one link between two points: a second one gets a point inside.

    `doors` tells which nodes are at an asphalt road, and `dear` for each fault that a loop can have which ways are to blame. The
    nodes in `also` are kept as points. `grounds` has for each way its metres on each kind of ground.
    """

    def __init__(
        self,
        net,
        use: np.ndarray,
        cost: np.ndarray,
        doors: np.ndarray,
        dear: dict[str, np.ndarray] = {},
        also: Collection[int] = (),
        grounds: np.ndarray | None = None,
    ):
        self.net, n = net, len(net.nodes)
        self.chains = _chains(net, without_dead_ends(net.ends, use, n), also)
        m = len(self.chains)
        self.a, self.b = (np.array([nodes[k] for nodes, _ in self.chains], dtype=int) for k in (0, -1))
        self.edges = np.array([e for _, edges in self.chains for e in edges], dtype=int)
        self.which = np.repeat(np.arange(m), [len(edges) for _, edges in self.chains])
        self.cost, self.length, self.prices = self._sum(cost), self._sum(net.length), cost
        self.on = np.stack([self._sum(v) for v in (() if grounds is None else grounds.T)] or [self.length], axis=1)
        self.dear: dict[str, np.ndarray] = {}
        for fault, ways in dear.items():
            self.blame(fault, ways)
        begin = np.array([v for nodes, _ in self.chains for v in nodes[:-1]], dtype=int)
        end = np.array([v for nodes, _ in self.chains for v in nodes[1:]], dtype=int)
        middle = net.nodes.mean(0)  # small numbers keep the sums exact
        (x0, y0), (x1, y1) = (net.nodes[begin] - middle).T, (net.nodes[end] - middle).T
        # From a to b; the other way round it is less than 0.
        self.area = np.bincount(self.which, (x0 * y1 - x1 * y0) / 2, m)
        # Each point of a loop is on two of its links.
        self.doors = np.bincount(self.which, (doors[begin].astype(int) + doors[end]) / 2, m)
        self.between = {
            pair: k for k, (a, b) in enumerate(zip(self.a.tolist(), self.b.tolist())) for pair in ((a, b), (b, a))
        }
        self.points = np.unique(np.r_[self.a, self.b])  # where links meet, and there:
        self.x, self.y = net.nodes[self.points].T.copy()
        self.begin, self.end = np.searchsorted(self.points, self.a), np.searchsorted(self.points, self.b)
        self.point = np.zeros(n, bool)
        self.point[self.points] = True
        self.hooked: dict[frozenset, float] = {}  # what each loop loses by its hooks
        self.judge(lambda nodes: "")

    def judge(self, fault: Callable[[list[int]], str], over: Callable[[np.ndarray], bool] = lambda on: False) -> None:
        """From now on these rules hold: `fault` says what is wrong with a loop, given by its nodes, or nothing; and `over` whether there is
        too much of it on some ground, or too little, by its metres on each. What became of loops by other rules, or at other prices, is
        forgotten."""
        self.rules, self.over = fault, over
        self.forget()

    def forget(self) -> None:
        """Forget what became of loops, so that nothing that comes next depends on it."""
        self.faults, self.seen = {}, {}

    def broken(self, ring: list[int]) -> bool:
        """Whether a loop certainly breaks a rule, by the metres on each ground alone. Most that break one do, and this is quick. These
        sums are not the same as those of `fault` to the last digit, so what is just at a limit is left to that."""
        return self.over(self.on[steps(self, ring)].sum(0))

    def fault(self, ring: list[int]) -> str:
        """What is wrong with a loop."""
        if (key := self.same(ring)) not in self.faults:
            self.faults[key] = self.rules(self.nodes(ring))
        return self.faults[key]

    def same(self, ring: list[int]) -> frozenset:
        """The links of a loop: the same ones wherever it begins and whichever way it goes."""
        return frozenset(steps(self, ring))

    def _sum(self, values: np.ndarray) -> np.ndarray:
        """What the edges of each link add up to."""
        return np.bincount(self.which, values[self.edges], len(self.chains))

    def blame(self, fault: str, ways: np.ndarray) -> None:
        """Tell which ways are to blame for a fault: they get dearer for a loop that has it."""
        self.dear[fault] = self._sum(self.prices * ways)

    def add(self, nodes: list[int], cost: float, line: np.ndarray, faults: Collection[str] = ()) -> None:
        """A piece of a loop that no way is left for, from the first of the nodes to the last, which are points where links meet: so dear
        that any way instead is better."""
        x, y = (line - self.net.nodes.mean(0)).T
        long = float(np.hypot(np.diff(x), np.diff(y)).sum())
        self.between[nodes[0], nodes[-1]] = self.between[nodes[-1], nodes[0]] = len(self.chains)
        self.chains.append((nodes, []))
        self.a, self.b = np.r_[self.a, nodes[0]], np.r_[self.b, nodes[-1]]
        self.begin, self.end = np.searchsorted(self.points, self.a), np.searchsorted(self.points, self.b)
        self.cost, self.length, self.doors = np.r_[self.cost, cost], np.r_[self.length, long], np.r_[self.doors, 0]
        self.on = np.r_[self.on, np.zeros((1, self.on.shape[1]))]
        self.area = np.r_[self.area, float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2]
        self.dear = {fault: np.r_[more, cost if fault in faults else 0] for fault, more in self.dear.items()}

    def ring(self, nodes: list[int]) -> list[int] | None:
        """A loop, given by all its nodes, as the points where its links meet. None if it uses other ways too."""
        first = next((k for k, v in enumerate(nodes[:-1]) if self.point[v]), None)
        if first is None:
            return None
        nodes = nodes[first:-1] + nodes[: first + 1]
        out = [v for v in nodes if self.point[v]]
        return out if all(pair in self.between for pair in zip(out, out[1:])) and self.nodes(out) == nodes else None

    def nodes(self, ring: list[int]) -> list[int]:
        """The same loop with all its nodes."""
        out = ring[:1]
        for a, b in zip(ring, ring[1:]):
            chain = self.chains[self.between[a, b]][0]
            out += chain[1:] if chain[0] == a else chain[-2::-1]
        return out

    def worth(self, ring: list[int], hooked: bool = True) -> float:
        """How good a loop is, hooks and all, unless it is not `hooked`."""
        k = steps(self, ring)
        turned = np.where(self.a[k] == ring[:-1], 1, -1)
        whole = worth(self.cost[k].sum(), self.length[k].sum(), (turned * self.area[k]).sum(), self.doors[k].sum())
        return float(whole) - (self.bent(ring) if hooked else 0)

    def bent(self, ring: list[int]) -> float:
        """What a loop loses by its hooks."""
        if (key := self.same(ring)) not in self.hooked:
            self.hooked[key] = BENT * hooks(*evenly(self.net.nodes[from_one_end(self.nodes(ring))]))
        return self.hooked[key]

    def metres(self, ring: list[int]) -> float:
        return float(sum(self.length[k] for k in steps(self, ring)))

    def through(self, nodes: Collection[int]) -> np.ndarray:
        """The links that touch some nodes."""
        shut = np.zeros(len(self.point), bool)
        shut[list(nodes)] = True
        return np.unique(self.which[shut[self.net.ends[self.edges]].any(1)])


def _chains(net, use: np.ndarray, also: Collection[int]) -> list[tuple[list[int], list[int]]]:
    """The links: for each its nodes and its edges."""
    n = len(net.nodes)
    degree = np.bincount(net.ends[use].ravel(), minlength=n)
    degree[[v for v in also if degree[v] == 2]] = 3  # taken for a crossing
    to: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for e in np.flatnonzero(use).tolist():
        a, b = net.pairs[e]
        to[a].append((b, e)), to[b].append((a, e))
    found, seen = [], set()
    for first in (
        *np.flatnonzero(degree > 2).tolist(),
        *np.flatnonzero(degree == 2).tolist(),
    ):  # then rings by themselves
        for step in to[first]:
            if step[1] in seen:
                continue
            nodes, edges = [first, step[0]], [step[1]]
            while degree[nodes[-1]] == 2 and nodes[-1] != first:
                node, e = next(s for s in to[nodes[-1]] if s[1] != edges[-1])
                nodes.append(node), edges.append(e)
            seen.update(edges)
            found.append((nodes, edges))
    out, pairs = [], set()
    for nodes, edges in sorted(found, key=lambda chain: len(chain[1])):  # one edge can't be cut, so it comes first
        ends = min(nodes[0], nodes[-1]), max(nodes[0], nodes[-1])
        parts = 3 if ends[0] == ends[1] else 2 if ends in pairs else 1
        cuts = [round(k * len(edges) / parts) for k in range(parts + 1)]
        out += [(nodes[i : j + 1], edges[i:j]) for i, j in zip(cuts, cuts[1:])]
        pairs.add(ends)
    return out


class Some:
    """Many loops at once, to find the most promising ones among them."""

    def __init__(self, links: Links, rings: list[list[int]]):
        self.links, self.rings = links, rings
        k = [np.array(steps(links, ring)) for ring in rings]
        row, column = (
            np.repeat(np.arange(len(rings)), [len(v) for v in k]),
            np.concatenate([*k, np.zeros(0, int)]).astype(int),
        )
        begin = np.array([v for ring in rings for v in ring[:-1]], dtype=int)
        shape, turned = (len(rings), len(links.a)), np.where(links.a[column] == begin, 1.0, -1.0)
        self.on = csr_matrix((np.ones(len(row)), (row, column)), shape=shape)
        self.length, self.doors = self.on @ links.length, self.on @ links.doors
        self.area = csr_matrix((turned, (row, column)), shape=shape) @ links.area

    def worth(self, prices: dict[str, float] = {}) -> np.ndarray:
        """How good each is, without a look at its hooks."""
        cost = self.links.cost + sum((more - 1) * self.links.dear[fault] for fault, more in prices.items())
        return worth(self.on @ cost, self.length, self.area, self.doors)

    def best(self, value: np.ndarray, most: int, alike: float = 0.7) -> list[int]:
        """The ones of most value, but none that has more than a part of its way in common with one before it."""
        out, value = [], value.astype(float).copy()
        while len(out) < most and len(value) and (k := int(np.argmax(value))) >= 0 and np.isfinite(value[k]):
            out.append(k)
            mine = np.zeros(self.on.shape[1])
            mine[self.on[[k]].indices] = 1
            value[self.on @ (mine * self.links.length) > alike * np.minimum(self.length, self.length[k])] = -np.inf
        return out


class _Around:
    """The links near a loop, with their points numbered afresh: so few that all changes of the loop take milliseconds."""

    def __init__(self, links: Links, ring: list[int], prices: dict[str, float] = {}, closed=None, room: float = ROOM):
        xy, x, y, self.links, self.room = links.net.nodes[ring], links.x, links.y, links, room
        self.box = (x0, y0), (x1, y1) = tuple((xy.min(0) - room).tolist()), tuple((xy.max(0) + room).tolist())
        near = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        use = near[links.begin] & near[links.end]
        if closed is not None:
            use[closed] = False
        k, number = np.flatnonzero(use), np.cumsum(near) - 1
        a, b, self.points = number[links.begin[k]], number[links.end[k]], links.points[near]
        self.begin, self.end, self.size = np.r_[a, b], np.r_[b, a], len(self.points)
        cost = links.cost[k] + sum((more - 1) * links.dear[fault][k] for fault, more in prices.items())
        self.cost = np.r_[cost, cost]
        # What one adds up along a way: the length, the land inside, and the places to begin.
        there = np.stack([links.length[k], links.area[k], links.doors[k]], axis=1)
        self.sums = np.r_[there, there * (1, -1, 1)]
        order = np.argsort(self._name(self.begin, self.end))
        self.names, self.steps = self._name(self.begin, self.end)[order], order

    def _name(self, begin, end):
        return begin * self.size + end

    def step(self, begin, end) -> np.ndarray:
        """The numbers of the steps between points, each given by its number here."""
        return self.steps[np.searchsorted(self.names, self._name(begin, end))]

    def holds(self, ring: list[int]) -> bool:
        """Whether there is still some room around the loop."""
        xy, (low, high), least = self.links.net.nodes[ring], self.box, self.room / 3
        return bool((xy.min(0) - low > least).all() and (high - xy.max(0) > least).all())


class _Changes:
    """All loops that differ from one in one piece. For each two points of it: the cheapest way from the first to the second that
    touches the loop nowhere else, in place of the piece that led there. And `over` one more point: ways that are not the cheapest."""

    def __init__(self, around: _Around, ring: list[int]):
        self.around, self.ring = around, ring
        n, size = len(ring) - 1, around.size
        on = np.searchsorted(around.points, ring)
        mine = around.step(on[:-1], on[1:])
        cost, sums = around.cost[mine], around.sums[mine].T
        self.now = float(cost.sum()), *sums.sum(1).tolist()
        # Ways outside the loop: they begin at a copy of a point of the loop (its number there + size), and end at the point itself.
        place = np.full(size, -1)
        place[on[:-1]] = np.arange(n)
        begin, end = place[around.begin], place[around.end]
        apart = np.abs(begin - end)
        off = np.flatnonzero((begin < 0) | (end < 0) | (apart != 1) & (apart != n - 1))
        rows, columns = np.where(begin >= 0, size + begin, around.begin)[off], around.end[off]
        matrix = csr_matrix((around.cost[off], (rows, columns)), shape=(size + n, size + n))
        self.far, self.before = dijkstra(matrix, indices=size + np.arange(n), return_predecessors=True)
        self.on, i, j = on[:-1], *np.ogrid[:n, :n]
        self._along()
        at = np.c_[np.zeros(4), np.cumsum(np.vstack([cost, sums]), axis=1)]  # up to each point
        left_out = at[:, None, :-1] - at[:, :-1, None] + np.where(j > i, 0, at[:, -1:, None])
        self.rest = at[:, -1, None, None] - left_out  # what stays of the loop
        new = self.rest + self._ways(self.on)
        new[0, np.arange(n), np.arange(n)] = np.inf
        self.cost, self.length, self.area, self.doors = new

    def _along(self) -> None:
        """The sums along the cheapest ways from each point of the loop to every other one: by leaps, each twice as far back along
        the way as the one before."""
        around, before = self.around, self.before.ravel()
        there = np.flatnonzero(before >= 0)
        many, back, column = len(there), before.take(there), there % self.before.shape[1]
        point = np.r_[np.arange(around.size), self.on]  # which point each number stands for, copies too
        self.sums = sums = np.zeros((many + 1, 3))  # the last one stands for all beginnings
        sums[:-1] = around.sums.take(around.step(point.take(back), point.take(column)), 0)
        place = np.full(len(before), many)
        place[there] = np.arange(many)
        self.place, back = place.reshape(self.before.shape), np.append(place.take(there - column + back), many)
        while many and back.min() != many:
            sums += sums.take(back, 0)
            back = back.take(back)

    def _ways(self, points: np.ndarray) -> np.ndarray:
        """Cost, length, land and doors of the cheapest ways from each point of the loop to some points."""
        return np.concatenate([self.far[None, :, points], np.moveaxis(self.sums[self.place[:, points]], -1, 0)])

    def over(self, near: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Loops that lead over one more point outside, by the cheapest ways to it from two points of the loop; between these two that
        need not be the cheapest. For each point outside all pairs of the points of the loop that are nearest to it: the two, the
        point, and the four numbers of the loop."""
        out = np.setdiff1d(np.arange(self.around.size), self.on)
        out = out[np.isfinite(self.far[:, out]).sum(0) >= 2]
        ways, nearest = self._ways(out), np.argsort(self.far[:, out], axis=0, kind="stable")[:near]
        i, j = (np.broadcast_to(v, (len(nearest), len(nearest), len(out))) for v in (nearest[:, None], nearest[None]))
        k = np.broadcast_to(np.arange(len(out)), i.shape)
        fine = (i != j) & np.isfinite(ways[0, i, k] + ways[0, j, k])
        fine &= self.before[i, out[k]] != self.before[j, out[k]]  # else the two ways meet before the point
        i, j, k = i[fine], j[fine], k[fine]
        back = ways[:, j, k] * np.array([1, 1, -1, 1])[:, None]  # the other way round the land counts less than 0
        return i, j, out[k], self.rest[:, i, j] + ways[:, i, k] + back

    def best(self, stays: np.ndarray, low: float, high: float, over: bool = False, most: int = 300):
        """The loops that keep what `stays` tells, between two lengths, or no farther from them than this one is, the best ones first:
        how much more each is worth, without a look at its hooks, and the loop. Or those `over` one more point."""
        if over:
            i, j, k, numbers = self.over()
        else:
            (i, j), k = np.nonzero(np.isfinite(self.cost)), None
            numbers = np.stack([self.cost[i, j], self.length[i, j], self.area[i, j], self.doors[i, j]])
        fits = stays[i, j] & (numbers[1] >= min(low, self.now[1])) & (numbers[1] <= max(high, self.now[1]))
        gain = np.where(fits, worth(*numbers) - worth(*self.now), -np.inf)
        for x in np.argsort(-gain, kind="stable")[:most]:
            if ring := self.loop(int(i[x]), int(j[x]), None if k is None else int(k[x])):
                yield float(gain[x]), ring

    def leaves(self, keep: Collection[int], fixed: Collection[frozenset] = ()) -> np.ndarray:
        """For each of the loops whether some points and links are still on it."""
        n = len(self.ring) - 1
        fine, (i, j) = np.ones((n, n), bool), np.ogrid[:n, :n]
        if keep:
            on = np.isin(self.ring[:-1], list(keep))
            before = np.r_[0, np.cumsum(on)]  # points up to each one
            inside = before[j] - before[np.minimum(i + 1, n)] + np.where(j > i, 0, before[-1])
            fine &= inside == 0
        if fixed:
            before = np.r_[0, np.cumsum([frozenset(pair) in fixed for pair in zip(self.ring, self.ring[1:])])]
            fine &= before[j] - before[i] + np.where(j > i, 0, before[-1]) == 0
        return fine

    def _way(self, i: int, to: int) -> list[int]:
        """The points outside on the way from point i of the loop, up to some point."""
        way = [to]
        while (last := int(self.before[i, way[-1]])) < self.around.size:
            way.append(last)
        return way[::-1]

    def loop(self, i: int, j: int, over: int | None = None) -> list[int]:
        """The loop with the new way from its point i to its point j, perhaps `over` another point. Empty if that way meets itself."""
        if over is None:
            way = self._way(i, int(self.on[j]))[:-1]
        else:
            there, back = self._way(i, over), self._way(j, over)
            if set(there[:-1]) & set(back[:-1]):
                return []
            way = there + back[-2::-1]
        ring = self.ring
        rest = ring[j:-1] + ring[: i + 1] if j > i else ring[j : i + 1]
        return [ring[i], *self.around.points[way].tolist(), *rest]


class Better:
    """Makes loops better by the rules of `links.judge`: between `low` and `high` metres long, or no farther from that than they were. The
    points to `keep` stay on them, and so do the links that are `fixed`, given as pairs of points; they stay off the points that are
    `shut`. With a `wide` look it also tries ways that are not the cheapest: that takes longer, and makes one loop in four better.

    What becomes of a loop depends on its links, on the land around it that is looked at, and on what is asked. That is remembered in
    `links.seen`, because many loops become the same few on the way. (Of two changes that are worth the same to the last digit it takes
    the first one, and which one that is depends on where the loop begins. On real land no two are.)"""

    def __init__(
        self,
        links: Links,
        low: float,
        high: float,
        keep: Collection[int] = (),
        shut: Collection[int] = (),
        fixed: Collection[frozenset] = (),
        wide: bool = False,
    ):
        self.links, self.low, self.high, self.keep, self.fixed, self.wide = links, low, high, keep, fixed, wide
        self.closed = links.through(shut) if shut else None
        self.asked = low, high, frozenset(keep), frozenset(shut), frozenset(fixed), wide

    def _climb(
        self, ring: list[int], prices: dict[str, float] = {}, ruled: bool = True, hooked: bool = True, out: bool = False
    ) -> list[int] | None:
        """The loop, changed as long as one change of one piece makes it better. If it is `ruled`, only by changes to a loop that has no
        fault. Unless `hooked`, hooks do not count: that is quicker. To get `out` of a fault it takes the best change to a loop without
        one, even if that is worse than the loop with it, and None if there is none."""
        links, around, way, end = self.links, None, [], ring
        seen = links.seen.setdefault((self.asked, tuple(prices.items()), ruled, hooked, out), {})
        for _ in range(300):
            if around is None or not around.holds(ring):
                around = _Around(links, ring, prices, self.closed, ROOM)
            way.append((links.same(ring), around.box))
            if way[-1] in seen:
                end = seen[way[-1]]
                break
            new = _Changes(around, ring)
            # Hooks can only take off from what a change brings. So the changes that bring most are looked at first, until none of the
            # others can be better than the best so far.
            bent, stays = links.bent(ring) if hooked else 0.0, new.leaves(self.keep, self.fixed)
            best, most = None, -np.inf if out else 2 * ENOUGH / new.now[0]
            for over in (False, True)[
                : 1 + (self.wide and ruled)
            ]:  # over one more point only where no cheapest way is better
                for gain, other in new.best(stays, self.low, self.high, over, 300 if out else TRIES):
                    if gain + bent <= most:
                        break
                    if ruled and links.broken(other):
                        continue
                    better = gain + bent - (links.bent(other) if hooked else 0.0)
                    if better > most and not (ruled and links.fault(other)):
                        best, most = other, better
                if best:
                    break
            if best is None:
                end = None if out else ring
                break
            ring = end = best
            if out:
                break
        seen.update(dict.fromkeys(way, end))
        return end

    def settle(self, ring: list[int], why: list[str] | None = None) -> list[int] | None:
        """The best that a loop can become by the rules. None if it can't keep them; then `why` gets what was wrong.

        Where there is too much of some ground, that costs more and more until there is not. For a shape that is not wanted hooks count
        first, and if that is not enough, it takes the best change to a shape that is fine. Then the loop gets better at true prices
        again, but only by changes that keep the rules."""
        prices, bent = {}, False
        for _ in range(9):
            if not (what := self.links.fault(ring)):
                return self._climb(ring)
            if why is not None:
                why.append(what)
            if what in self.links.dear and prices.get(what, 1) <= 50:
                prices[what] = DEARER * prices.get(what, 1)
            elif bent:
                break
            else:
                bent = True
            ring = self._climb(ring, prices, ruled=False, hooked=bent)
        ring = self._climb(ring, prices, out=True)
        return ring and self._climb(ring)

    def polish(
        self, ring: list[int], more: Callable[[list[int]], float], most: Callable[[list[int]], float], spare: float
    ) -> list[int]:
        """The loop, changed as long as one change of one piece makes it better by the score itself, and it keeps the rules: every other way
        is looked at, also those over one more point. The score is `worth`, hooks and all, and what a loop has `more`, given its nodes.
        That is never over `most`, which is quick to see, nor over `spare` for any loop: so what can't win is left out."""
        links, around, way, end = self.links, None, [], ring
        best, seen = links.worth(ring) + more(links.nodes(ring)), links.seen.setdefault((self.asked, more), {})
        for _ in range(30):
            if around is None or not around.holds(ring):
                around = _Around(links, ring, closed=self.closed, room=ROOM)
            way.append((links.same(ring), around.box))
            if way[-1] in seen:
                end = seen[way[-1]]
                break
            new, found = _Changes(around, ring), None
            stays, now = new.leaves(self.keep), float(worth(*new.now))
            some = (new.best(stays, self.low, self.high, over, LOOK) for over in (False, True))
            for gain, other in itertools.islice(heapq.merge(*some, key=lambda v: -v[0]), LOOK):
                if now + gain + spare <= best:
                    break
                if now + gain + most(other) <= best + 0.005 or links.broken(other):
                    continue
                one = now + gain + more(links.nodes(other))
                if one > best + 0.005 and (one := one - links.bent(other)) > best + 0.005 and not links.fault(other):
                    best, found = one, other
            if found is None:
                break
            ring = end = found
        seen.update(dict.fromkeys(way, end))
        return end


def grow(
    links: Links,
    ring: list[int],
    spans: Sequence[tuple[float, float]],
    prices: dict[str, float] = {},
    keep: Collection[int] = (),
    shut: Collection[int] = (),
) -> list[list[int] | None]:
    """A larger loop from a small one, for each of some lengths, given as the least and the most metres: again and again the best one that
    is at least 8 % longer, until it is long enough. Then it is made as good as it gets, whatever the rules say. If there is none, it looks
    farther around, and then for any that is longer at all. None if the ways around it give no loop so long.

    As long as the same loop is the next one for several lengths, the work for it is done once."""
    better = [Better(links, low, high, keep, shut) for low, high in spans]
    seen = [links.seen.setdefault((one.asked, tuple(prices.items())), {}) for one in better]
    way, waiting = [[] for _ in spans], [(ring, None, WIDER[0], 1.08, list(range(len(spans))))]
    while waiting:
        ring, around, room, more, some = waiting.pop()
        if around is None or not around.holds(ring):
            around = _Around(links, ring, prices, better[0].closed, room)
        here, new, goes = (links.same(ring), around.box), None, defaultdict(list)
        for k in some:
            way[k].append(here)
            if here in seen[k] or len(way[k]) > 80:
                seen[k].update(dict.fromkeys(way[k], seen[k].get(here)))
                continue
            if new is None:
                new = _Changes(around, ring)
                stays = new.leaves(keep) & np.isfinite(new.cost)
            (low, high), metres = spans[k], new.now[1]
            i, j = np.nonzero(stays & (new.length > more * metres) & (new.length <= high)) if metres < low else ((), ())
            if len(i):
                best = int(np.argmax(worth(new.cost[i, j], new.length[i, j], new.area[i, j], new.doors[i, j])))
                goes[(int(i[best]), int(j[best])), room, 1.08].append(k)
            elif metres < low and room < WIDER[1]:
                goes[None, WIDER[1], more].append(k)
            elif metres < low and more > 1.001:
                goes[None, room, 1.001].append(k)
            else:
                end = better[k]._climb(ring, prices, ruled=False, hooked=False) if low <= metres <= high else None
                seen[k].update(dict.fromkeys(way[k], end))
        for (change, wide, more), some in goes.items():
            waiting.append((new.loop(*change) if change else ring, around if wide == room else None, wide, more, some))
    return [there[steps[0]] for there, steps in zip(seen, way)]


def rings(links: Links) -> list[list[int]]:
    """The shortest ring through each link, if it is not too long: small loops everywhere, from which others are grown."""
    points, a, b, n = links.points, links.begin, links.end, len(links.points)
    rows, columns, length = np.r_[a, b], np.r_[b, a], np.r_[links.length, links.length]
    order = np.lexsort((columns, rows))
    where = np.empty(len(order), dtype=int)
    where[order] = np.arange(len(order))
    matrix = csr_matrix(
        (length[order], columns[order], np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]), shape=(n, n)
    )
    out = {}
    for k in range(len(a)):
        both = where[[k, k + len(a)]]
        matrix.data[both] = 10 * SMALL  # any way but the link itself
        far, before = dijkstra(matrix, indices=a[k], limit=SMALL, return_predecessors=True)
        matrix.data[both] = links.length[k]
        if far[b[k]] + links.length[k] > SMALL:
            continue
        ring = trail(before, a[k], b[k])[::-1]
        out.setdefault(frozenset(ring), points[[*ring, ring[0]]].tolist())
    return list(out.values())


def every(links: Links, low: float, high: float) -> list[list[int]]:
    """All loops of some length, if there are few links; else none, because nobody could count them."""
    if len(links.a) > FEW:
        return []
    points, a, b, n = links.points, links.begin, links.end, len(links.points)
    matrix = csr_matrix((np.r_[links.length, links.length], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    back, beside, steps = dijkstra(matrix), [matrix[k].indices.tolist() for k in range(n)], 0
    metres = {(x, y): long for x, y, long in zip(*matrix.nonzero(), np.asarray(matrix[matrix.nonzero()]).ravel())}
    out = []
    for first in range(n):  # each loop from its first point, once
        stack = [([first], 0.0)]
        while stack:
            way, long = stack.pop()
            if (steps := steps + 1) > STEPS:
                return out
            for k in beside[way[-1]]:
                more = long + metres[way[-1], k]
                if k == first and len(way) > 2 and way[1] < way[-1] and low <= more <= high:
                    out.append(points[[*way, first]].tolist())
                elif k > first and k not in way and more + back[k, first] <= high:
                    stack.append(([*way, k], more))
    return out


def from_one_end(nodes: list[int]) -> list[int]:
    """The same loop, always begun at the same point and led the same way round, so that what is measured along it does not depend on
    where it was begun."""
    k = nodes.index(min(nodes))
    nodes = nodes[k:-1] + nodes[: k + 1]
    return nodes if nodes[1] < nodes[-2] else nodes[::-1]


def hooks(spots: np.ndarray, step: float) -> float:
    """The share of a loop that lies in a hook: one walks 200 m to 1 km and ends less than a third of that from where one was. Half
    of the loops that a review refused for their shape have over 60 % of these, and half of the good ones less than 20 %. The spots lie
    evenly along the loop, `step` metres apart."""
    n, (least, most, times) = len(spots), HOOK
    first, last = max(1, round(least / step)), min(int(most / step), n // 2 - 1)
    if last < first:
        return 0.0
    ahead = np.arange(first, last + 1)
    apart = 0.0
    for v in spots.T:  # how far each spot is from those ahead of it
        apart = apart + (sliding_window_view(np.r_[v[first:], v[:last]], len(ahead)) - v[:, None]) ** 2
    ends = apart * times**2 < (ahead * step) ** 2
    begin = np.flatnonzero(ends.any(1))  # from each of these up to the farthest end
    far = begin + last - ends[begin, ::-1].argmax(1)
    on = np.cumsum(np.bincount(begin, minlength=2 * n + 1) - np.bincount(far + 1, minlength=2 * n + 1)[: 2 * n + 1])
    return float((on[:n] + on[n : 2 * n] > 0).mean())


def evenly(line: np.ndarray, step: float = 20.0) -> tuple[np.ndarray, float]:
    """Spots along a loop about `step` metres apart, and how far apart they are."""
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    n = max(8, round(at[-1] / step))
    return np.stack([np.interp(np.arange(n) * at[-1] / n, at, v) for v in line.T], axis=1), at[-1] / n
