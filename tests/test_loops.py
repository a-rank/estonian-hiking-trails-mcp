"""How loops are made better, on small nets where every loop can be tried, and against plain counts. Offline."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString

from estonian_hiking_trails_mcp import coords, loops, mend, routes


def _net(points, ends, cost=None):
    points, ends = np.array(points, dtype=float), np.array(ends)
    lines = np.array([LineString(points[list(e)]) for e in ends], dtype=object)
    net = SimpleNamespace(
        nodes=points, ends=ends, lines=lines, length=shapely.length(lines), index=shapely.STRtree(lines)
    )
    net.pairs = ends.tolist()
    net.between = {(a, b): e for e, pair in enumerate(net.pairs) for a, b in (pair, pair[::-1])}
    net.cost = net.length * (np.ones(len(ends)) if cost is None else cost)
    return net


def _town(seed, side=5, gaps=0.15):
    """Streets with gaps, some of them bad, and with bends, where only two ways meet."""
    rng = np.random.default_rng(seed)
    points = [
        (x * 100 + rng.uniform(-20, 20), y * 100 + rng.uniform(-20, 20)) for y in range(side) for x in range(side)
    ]
    ends = [(k, k + 1) for k in range(side**2) if k % side < side - 1] + [(k, k + side) for k in range(side**2 - side)]
    ends = [e for e in ends if rng.random() > gaps]
    for a, b in list(ends):
        if rng.random() < 0.3:
            points.append(tuple(np.mean([points[a], points[b]], axis=0) + rng.uniform(-9, 9, 2)))
            ends.remove((a, b))
            ends += [(a, len(points) - 1), (len(points) - 1, b)]
    return _net(points, ends, rng.choice([1.0, 1.0, 1.5, 3.0], len(ends)))


def _links(net, doors=None, dear={}, also=()):
    use = np.ones(len(net.ends), bool)
    return loops.Links(net, use, net.cost, np.zeros(len(net.nodes), bool) if doors is None else doors, dear, also)


def _climb(links, ring, low, high):
    """Made as good as it gets, whatever the rules say, and without a look at its hooks."""
    return loops.Better(links, low, high)._climb(ring, ruled=False, hooked=False)


def _grow(links, ring, low, high):
    return loops.grow(links, ring, [(low, high)])[0]


def _plain(net, nodes):
    """Cost, length and signed area of a loop, by its nodes."""
    e = [net.between[pair] for pair in zip(nodes, nodes[1:])]
    x, y = (net.nodes[nodes] - net.nodes.mean(0)).T
    return net.cost[e].sum(), net.length[e].sum(), float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2


def _ways_outside(net, ring, a, b):
    """Every way from a to b that touches a loop nowhere else and uses none of its edges."""
    beside = {}
    for p, q in net.pairs:
        beside.setdefault(p, []).append(q), beside.setdefault(q, []).append(p)
    mine, on, out = {frozenset(pair) for pair in zip(ring, ring[1:])}, set(ring), []

    def go(way):
        for n in beside[way[-1]]:
            if frozenset((way[-1], n)) in mine or n in way:
                continue
            if n == b:
                out.append([*way, n])
            elif n not in on:
                go([*way, n])

    go([a])
    return out


def every_loop(net, low, high):
    """Every loop between two lengths that passes no point twice, each once, by its nodes: by trying all of them."""
    beside, out = {}, []
    for a, b in net.pairs:
        beside.setdefault(a, []).append(b), beside.setdefault(b, []).append(a)

    def go(way, metres):
        for n in beside[way[-1]]:
            more = metres + net.length[net.between[way[-1], n]]
            if n == way[0] and len(way) > 2 and way[1] < way[-1] and low <= more <= high:
                out.append([*way, n])
            elif n > way[0] and n not in way and more <= high:
                go([*way, n], more)

    for start in beside:
        go([start], 0.0)
    return out


def _cost(net, way):
    return net.cost[[net.between[pair] for pair in zip(way, way[1:])]].sum()


def _all_changes(net, ring):
    """Every loop that differs from one in one piece, led the cheapest way there is."""
    n = len(ring) - 1
    for i, j in itertools.permutations(range(n), 2):
        if ways := _ways_outside(net, ring, ring[i], ring[j]):
            rest = ring[j:-1] + ring[: i + 1] if j > i else ring[j : i + 1]
            yield min(ways, key=lambda way: _cost(net, way))[:-1] + rest


def test_links_are_the_net_without_its_bends():
    """A loop over the links has the same sums as over the ways, and no two links join the same points."""
    for seed in range(12):
        net = _town(seed)
        links = _links(net)
        pairs = [frozenset(pair) for pair in zip(links.a.tolist(), links.b.tolist())]
        assert len(set(pairs)) == len(pairs) and all(len(pair) == 2 for pair in pairs)
        assert sorted(links.edges.tolist()) == sorted(set(links.edges.tolist())), "each way is on one link"
        for ring in loops.rings(links)[:15]:
            nodes = links.nodes(ring)
            cost, length, area = _plain(net, nodes)
            assert ring[0] == ring[-1] and len(set(nodes)) == len(nodes) - 1
            assert links.metres(ring) == pytest.approx(length)
            assert links.worth(ring, hooked=False) == pytest.approx(float(loops.worth(cost, length, area)))
            turned = nodes[3:-1] + nodes[:4] if len(nodes) > 5 else nodes
            assert set(links.ring(turned)) == set(ring), "wherever it begins"


def test_two_ways_between_the_same_points():
    """Two ponds side by side: three ways from one end to the other, of which one is a single edge."""
    net = _net([(0, 0), (200, 0), (100, 80), (100, -80)], [(0, 1), (0, 2), (2, 1), (0, 3), (3, 1)])
    links = _links(net)
    assert sorted(len(links.nodes(ring)) for ring in loops.rings(links)) == [4, 4]
    alone = _net([(0, 0), (100, 0), (100, 100), (0, 100)], [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert [len(alone_ring) for alone_ring in loops.rings(_links(alone))] == [4], "a ring that meets nothing else"


def test_every_change_of_a_loop():
    """For each two points of a loop: the cheapest way outside it, and what the loop becomes with it, against trying all."""
    checked = 0
    for seed in range(18):
        net = _town(seed, side=4)
        links = _links(net, also=np.unique(net.ends))  # so that every node is a point
        rings = loops.rings(links)
        for ring in rings[:: max(1, len(rings) // 3)]:
            ring = _climb(links, ring, 400, 900)
            new = loops._Changes(loops._Around(links, ring, {}), ring)
            assert new.now[:3] == pytest.approx(_plain(net, ring))
            for i, j in itertools.permutations(range(len(ring) - 1), 2):
                ways = _ways_outside(net, ring, ring[i], ring[j])
                if not ways:
                    assert not np.isfinite(new.cost[i, j])
                    continue
                other = new.loop(i, j)
                assert other[0] == other[-1] and len(set(other)) == len(other) - 1
                sums = _plain(net, other)
                assert (new.cost[i, j], new.length[i, j], new.area[i, j]) == pytest.approx(sums, abs=1e-6)
                gone = ring[i : j + 1] if j > i else ring[i:-1] + ring[: j + 1]
                least = min(_cost(net, way) for way in ways)
                assert new.cost[i, j] == pytest.approx(new.now[0] - _cost(net, gone) + least)
                checked += 1
    assert checked > 500


def test_loops_over_one_more_point():
    """Their numbers are those of the loop that comes out, which leads over the point and passes nothing twice. For nearly each point
    outside the cheapest one is there, against trying all; it is not where the cheapest ways there from two sides meet before it."""
    checked, right = 0, []
    for seed in range(10):
        net = _town(seed, side=4)
        links = _links(net, also=np.unique(net.ends))
        ring = _climb(links, loops.rings(links)[0], 400, 900)
        new = loops._Changes(loops._Around(links, ring, {}), ring)
        best: dict[int, float] = {}
        i, j, k, numbers = new.over(near=len(ring))
        for x in range(len(i)):
            if not (other := new.loop(int(i[x]), int(j[x]), int(k[x]))):
                continue
            point = int(new.around.points[k[x]])
            assert other[0] == other[-1] and len(set(other)) == len(other) - 1 and point in other and point not in ring
            assert numbers[:3, x] == pytest.approx(_plain(net, other), abs=1e-6)
            best[point] = min(best.get(point, np.inf), numbers[0, x])
            checked += 1
        least = dict.fromkeys(best, np.inf)
        for a, b in itertools.permutations(range(len(ring) - 1), 2):
            rest = ring[b:-1] + ring[: a + 1] if b > a else ring[b : a + 1]
            for way in _ways_outside(net, ring, ring[a], ring[b]):
                for point in set(way[1:-1]) & set(best):
                    least[point] = min(least[point], _cost(net, way[:-1] + rest))
        assert all(best[point] >= least[point] - 1e-6 for point in best)
        right += [best[point] <= least[point] + 1e-6 for point in best]
    assert checked > 300 and np.mean(right) > 0.9, np.mean(right)


def test_a_wide_look_makes_loops_better():
    """It never makes one worse, and finds more in some."""
    more = []
    for seed in range(8):
        links = _links(_town(seed, side=10))
        for ring in loops.rings(links)[::9]:
            if ring := _grow(links, ring, 1500, 2500):
                narrow, wide = (loops.Better(links, 1500, 2500, wide=w).settle(ring) for w in (False, True))
                more.append(links.worth(wide) - links.worth(narrow))
    assert len(more) > 40 and min(more) > -1e-9 and np.mean(np.array(more) > 0.01) > 0.05


def test_nothing_makes_a_finished_loop_better():
    """No change of one piece, tried one by one, is worth more than the least that counts."""
    low, high = 600, 1000
    for seed in range(12):
        net = _town(seed, side=4)
        links = _links(net)
        for ring in loops.rings(links)[::4]:
            nodes = links.nodes(_climb(links, ring, low, high))
            cost, length, area = _plain(net, nodes)
            for other in _all_changes(net, nodes):
                sums = _plain(net, other)
                if min(low, length) <= sums[1] <= max(high, length):
                    assert loops.worth(*sums) - loops.worth(cost, length, area) <= 2 * loops.ENOUGH / cost + 1e-9


def test_the_best_loop_is_found():
    """On towns so small that every loop can be tried, the best one that is grown is the best there is. (Of 38 towns that was so in
    37, and in the last one it was 0.01 behind.)"""
    behind = []
    for seed in range(16):
        net = _town(seed, gaps=0.2)
        links, there = _links(net), every_loop(net, 1000, 1500)
        found = [ring for r in loops.rings(links) if (ring := _grow(links, r, 1000, 1500))]
        assert bool(found) == bool(there)
        if found:
            best = max(float(loops.worth(*_plain(net, nodes))) for nodes in there)
            behind.append(best - max(links.worth(ring, hooked=False) for ring in found))
    assert len(behind) > 12 and min(behind) > -1e-6 and np.mean(np.array(behind) < 0.02) > 0.9


def test_what_stays_on_a_loop():
    """Points to keep, links that are fixed, and points that are shut."""
    net = _town(3, gaps=0)
    links = _links(net)
    ring = _climb(links, loops.rings(links)[5], 900, 1400)
    around = loops._Around(links, ring, {})
    new = loops._Changes(around, ring)
    keep, pair = {ring[1], ring[4]}, frozenset(ring[2:4])
    n = len(ring) - 1
    kept, fixed = new.leaves(keep), new.leaves((), [pair])
    for i, j in itertools.product(range(n), range(n)):
        if i != j and np.isfinite(new.cost[i, j]):
            other = new.loop(i, j)
            assert kept[i, j] == (keep <= set(other))
            assert fixed[i, j] == (pair in {frozenset(p) for p in zip(other, other[1:])})
    small = loops.rings(links)[0]
    shut = [v for v in np.unique(links.a) if v not in small][:3]
    larger = loops.Better(links, 900, 1400, shut=shut)._climb(small, ruled=False)
    assert not set(shut) & set(larger)


def test_a_loop_by_the_rules():
    """A dear ground is given up until there is little enough of it; a shape that is not wanted is left for the best other one."""
    net = _town(1, side=6, gaps=0.05)
    bad = np.zeros(len(net.ends), bool)
    bad[::3] = True
    links = _links(net, dear={"too much mud": bad})
    share = lambda nodes: (
        net.length[e := [net.between[p] for p in zip(nodes, nodes[1:])]][bad[e]].sum() / net.length[e].sum()
    )  # noqa: E731
    fault = lambda nodes: "too much mud" if share(nodes) > 0.2 else ""  # noqa: E731
    muddy = kept = 0
    links.judge(fault)
    for ring in loops.rings(links):
        if not (grown := _grow(links, ring, 900, 1600)):
            continue
        why = []
        settled = loops.Better(links, 900, 1600).settle(grown, why)
        muddy += bool(why)
        if settled:
            kept += 1
            assert not fault(links.nodes(settled)) and 900 <= links.metres(settled) <= 1600
    assert muddy > 5 and kept > 10
    grown = [links.nodes(r) for ring in loops.rings(links) if (r := _grow(links, ring, 900, 1600))]
    corner = max(range(len(net.nodes)), key=lambda v: sum(v in nodes for nodes in grown))  # most of them pass it
    shape = lambda nodes: "goes to the corner" if corner in nodes else ""  # noqa: E731
    through = [r for ring in loops.rings(links) if (r := _grow(links, ring, 900, 1600)) and corner in links.nodes(r)]
    links.judge(shape)
    assert through and all(
        s is None or corner not in links.nodes(s) for s in map(loops.Better(links, 900, 1600).settle, through)
    )


def _slowly(spots, step):
    n, (least, most, times) = len(spots), loops.HOOK
    on = np.zeros(n, bool)
    for k in range(max(1, round(least / step)), min(int(most / step), n // 2 - 1) + 1):
        for i in range(n):
            if np.hypot(*(spots[(i + k) % n] - spots[i])) * times < k * step:
                on[(i + np.arange(k + 1)) % n] = True
    return on.mean()


def test_many_loops_at_once():
    """What is told of many loops together is what each has, and those picked are the best ones that differ."""
    for seed in range(8):
        net = _town(seed)
        doors = np.random.default_rng(seed).random(len(net.nodes)) < 0.1
        links = _links(net, doors, {"bad": net.cost > net.length})
        rings = [ring for low in (400, 700) for r in loops.rings(links) if (ring := _grow(links, r, low, low + 300))]
        rings = [*rings, *(ring[::-1] for ring in rings[::2])]
        some = loops.Some(links, rings)
        assert some.length == pytest.approx([links.metres(ring) for ring in rings])
        assert some.worth() == pytest.approx([links.worth(ring, hooked=False) for ring in rings])
        assert (some.worth({"bad": 3.0}) <= some.worth() + 1e-9).all()
        best = some.best(some.worth(), 5)
        assert best[0] == np.argmax(some.worth()) and list(some.worth()[best]) == sorted(
            some.worth()[best], reverse=True
        )
        ways = [{links.between[pair] for pair in zip(rings[k], rings[k][1:])} for k in best]
        for (i, one), (j, other) in itertools.combinations(enumerate(ways), 2):
            both = links.length[list(one & other)].sum()
            assert both <= 0.7 * min(some.length[best[i]], some.length[best[j]]) + 1e-6
        assert some.best(np.full(len(rings), -np.inf), 5) == [] and loops.Some(links, []).best(np.zeros(0), 5) == []


def test_what_is_remembered_changes_nothing(monkeypatch):
    """Rings that are followed one after the other, in either order, become the same loops as each by itself, and so they do for several
    lengths at once. The same for what the rules make of them. Without the land around it in the memory that is not so."""
    monkeypatch.setattr(loops, "ROOM", 150)  # so little that not all of the town is looked at
    monkeypatch.setattr(loops, "WIDER", (150, 500))
    spans, followed = [(600, 1000), (1000, 1500), (1500, 2200)], 0
    for seed in range(10):
        net = _town(seed, side=9)
        bad = net.cost > 1.2 * net.length
        links, steps = _links(net, dear={"too much mud": bad}), lambda nodes: loops.steps(net, nodes)
        links.judge(lambda nodes: "too much mud" if net.length[steps(nodes)][bad[steps(nodes)]].sum() > 250 else "")
        rings, same = loops.rings(links), lambda ring: ring and links.same(ring)
        views = np.random.default_rng(seed).random(len(net.nodes)) < 0.1
        more, most = lambda nodes: 0.1 * min(int(views[nodes[1:]].sum()), 5), lambda ring: 0.5  # noqa: E731

        def become(rings, alone):
            out = {}
            for ring in rings:
                if alone:
                    links.forget()
                grown = loops.grow(links, ring, spans)
                fine = [r and loops.Better(links, *span).settle(r) for r, span in zip(grown, spans)]
                best = [r and loops.Better(links, 600, 2200).polish(r, more, most, 0.5) for r in fine]
                out[same(ring)] = [same(r) for r in (*grown, *fine, *best)]
            return out

        alone = become(rings, True)
        links.forget()
        assert become(rings, False) == alone, "one after the other"
        asked = sum(len(some) for some in links.seen.values())
        links.forget()
        assert become(rings[::-1], False) == alone, "the other way round"
        for ring in rings[::5]:
            links.forget()
            assert [same(_grow(links, ring, *span)) for span in spans] == alone[same(ring)][:3], "each length by itself"
        followed += asked
    assert followed > 1000


def test_dead_ends_are_taken_off():
    """Against taking off one dead end after the other."""
    for seed in range(20):
        net = _town(seed, side=7, gaps=0.4)
        use = np.random.default_rng(seed).random(len(net.ends)) < 0.9
        left = {e for e in range(len(use)) if use[e]}
        while dead := [e for e in left if any(sum(v in net.pairs[k] for k in left) == 1 for v in net.pairs[e])]:
            left.remove(dead[0])
        assert set(np.flatnonzero(loops.without_dead_ends(net.ends, use, len(net.nodes)))) == left
    assert not loops.without_dead_ends(net.ends, np.zeros(len(use), bool), len(net.nodes)).any()


def test_spots_along_a_line():
    rng = np.random.default_rng(3)
    for _ in range(20):
        line = LineString(np.cumsum(rng.uniform(-50, 50, (40, 2)), axis=0))
        at = np.sort(rng.uniform(0, line.length, 60))
        assert (
            np.abs(coords.along(line, at) - shapely.get_coordinates(shapely.line_interpolate_point(line, at))).max()
            < 1e-6
        )
        spots, step = loops.evenly(np.array(line.coords), 20)
        assert len(spots) * step == pytest.approx(line.length) and abs(step - 20) < 3
        assert np.abs(spots - coords.along(line, np.arange(len(spots)) * step)).max() < 1e-6


def test_all_loops_of_small_land():
    """Each loop between two lengths once, against another way to count them; none where the land is too large to count."""
    for seed in range(6):
        net = _town(seed, side=4, gaps=0.2)
        there = [frozenset(nodes) for nodes in every_loop(net, 500, 900)]
        found = [frozenset(links.nodes(ring)) for links in [_links(net)] for ring in loops.every(links, 500, 900)]
        assert len(found) == len(set(found)) and set(found) == set(there)
    assert loops.every(_links(_town(1, side=12)), 500, 900) == []


def test_places_to_begin_are_counted():
    net = _town(2)
    links = _links(net, doors=np.ones(len(net.nodes), bool))
    ring = loops.rings(links)[0]
    assert sum(links.doors[links.between[pair]] for pair in zip(ring, ring[1:])) == len(links.nodes(ring)) - 1


def test_hooks():
    rng = np.random.default_rng(0)
    for _ in range(10):
        n = rng.integers(20, 200)
        turn = np.arange(n) / n * 2 * np.pi
        spots = np.cumsum(rng.normal(size=(n, 2)) * 14, axis=0) + 300 * np.c_[np.cos(turn), np.sin(turn)]
        assert loops.hooks(spots, 20.0) == pytest.approx(_slowly(spots, 20.0))
    turn = np.arange(300) / 300 * 2 * np.pi
    assert loops.hooks(955 * np.c_[np.cos(turn), np.sin(turn)], 20.0) == 0, "a circle has none"
    ring = LineString(
        [(0, 0), (900, 0), (900, 600), (430, 600), (430, 1000), (400, 1000), (400, 600), (0, 600), (0, 0)]
    )
    n = round(ring.length / 20)
    spots = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * 20.0))
    assert 0.3 < loops.hooks(spots, 20.0) < 0.4, "400 m out and back, and what leads there, on a loop of 3.8 km"


def test_what_is_better():
    """Rounder, on better ways, longer and with a place to begin; a smaller loop of the same shape is not."""
    circle = lambda r, price=1.0: (price * 2 * np.pi * r, 2 * np.pi * r, np.pi * r**2)  # noqa: E731
    assert loops.worth(*circle(1000)) > loops.worth(*circle(1000, 1.2)) > loops.worth(*circle(1000, 1.5))
    assert loops.worth(*circle(1000)) > loops.worth(*circle(800))
    assert loops.worth(6000, 6000, 6000 * 100) < loops.worth(6000, 6000, 1500**2)
    assert loops.worth(*circle(1000), 3) == pytest.approx(loops.worth(*circle(1000)) + loops.DOOR)
    assert loops.worth(*circle(1000), 1) == loops.worth(*circle(1000), 5), "one place to begin is enough"
    assert loops.worth(6000, 6000, -(1500**2)) == loops.worth(6000, 6000, 1500**2), "whichever way round"


def test_an_old_loop_on_a_new_network():
    """The pieces of it that are still there, in its order, wherever it begins."""
    net = _net(
        [(0, 0), (300, 0), (600, 0), (600, 400), (300, 400), (0, 400), (300, 200)],
        [(0, 1), (1, 2), (2, 3), (4, 5), (5, 0), (1, 6), (6, 4)],
    )  # between 3 and 4 there is no way any more
    corners = [(0, 0), (300, 0), (600, 0), (600, 400), (300, 400), (0, 400), (0, 0)]
    whole = LineString(corners)
    assert mend.trace(net, whole) == [[4, 5, 0, 1, 2, 3]]
    later = LineString([(600, 200), (600, 400), (0, 400), (0, 0), (600, 0), (600, 200)])
    assert mend.trace(net, later) in ([[4, 5, 0, 1, 2]], [[4, 5, 0, 1, 2, 3]]), "it begins in the middle of a way"
    turned = mend.trace(net, LineString(corners[::-1]))
    assert turned == [[3, 2, 1, 0, 5, 4]]
    rounded = LineString([(x + 0.05, y - 0.05) for x, y in corners])
    assert mend.trace(net, rounded) == [[4, 5, 0, 1, 2, 3]]
    assert mend.trace(net, LineString([(0, 900), (500, 900), (500, 1200), (0, 900)])) == []


def test_an_old_loop_cuts_a_corner_of_the_new_network():
    """A link that once left the way at a flat angle, 10 m before the node, now begins at the node with a hook of 2 m."""
    net = _net([(0, 0), (300, 0), (600, 62), (600, 400), (0, 400)], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
    net.lines[1] = LineString([(300, 0), (300, 2), (600, 62)])
    loop = LineString([(0, 0), (290, 0), (600, 62), (600, 400), (0, 400), (0, 0)])
    assert mend.trace(net, loop) == [[0, 1, 2, 3, 4, 0]]
    net.lines[1] = LineString([(300, 0), (300, 5), (600, 65)])
    assert all((1, 2) not in zip(piece, piece[1:]) for piece in mend.trace(net, loop)), "5 m beside it is another way"


def test_the_nearest_way_that_two_loops_share():
    net = _town(2, gaps=0)
    ways = [set(range(0, 12)), set(range(20, 26))]
    apart = routes.Apart(net, ways, 0.5)
    assert apart(list(range(12, 20))) and not apart(list(range(2, 12))) and not apart(list(range(0, 40)))
    assert np.flatnonzero(apart.taken).tolist() == [*range(0, 12), *range(20, 26)]
