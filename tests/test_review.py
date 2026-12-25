"""The loops for the owner's review, and what keeps their words: offline, and on the downloaded park."""

import http.client
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring

from estonian_hiking_trails_mcp import checks, coords, loops, mend, output, places, review, routes, server, tracks
from estonian_hiking_trails_mcp import park as parks

LOOPS = {
    "area": "west of here",
    "loops": [
        {"n": 1, "id": "a-3km-00001", "name": "A loop", "km": 3.0, "metres": 3000.0, "parts": [["path", [[600_000, 6_600_000], [601_500, 6_600_000]]], ["ridge", [[601_500, 6_600_000], [600_000, 6_600_000]]]]},
        {"n": 2, "id": "b-4km-00002", "name": "B loop", "km": 4.0, "metres": 4000.0, "parts": [["path", [[610_000, 6_600_000], [614_000, 6_600_000]]]]},
    ],
}  # fmt: skip


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "loops.json").write_text(json.dumps(LOOPS))
    return tmp_path


def test_what_is_said_is_kept(folder):
    """Every version is in the log, the last one counts, and a new start of the program finds it."""
    mine = review.Remarks(folder)
    mine.put("a-3km-00001", {"comment": "märg õõtsik 🐻\nno way round"})
    spot = {"x": 600_750.2, "y": 6_600_030, "words": "fence"}
    kept = mine.put("a-3km-00001", {"verdict": "no", "comment": "", "spots": [spot, {"x": 605_000, "y": 6_600_000}]})
    assert [s["km"] for s in kept["spots"]] == [0.75, None], "on the loop, and far from it"
    assert coords.parse(kept["spots"][0]["at"]) == pytest.approx((600_750.2, 6_600_030), abs=1)
    mine.put(review.LAND, {"spots": [{"x": 620_000, "y": 6_600_000, "words": "why is nothing here?"}]})
    assert review.Remarks(folder).said == mine.said
    log = [json.loads(row) for row in (folder / "remarks.log").read_text().splitlines()]
    assert [v["comment"] for v in log] == ["märg õõtsik 🐻\nno way round", "", ""], "what was taken back is still there"
    table = json.loads((folder / "remarks.json").read_text())
    assert [(v["n"], v["verdict"]) for v in table] == [(1, "no"), (None, "")] and table[1]["route"] == review.LAND
    for file in ("remarks.log", "remarks.json"):
        assert (folder / file).stat().st_mode & 0o077 == 0, "for the owner alone"


def test_what_was_said_of_a_loop_that_is_gone(folder):
    """It stays, with the number and name that the loop had."""
    review.Remarks(folder).put("b-4km-00002", {"verdict": "good"})
    gone = {k: LOOPS["loops"][1][k] for k in ("id", "n", "name", "km")}
    (folder / "loops.json").write_text(json.dumps({**LOOPS, "loops": LOOPS["loops"][:1], "before": [gone]}))
    (told,) = review.Remarks(folder).table()
    assert (told["n"], told["name"], told["verdict"]) == (2, "B loop", "good")


def test_a_row_that_was_cut_short(folder):
    """The computer went down while a remark was written: the ones before and after it are safe."""
    review.Remarks(folder).put("a-3km-00001", {"comment": "first"})
    with open(folder / "remarks.log", "ab") as log:
        log.write(b'{"route": "b-4km-00002", "comm')
    again = review.Remarks(folder)
    again.put("b-4km-00002", {"comment": "second"})
    assert {k: v["comment"] for k, v in review.Remarks(folder).said.items()} == {
        "a-3km-00001": "first",
        "b-4km-00002": "second",
    }


@pytest.mark.parametrize(
    "said",
    [
        {"verdict": "great"},
        {"comment": 5},
        {"spots": "x"},
        {"spots": [{"x": 1, "y": 2}]},
        {"spots": [{"y": 6_600_000}]},
        {"spots": [{"x": float("nan"), "y": 6_600_000}]},
        [],
    ],
)
def test_remarks_that_are_none(folder, said):
    mine = review.Remarks(folder)
    with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):
        mine.put("a-3km-00001", said)
    assert mine.said == {} and (folder / "remarks.log").read_bytes() == b""


@pytest.fixture
def ask(folder):
    """The page's server, and a way to ask it: status, headers and body."""
    page = review._Server(folder, 0)
    threading.Thread(target=page.serve_forever, daemon=True).start()
    host = f"127.0.0.1:{page.server_port}"

    def one(method, path, body=None, **headers):
        line = http.client.HTTPConnection("127.0.0.1", page.server_port, timeout=5)
        sent = {"Content-Type": "application/json", "Origin": f"http://{host}"} if method == "PUT" else {}
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        line.request(method, path, body, {"Host": host, **sent, **headers})
        reply = line.getresponse()
        return reply.status, dict(reply.headers), reply.read()

    yield one
    page.shutdown()
    page.server_close()


def test_the_page_is_served(ask):
    status, headers, body = ask("GET", "/")
    assert status == 200 and b"page.js" in body and "maaamet.ee" in headers["Content-Security-Policy"]
    assert headers["Referrer-Policy"] == "no-referrer", "the map service does not learn where the page is"
    for name in review.FILES:
        assert ask("GET", f"/{name}")[0] == 200, name
    assert json.loads(ask("GET", "/loops.json")[2])["area"] == "west of here"
    assert ask("GET", "/../park.py")[0] == ask("GET", "/gpx/x-1km-00000.gpx")[0] == ask("GET", "/remarks.log")[0] == 404


def test_the_page_saves(ask, folder):
    said = json.dumps({"verdict": "good", "comment": "õ", "spots": []})
    status, _, body = ask("PUT", "/remarks/a-3km-00001", said)
    assert status == 200 and json.loads(body)["verdict"] == "good"
    assert json.loads(ask("GET", "/remarks.json")[2])["a-3km-00001"]["comment"] == "õ"
    assert ask("PUT", "/remarks/unknown", said)[0] == 404 and ask("PUT", "/remarks/a-3km-00001", "{")[0] == 400
    assert ask("PUT", "/remarks/a-3km-00001", json.dumps({"comment": "x" * review.LONGEST}))[0] == 413
    more = {**LOOPS, "loops": [*LOOPS["loops"], {**LOOPS["loops"][0], "n": 3, "id": "new-3km-00003"}]}
    (folder / "loops.json").write_text(json.dumps(more))
    assert ask("PUT", "/remarks/new-3km-00003", said)[0] == 200, "loops that came in since the start are known"


def test_the_loops_change_while_the_page_is_open(ask, folder):
    """The page can tell that there are new ones, and what is typed about a loop that has gone meanwhile is kept."""
    before = ask("GET", "/loops.json")[1]["X-Loops"]
    assert ask("GET", "/remarks.json")[1]["X-Loops"] == before
    gone = {k: LOOPS["loops"][1][k] for k in ("id", "n", "name", "km")}
    (folder / "loops.json").write_text(json.dumps({**LOOPS, "loops": LOOPS["loops"][:1], "before": [gone]}))
    said = json.dumps({"comment": "too wet", "spots": [{"x": 612_000, "y": 6_600_000, "words": "here"}]})
    status, headers, _ = ask("PUT", "/remarks/b-4km-00002", said)
    assert status == 200 and headers["X-Loops"] != before
    (kept,) = json.loads((folder / "remarks.json").read_text())
    assert (kept["n"], kept["comment"], kept["spots"][0]["words"]) == (2, "too wet", "here")


def test_only_the_page_itself_may_ask(ask, folder):
    """Other sites in the same browser reach this address too: under their own name, or with one that leads here."""
    said = json.dumps({"verdict": "no"})
    assert ask("GET", "/loops.json", Host="evil.example")[0] == 403
    assert ask("GET", "/loops.json", Origin="https://evil.example")[0] == 403
    assert ask("PUT", "/remarks/a-3km-00001", said, Origin="https://evil.example")[0] == 403
    assert ask("PUT", "/remarks/a-3km-00001", said, Content_Type="text/plain")[0] == 403
    assert not (folder / "remarks.json").exists()


@pytest.mark.connects
def test_the_page_on_the_wifi(folder, monkeypatch, capsys):
    """At its own address there, and only under that name. What is said at one address is seen at the other."""
    monkeypatch.setattr(review, "_wlan", lambda: ("127.0.0.2", 24))
    monkeypatch.setattr(review, "_folder", lambda words: folder)
    started, serve = [], review._Server.serve_forever

    def forever(server):
        started.append(server)
        if server.server_address[0] == "127.0.0.2":
            return serve(server, 0.05)
        there = started[0] if started[0] is not server else None
        while there is None:  # the other one starts in a thread of its own
            time.sleep(0.01)
            there = next((s for s in started if s is not server), None)
        host, said = f"127.0.0.2:{server.server_port}", json.dumps({"comment": "from the phone"})
        for name, origin, status in ((host, host, 200), (host, "evil.example", 403), ("evil.example", host, 403)):
            line = http.client.HTTPConnection("127.0.0.2", server.server_port, timeout=5)
            head = {"Host": name, "Origin": f"http://{origin}", "Content-Type": "application/json"}
            line.request("PUT", "/remarks/a-3km-00001", said, head)
            assert line.getresponse().status == status
        assert server.remarks.said["a-3km-00001"]["comment"] == "from the phone"
        there.shutdown()
        there.server_close()
        raise KeyboardInterrupt

    monkeypatch.setattr(review._Server, "serve_forever", forever)
    review.main(["here", "--wlan", "--port=0"])
    assert "http://127.0.0.2:" in capsys.readouterr().out and len(started) == 2
    monkeypatch.setattr(review, "_wlan", lambda: None)
    monkeypatch.setattr(review._Server, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    review.main(["here", "--wlan", "--port=0"])
    assert "on no Wi-Fi" in capsys.readouterr().out


def test_a_full_disk_is_told(ask, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(review.os, "fsync", full)
    status, _, body = ask("PUT", "/remarks/a-3km-00001", json.dumps({"comment": "x"}))
    assert status == 500 and "No space left" in json.loads(body)["error"], "the page keeps the words and tries again"


def in_common(n, *pairs):
    """Loops of 1 km, and the metres that some of them share."""
    metres = np.zeros((n, n))
    for a, b, m in pairs:
        metres[a, b] = metres[b, a] = m
    return metres, np.full(n, 1000.0)


def test_the_best_loops_that_do_not_repeat_each_other():
    """Loop 0 repeats 1 and 2, which are worth more together; 3 stands alone; 4 shares a fifth with 3."""
    metres, long = in_common(5, (0, 1, 500), (0, 2, 210), (3, 4, 200))
    assert review.choose(metres, long, np.array([10.0, 6.0, 6.0, 1.0, 1.0])) == [1, 2, 3, 4]
    assert review.choose(metres, long, np.array([20.0, 6.0, 6.0, 1.0, 1.0])) == [0, 3, 4]
    assert review.choose(metres, long, np.array([0.0, 6.0, 6.0, 1.0, 1.0]), there=1) == [0, 3, 4], "it is there already"
    long[1] = 2600  # a fifth of the shorter one counts, not of the longer one
    assert review.choose(metres, long, np.array([1.0, 6.0, 6.0, 1.0, 1.0])) == [1, 2, 3, 4]


def test_no_loop_is_put_together_from_pieces_of_others():
    """Loop 0 shares only 150 m with each of four others, but 600 m of its 1000 m in all: one of the five has to go."""
    metres, long = in_common(5, *((0, k, 150) for k in range(1, 5)))
    assert review.choose(metres, long, np.array([1.0, 2.0, 2.0, 2.0, 2.0])) == [1, 2, 3, 4]
    assert review.choose(metres, long, np.array([3.0, 1.0, 2.0, 2.0, 2.0])) == [0, 2, 3, 4]
    metres, long = in_common(7, *((0, k, 150) for k in range(1, 6)))
    assert review.choose(metres, long, np.ones(7), there=5) == [0, 1, 2, 3, 4, 6], (
        "what is there stays, and keeps out only 5"
    )
    metres, long = in_common(5, *((4, k, m) for k, m in enumerate((637, 631, 654, 578))))
    assert review.choose(metres, long * 5, np.ones(5), there=4) == [0, 1, 2, 3, 4], "just half of it is not too much"
    metres, long = in_common(4, *((3, k, 180) for k in range(3)))
    assert review.choose(metres, long, np.ones(4), there=3) == [0, 1, 2], "over half of the new one is on those there"


def test_remarks_with_the_same_words_are_one():
    look = [
        "km 1.03: ditch, 2-4 m wide, no bridge or culvert mapped (59.51234,25.61234)",
        "km 2.49: ditch, 2-4 m wide, no bridge or culvert mapped (59.51111,25.61111)",
        "km 1.79: 106 m in a wetland",
        "km 0.0 to 0.98, 1.46 to 1.7: along forest rides",
        "km 1.09 (19 m), 1.13 (6 m): through a yard",
        "the car: it stands on private land",
    ]
    assert review._notes(look) == [
        {"on": [[1.03, 1.03], [2.49, 2.49]], "words": "ditch, 2-4 m wide, no bridge or culvert mapped"},
        {"on": [[1.79, 1.9]], "words": "in a wetland"},
        {"on": [[0.0, 0.98], [1.46, 1.7]], "words": "along forest rides"},
        {"on": [[1.09, 1.09], [1.13, 1.13]], "words": "through a yard"},
        {"on": [], "words": "the car: it stands on private land"},
    ]


def test_places_follow_each_other():
    spots = {"east": (900, 0), "north-west": (0, 900), "middle": (300, 500), "south": (500, 0)}
    assert review._chain({k: np.array(v) for k, v in spots.items()}) == ["north-west", "middle", "south", "east"]


@pytest.mark.connects
def test_the_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(parks, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="Name a part of the park"):
        review.main([])
    built = []

    def build(words, say):
        built.append(words)
        folder = review._folder(words)
        folder.mkdir(parents=True)
        (folder / "loops.json").write_text(json.dumps(LOOPS | {"area": words}))

    monkeypatch.setattr(review, "build", build)
    monkeypatch.setattr(review._Server, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt))
    review.main(["west", "of", "Võsu", "--port=0"])
    review.main(["--port=0"])
    assert built == ["west of Võsu"] and (tmp_path / "review" / "west-of-vosu").exists(), "searched once"
    assert capsys.readouterr().out.count("has 2 loops") == 2
    monkeypatch.setattr(server.sys, "argv", ["x", "review", "--port=0"])
    server.main()


# ------------------------------------------------------------------------------------------------ on the downloaded park


on_the_park = pytest.mark.skipif(not (parks.DATA / "park.pickle").exists(), reason="no local copy of the park")


SETS = (((3, 4), (4, 5)), ((5, 6),))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """All loops of 3 to 5 km between Kolga and Kolgaküla, also poor ones, and a set of its own of 5 to 6 km, as the page gets them."""
    words, there = "between Kolga and Kolgaküla", tmp_path_factory.mktemp("park")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(routes, "DATA", there)
        m.setattr(review, "_folder", lambda words: there)
        m.setattr(review, "_keep_links", lambda *_: None)
        m.setattr(review, "LEAST", -9)
        folder = review.build(words, SETS)
        first = json.loads((folder / "loops.json").read_text())
        found = [routes.read(v["id"]) for v in first["loops"]]
        sets = [[r for r, v in zip(found, first["loops"]) if v["set"] == k] for k in (0, 1)]
        other = routes.save(routes.Route("", "new", ["new"], found[0].line.reverse()))
        review.describe(words, [[*sets[0][1:], other], sets[1]], SETS)
        second = json.loads((folder / "loops.json").read_text())
    park, words = parks.load(), "between Kolga and Kolgaküla"
    return SimpleNamespace(park=park, land=review.Land(park, words), first=first, found=found, sets=sets, second=second)


def beside(line, others):
    """Of points along a line which run within 15 m of one of the others, in one direction with it: from the lines alone."""
    one, some = np.array([line], dtype=object), np.array(others, dtype=object)
    return (tracks.follow(one, some, review.BESIDE)[2] >= 0).mean()


@on_the_park
@pytest.mark.parametrize("number, least", [(0, 10), (1, 3)])
@pytest.mark.slow
def test_no_loop_repeats_another(small, number, least):
    lines = [r.line for r in small.sets[number]]
    assert len(lines) >= least
    for k, a in enumerate(lines):
        rest = lines[:k] + lines[k + 1 :]
        assert all(beside(a, [b]) < review.SHARED + 0.03 for b in rest if b.length >= a.length), "of the shorter one"
        assert beside(a, rest) < 1 - review.OWN + 0.03, "enough of it is on no other"


@on_the_park
@pytest.mark.slow
def test_the_page_tells_what_loops_share(small):
    """With those of the same set, and apart from that with those of the shorter one."""
    told = {v["n"]: (r.line, v) for r, v in zip(small.found, small.first["loops"])}
    assert {v["set"] for _, v in told.values()} == {0, 1} and small.first["sets"] == [[3, 5], [5, 6]]
    for key in ("shares", "over"):
        assert any(v[key] for _, v in told.values())
        for n, (line, one) in told.items():
            for other, metres in one[key]:
                there, its = told[other]
                assert beside(line, [there]) * line.length == pytest.approx(metres, abs=0.03 * line.length + 20)
                assert (one["set"], its["set"]) in ({(0, 0), (1, 1)} if key == "shares" else {(1, 0)})
                assert key == "over" or [n, metres] in its["shares"], "both tell it"


@on_the_park
@pytest.mark.slow
def test_no_other_loop_fits(small, monkeypatch):
    """Another search of the whole place beside these finds none more. What it asks about each loop, by its ways, is what the choice
    asks, by its line."""
    found, park, land = small.sets[0], small.park, small.land
    monkeypatch.setattr(review, "LEAST", -9)
    said: list[str] = []
    again = review.one_set(land, SETS[0], said.append, stay=found)
    assert [r.id for r in again] == [r.id for r in found] and "new ones fit" in said[-1]
    some, fits = found[::2], review.Beside(land.shared, found[::2])  # beside every second one some do fit
    links, n = land.links, len(some)
    grown = [links.nodes(r) for ring in loops.rings(links)[::3] if (r := loops.grow(links, ring, [(3000, 5000)])[0])]
    lines = [*some, *(routes.as_route(park, v) for v in grown)]
    metres, long = land.shared.common(lines), np.array([r.line.length for r in lines])
    choice = []
    for k in range(n, len(lines)):
        these = [*range(n), k]
        choice.append(n in review.choose(metres[np.ix_(these, these)], long[these], np.ones(n + 1), n))
    ways = [loops.steps(park.network, v) for v in grown]
    assert len(grown) > 40 and np.mean(np.array(choice) == [fits(v) for v in ways]) > 0.93
    alone, same = review.Beside(land.shared, some[1:]), fits.without(0)
    assert [alone(v) for v in ways] == [same(v) for v in ways] and (alone.taken == same.taken).all()
    taken = shapely.union_all(shapely.buffer([r.line for r in some], 1))
    assert shapely.intersection(shapely.union_all(park.network.lines[fits.taken]), taken).length > 0.9 * long[:n].sum()


@on_the_park
@pytest.mark.slow
def test_what_the_owner_spoke_of_stays(small, tmp_path, monkeypatch):
    """A new search keeps the loops that they called good, as they are if nothing is wrong with them, and may take those with a maybe
    again. One with a no goes."""
    good, bad, *_ = sorted(small.sets[0], key=lambda r: -r.line.length)
    long = small.sets[1][0]
    monkeypatch.setattr(routes, "DATA", tmp_path)
    monkeypatch.setattr(review, "_folder", lambda words: tmp_path)
    monkeypatch.setattr(review, "_keep_links", lambda *_: None)
    for r in small.found:
        routes.save(r)
    (tmp_path / "loops.json").write_text(json.dumps(small.first))
    mine = review.Remarks(tmp_path)
    mine.put(good.id, {"verdict": "good"})
    mine.put(bad.id, {"verdict": "no", "comment": "wet"})
    mine.put(review.LAND, {"spots": [{"x": 600_000, "y": 6_600_000, "words": "and here?"}]})
    mine.put(long.id, {"verdict": "maybe"})
    spots = [long.line.interpolate(k / 10, normalized=True) for k in range(1, 10)]
    away = lambda p: mend.Wishes(away=[(p.x, p.y)])  # noqa: E731
    led = lambda p: mend.mend(small.park, long.line, away(p), 5000, 6000)  # noqa: E731
    spot = next(p for p in spots if (v := led(p)) and away(p).met(long.line, _line(v))[0][1])
    (tmp_path / "wishes.json").write_text(json.dumps({long.id: {"away": [[spot.x, spot.y]]}}))
    links, there = small.land.links, {review._ways(small.park.network, r) for r in small.found}
    grown = (loops.grow(links, ring, [(3000, 5000)])[0] for ring in loops.rings(links))
    others = (routes.as_route(small.park, links.nodes(ring)) for ring in grown if ring)
    seen, new = [], next(r for r in others if review._ways(small.park.network, r) not in there)

    def one_set(land, spans, say, stay, more):
        assert [line.equals(bad.line) for line in land.refused] == [True], "the one that they said no to"
        seen.append((stay, more))
        return [*stay, *more, *([new] if spans == SETS[0] else [])]

    monkeypatch.setattr(review, "one_set", one_set)
    review.build("between Kolga and Kolgaküla", SETS)
    ((stay, more), (none, again)) = seen
    assert [r.id for r in stay] == [good.id] and not more and not none and [r.was for r in again] == [long.id]
    told = {v["id"]: v for v in json.loads((tmp_path / "loops.json").read_text())["loops"]}
    number = {v["id"]: v["n"] for v in small.first["loops"]}
    assert told[good.id]["n"] == number[good.id] and "was" not in told[good.id], "it stays as it is"
    (mended,) = [v for v in told.values() if "was" in v]
    assert mended["n"] == number[long.id] and mended["was"]["id"] == long.id and mended["set"] == 1
    assert mended["was"]["wishes"] == [{"at": [spot.x, spot.y], "met": True}] and mended["was"]["left"] < 1
    assert bad.id not in told and max(v["n"] for v in told.values()) == len(number) + 1
    assert {v["id"]: v["n"] for v in json.loads((tmp_path / "loops.json").read_text())["before"]}[long.id] == mended[
        "n"
    ]
    monkeypatch.setattr(review, "one_set", lambda *_: [])
    with pytest.raises(routes.NoRoute, match="no loop of 3 km or more"):
        review.build("between Kolga and Kolgaküla", SETS)


@on_the_park
@pytest.mark.slow
def test_loops_that_have_come_to_repeat_each_other(small, monkeypatch):
    """The one that has changed more is mended beside the others. If neither can be, the better one stays. The rest is left alone."""
    monkeypatch.setattr(review.routes, "read", lambda route: before[route])

    small_ways = lambda line: review._edges(small.park.network, routes.Route("", "", [""], line))  # noqa: E731
    mine, shared = small.sets[0], small.land.shared
    alone = lambda r: review.Beside(shared, [v for v in mine if v is not r], review.STRICTER)(small_ways(r.line))  # noqa: E731
    one = next(r for r in mine if alone(r))
    two, *rest = [r for r in mine if r is not one]
    twin = routes.Route(
        "", "twin", ["twin"], LineString([*two.line.coords[5:], *two.line.coords[1:6]]), score=two.score - 1
    )
    before, asked = {"old": routes.Route("old", "", [""], one.line)}, []
    twin = routes.replace(twin, was="old")  # nothing of the old one is left

    def again(route, fits):
        asked.append(route.name)
        assert not fits(small_ways(two.line)) and fits(small_ways(one.line))
        return routes.replace(one, name="mended")

    some = [two, twin, *rest]
    review._part(shared, some, again)
    assert asked == ["twin"] and [r.name for r in some] == [two.name, "mended", *(r.name for r in rest)]
    some = [twin, two, *rest]
    review._part(shared, some, lambda route, fits: None)
    assert [r.name for r in some] == [two.name, *(r.name for r in rest)]
    some = list(small.sets[0])
    review._part(shared, some, lambda route, fits: pytest.fail("they do not repeat each other"))
    assert some == small.sets[0]


@on_the_park
@pytest.mark.slow
def test_the_page_tells_what_the_check_tells(small):
    for route, told in zip(small.found, small.first["loops"]):
        full = checks.check(small.park, route, None)
        assert full["crosses_itself"] == "no" and full["major_asphalt_roads_crossed"] == "none"
        ground = full["ground"]
        assert sum(ground.get(w, 0) for w in ("path", "earth road", "forest ride", "ridge")) >= 0.47
        assert full["km_off_forest_ways"] <= 0.15 * full["km"] + 0.1
        shortest, longest = small.first["sets"][told["set"]]
        assert told["ground"] == ground and told["km"] == full["km"] and shortest <= told["km"] <= longest
        points = [p for _, some in told["parts"] for p in some]
        assert LineString(points).hausdorff_distance(route.line) < 2 and points[0] == points[-1], (
            "the whole loop, closed"
        )
        for (_, a), (_, b) in zip(told["parts"], told["parts"][1:]):
            assert a[-1] == b[0]
        assert {w for w, _ in told["parts"]} <= set(output.GROUND)
        along = {n["words"] for n in told["notes"]}
        for one in full["off_forest_ways"]:
            assert one["to_km"] - one["from_km"] < 0.03 or any(one["ground"] in words for words in along), (
                "gravel is told"
            )
        inside = {z.name.split(", ", 1)[-1] for z in small.park.zones if z.shape.intersection(route.line).length > 2}
        assert {z["name"] for z in told["zones"]} == inside, "closed zones are shown with their season"
        assert all(a <= b <= told["metres"] / 1000 + 0.02 for n in told["notes"] for a, b in n["on"])


@on_the_park
@pytest.mark.slow
def test_a_loop_keeps_its_number(small):
    before, after = ({v["id"]: v["n"] for v in d["loops"]} for d in (small.first, small.second))
    assert sorted(before.values()) == list(range(1, len(before) + 1))
    assert all(after[k] == before[k] for k in after if k in before) and len(after) == len(before)
    assert [n for k, n in after.items() if k not in before] == [len(before) + 1], "a new one gets a new number"
    (gone,) = small.second["before"]
    assert before[gone["id"]] == gone["n"] and gone["n"] not in after.values(), "and never that of one that is gone"


# ------------------------------------------------------------------------------------------------ mending


@pytest.fixture(scope="module")
def whole():
    """Good loops of 5 to 9 km from different places, as nodes and as they are saved."""
    park = parks.load()
    found, tried = routes.search(park, None, [], 5, 9, 0.25, 0, 6, places.part(park, "west of Võsu"), store=False)
    assert len(found) >= 4, tried
    lines = [LineString(np.round(r.line.coords, 1)) for r in found]
    return SimpleNamespace(park=park, net=park.network, g=routes.graph(park, 0, "search"), lines=lines)


def _drawn(whole, nodes):
    return routes.line_of(whole.net, nodes)


@on_the_park
@pytest.mark.slow
def test_a_loop_that_is_fine_stays_as_it_is(whole):
    for line in whole.lines:
        nodes = mend.mend(whole.park, line, mend.Wishes(), 5000, 9000, liked=True)
        assert _drawn(whole, nodes).hausdorff_distance(line) < 1.5
        turned = LineString([*line.coords[40:], *line.coords[1:41]])
        assert (
            _drawn(whole, mend.mend(whole.park, turned, mend.Wishes(), 5000, 9000, True)).hausdorff_distance(line) < 1.5
        )


@on_the_park
def test_a_piece_that_is_gone_is_led_another_way(whole):
    """A loop leaves the ways for 100 m, as the old ones did round yards: it is back on them, and the rest of it is the same."""
    for line in whole.lines:
        a, b = 0.4 * line.length, 0.4 * line.length + 120
        middle = line.interpolate((a + b) / 2)
        way = np.subtract(line.interpolate(b).coords[0], line.interpolate(a).coords[0])
        aside = Point(middle.x - 0.4 * way[1], middle.y + 0.4 * way[0])
        gone = LineString([*substring(line, 0, a).coords, aside.coords[0], *substring(line, b, line.length).coords])
        nodes = mend.mend(whole.park, gone, mend.Wishes(), 5000, 9000, liked=True)
        new = _drawn(whole, nodes)
        assert new.coords[0] == new.coords[-1] and not routes.meets_itself(new)
        assert mend.left(line, new) > 0.7 and new.distance(aside) > 5
        assert abs(new.length - line.length) < 0.36 * line.length


@on_the_park
@pytest.mark.slow
def test_a_loop_is_led_where_it_is_wanted(whole):
    """Over another way beside it, off a place, and longer; what lies far from there stays."""
    led = off = longer = 0
    for line in whole.lines:
        loop = mend._Loop(whole.park, whole.g, line)
        new = loops._Changes(loops._Around(loop.links, loop.ring, {}), loop.ring)
        i, j = np.nonzero(
            np.isfinite(new.cost) & (np.abs(new.length - new.now[1]) < 500) & (new.cost < new.now[0] + 300)
        )
        for k in range(0, len(i), max(1, len(i) // 3)):  # some change that is a little worse than the loop
            other = _drawn(whole, loop.links.nodes(new.loop(int(i[k]), int(j[k]))))
            away = [p for p in map(Point, other.coords) if p.distance(line) > 60]
            e = whole.net.index.query(away, predicate="dwithin", distance=1)[1] if away else []
            ways = [v for v in e if not routes.LAND[whole.net.way[v]] and whole.g.use[v] and whole.net.length[v] > 40]
            if not ways:
                continue
            spot = whole.net.lines[ways[0]].interpolate(0.5, normalized=True)
            nodes = mend.mend(whole.park, line, mend.Wishes(through=[(spot.x, spot.y)]), 5000, 9000, liked=True)
            assert nodes and mend.left(line, _drawn(whole, nodes)) >= mend.HALF
            led += _drawn(whole, nodes).distance(spot) < 1
        for at in (0.1, 0.5, 0.9):
            spot = line.interpolate(at, normalized=True)
            nodes = mend.mend(whole.park, line, mend.Wishes(away=[(spot.x, spot.y)]), 5000, 9000, liked=True)
            off += _drawn(whole, nodes).distance(spot) > 15
        nodes = mend.mend(whole.park, line, mend.Wishes(longer=True), 5000, 13_000, liked=True)
        longer += _drawn(whole, nodes).length >= 1.19 * line.length
    # Not everywhere is there another way: on 2026-12-25 at 15 of 18 places.
    assert led >= 5 and off >= 2 * len(whole.lines) and longer >= len(whole.lines) - 2, (led, off, longer)


@on_the_park
def test_a_loop_begins_where_it_is_wanted(whole):
    """Anywhere on it, or up to 300 m beside it; the way itself does not change for that, if it leads there."""
    for line in whole.lines:
        spot = line.interpolate(0.5, normalized=True)
        wishes = mend.Wishes(begin=(spot.x, spot.y))
        new = _drawn(whole, mend.mend(whole.park, line, wishes, 5000, 9000, liked=True))
        assert Point(new.coords[0]).distance(spot) < 101 and mend.left(line, new) > 0.95
        assert wishes.met(line, new) == [((spot.x, spot.y), True)] and not wishes.met(line, line)[0][1]


@on_the_park
@pytest.mark.slow
def test_what_a_mended_loop_keeps(whole):
    """Whatever is wished: it is not under 5 km, unless it was, keeps half of its way if they like it, else a third, and the rules."""
    park, rng, checked = whole.park, np.random.default_rng(4), 0
    for line in whole.lines:
        for at in rng.uniform(0, 1, 3):
            spot = line.interpolate(at, normalized=True)
            for liked, least in ((True, 0.5), (False, 1 / 3)):
                nodes = mend.mend(park, line, mend.Wishes(away=[(spot.x, spot.y)]), 5000, 13_000, liked)
                assert nodes or not liked, "a loop that they like stays, also if the wish can't be met"
                if nodes:
                    new, f = _drawn(whole, nodes), routes.Facts(whole.net, nodes)
                    assert new.length >= min(5000, line.length) - 1 and mend.left(line, new) >= least - 0.001
                    assert f.hard_run <= 301 and f.idle_run <= 31 and not routes.meets_itself(new)
                    checked += 1
    assert checked > 20


@on_the_park
@pytest.mark.slow
def test_what_was_said_lasts(tmp_path, monkeypatch):
    """Over three rebuilds: a loop that was mended stays as it was mended, with the verdict on the one before; one that was refused
    does not come back; and another part of the park keeps its own links."""
    monkeypatch.setattr(routes, "DATA", tmp_path)
    monkeypatch.setattr(review, "_folder", lambda words: tmp_path)
    words, sets = "between Kolga and Kolgaküla", (((4, 6),),)
    page = lambda: json.loads((tmp_path / "loops.json").read_text())["loops"]  # noqa: E731
    review.build(words, sets)
    first = page()
    good, bad = first[0], first[-1]
    line = routes.read(good["id"]).line
    able = lambda p: mend.mend(parks.load(), line, mend.Wishes(away=[p]), 4000, 6000, True)  # noqa: E731
    spots = [line.interpolate(k / 12, normalized=True).coords[0] for k in range(12)]
    away = next(p for p in spots if (v := able(p)) and mend.Wishes(away=[p]).met(line, _line(v))[0][1])
    mine = review.Remarks(tmp_path)
    mine.put(good["id"], {"verdict": "good", "comment": "not over there"})
    mine.put(bad["id"], {"verdict": "no"})
    (tmp_path / "wishes.json").write_text(json.dumps({good["id"]: {"away": [away]}}))
    for _ in range(2):
        review.build(words, sets)
        (mended,) = [v for v in page() if v["n"] == good["n"]]
        assert mended["id"] != good["id"] and mended["was"]["id"] == good["id"]
        assert mended["was"]["wishes"] == [{"at": list(away), "met": True}]
        assert routes.read(mended["id"]).line.distance(Point(away)) > 15
        assert bad["n"] not in {v["n"] for v in page()}
        assert not any(review._alike(routes.read(v["id"]).line, [routes.read(bad["id"]).line]) for v in page())
    assert review.Remarks(tmp_path).last(mended["id"])["verdict"] == "good"
    mine = review.Remarks(tmp_path)
    mine.put(mended["id"], {"comment": "wet here"})
    assert mine.last(mended["id"])["verdict"] == "good" and mine.last(mended["id"])["comment"] == "wet here"
    mine.put(mended["id"], {"verdict": "no"})
    assert mine.last(mended["id"])["verdict"] == "no"


def _line(nodes):
    return routes.line_of(parks.load().network, nodes)


@on_the_park
def test_land_too_small_for_a_loop():
    assert review.one_set(review.Land(parks.load(), "west of 25.47"), ((13, 15),)) == []


@pytest.mark.connects
def test_who_may_ask(folder):
    server = review._Server(folder, 0, "127.0.0.1")
    try:
        assert server.verify_request(None, ("127.0.0.5", 1)) and not server.verify_request(None, ("10.1.2.3", 1))
        server.near = review.ipaddress.ip_network("192.168.1.23/24", strict=False)
        assert server.verify_request(None, ("192.168.1.20", 1)) and not server.verify_request(None, ("192.168.2.20", 1))
    finally:
        server.server_close()


def test_words_for_another_part_of_the_park(ask, folder):
    """A window may still show the loops of another part. Their numbers and the land have the same names there."""
    said = {"verdict": "", "comment": "", "spots": [{"x": 620_000, "y": 6_600_000, "words": "here?"}]}
    assert ask("PUT", "/remarks/land", json.dumps({**said, "area": "somewhere else"}))[0] == 409
    assert ask("PUT", "/remarks/land", json.dumps({**said, "area": LOOPS["area"]}))[0] == 200
    assert len((folder / "remarks.log").read_text().splitlines()) == 1
