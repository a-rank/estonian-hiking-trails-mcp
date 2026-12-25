"""What holds for every test: it asks nobody outside this computer; it has a data folder of its own, of links to the downloaded map and
copies of what the owner said, so that nothing of theirs can change; and what it learns about the park comes from the code of today."""

import contextlib
import fcntl
import functools
import hashlib
import ipaddress
import pickle
import shutil
import socket
from pathlib import Path

import pytest

from estonian_hiking_trails_mcp import park as parks
from estonian_hiking_trails_mcp import routes, server

OWN = parks.DATA  # the folder with the downloaded map, the owner's tracks and what they said of the loops
NETWORK = ("park", "land", "witness", "tracks", "coords", "services")  # the files that the network of ways is made by
_now = {"live": False, "asked": []}


# ------------------------------------------------------------------------------------------------ nobody else is asked


def _is_here(host) -> bool:
    host = host.decode() if isinstance(host, bytes) else host
    if host in (None, "", "localhost"):
        return True
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(str(host).partition("%")[0]).is_loopback
    return False


def _shut(work, host_of):
    """A function of `socket` that goes no further than this computer, unless the test is marked `live`."""

    @functools.wraps(work)
    def careful(*args, **more):
        host = host_of(*args, **more)
        if not _now["live"] and not _is_here(host):
            _now["asked"].append(str(host))
            raise OSError(f"a test asked {host}")
        return work(*args, **more)

    return careful


def _address(line, *args):
    return args[-1][0] if line.family in (socket.AF_INET, socket.AF_INET6) else None


# At once, not in a fixture: a file with tests may ask somebody while it is read.
for _name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
    setattr(socket, _name, _shut(getattr(socket, _name), lambda host, *_, **__: host))
for _name in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, _name, _shut(getattr(socket.socket, _name), _address))
DEAD_END = dict.fromkeys(("http_proxy", "https_proxy"), "http://127.0.0.1:9") | {"no_proxy": "127.0.0.1,localhost"}


def _may_connect() -> bool:
    """Whether programs on this computer may talk to each other here. In the sandbox of an agent they may not, and what
    waits there for an answer waits for ever."""
    try:
        socket.create_server(("127.0.0.1", 0)).close()
    except PermissionError:
        return False
    return True


# ------------------------------------------------------------------------------------------------ which tests are run


def pytest_addoption(parser):
    parser.addoption("--quick", action="store_true", help="leave out the tests that are marked slow")


def pytest_collection_modifyitems(config, items):
    if not _may_connect():
        shut = pytest.mark.skip(reason="no program may talk to another one here, as in the sandbox of an agent")
        for item in items:
            if "connects" in item.keywords or {"ask", "page"} & set(item.fixturenames):  # the server of the page
                item.add_marker(shut)
    if config.getoption("quick"):
        slow = [item for item in items if "slow" in item.keywords]
        config.hook.pytest_deselected(items=slow)
        items[:] = [item for item in items if "slow" not in item.keywords]


def pytest_terminal_summary(terminalreporter, config):
    if config.getoption("quick"):
        terminalreporter.write_line("Without the slow tests. Before a change is taken in: uv run pytest")


# ------------------------------------------------------------------------------------------------ the park, and the owner's folder


def _todays_park(folder: Path) -> parks.Park:
    """The park as the code of today builds it from the owner's layers, not as earlier code left it in `park.pickle`: a fault in the
    code that makes the network would else show weeks later, when the map is renewed. Building takes half a minute or more, so
    the park is kept in `folder` until the code or a layer changes."""
    code = [Path(parks.__file__).with_name(f"{name}.py") for name in NETWORK]
    data = [f for some in ("layers/*", "trees/*", "tracks.geojson", "review/*/links.geojson") for f in OWN.glob(some)]
    seen = [f.read_bytes() for f in (*code, parks.OWNER) if f.exists()]
    facts = [
        (f.name, f.stat()) for f in sorted(data)
    ]  # ctime too: a file can be given the time and size of another one
    seen += [f"{name} {s.st_size} {s.st_mtime_ns} {s.st_ctime_ns}".encode() for name, s in facts]
    file = folder / f"park-{hashlib.sha256(b' '.join(seen)).hexdigest()[:16]}.pickle"
    with open(folder / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # of several runs at once only one builds
        if not file.exists():
            park = parks.build()
            for old in folder.glob("park-*.pickle"):
                old.unlink()
            parks._write(file, pickle.dumps(park, protocol=pickle.HIGHEST_PROTOCOL))
        return pickle.loads(file.read_bytes())


def _links(there: Path) -> None:
    """A data folder like the owner's. What is large is a link there: the program never writes into a file that is there, but puts a new
    one in its place, and that is then in place of the link."""
    for name in ("layers", "trees", "routes"):
        (there / name).mkdir()
    for file in (*OWN.glob("layers/*"), *OWN.glob("trees/*"), OWN / "park.pickle", OWN / "tracks.geojson"):
        if file.exists():
            (there / file.relative_to(OWN)).symlink_to(file.resolve())
    for name in ("review", "verdicts"):  # the log of the remarks does grow in its place
        if (OWN / name).exists():
            shutil.copytree(OWN / name, there / name)


@pytest.fixture(scope="session", autouse=True)
def _own_world(request, tmp_path_factory):
    """Without this, a test run would depend on the map services and on the day: the map is renewed when it is a week old, so from
    then on every run would begin with a download into the owner's folder."""
    there, renew, saved = tmp_path_factory.mktemp("data"), parks.renew, parks._saved
    _links(there)
    kept = getattr(request.config, "cache", None)
    folder = kept.mkdir("park") if kept else tmp_path_factory.mktemp("park")

    def todays(file):
        return (parks.FORMAT, _todays_park(folder)) if file == there / "park.pickle" else saved(file)

    with pytest.MonkeyPatch.context() as m:
        for module in (parks, routes):
            m.setattr(module, "DATA", there)
        m.setattr(server, "HOME", there)
        m.setattr(parks, "renew", lambda *a, **k: parks.DATA != there and renew(*a, **k))
        m.setattr(parks, "_saved", todays)
        for name, value in DEAD_END.items():  # for programs that a test starts
            m.setenv(name, value)
        yield
    shutil.rmtree(there, ignore_errors=True)  # no copies of the owner's words are left lying about


def _theirs() -> dict[Path, tuple[int, int]]:
    """The words and walks of the owner: when each file was written, and its size."""
    files = [OWN / "tracks.geojson", *OWN.glob("review/*/*"), *OWN.glob("verdicts/*")]
    return {f: (s.st_mtime_ns, s.st_size) for f in files if f.exists() for s in [f.stat()]}


@pytest.fixture(autouse=True)
def _nothing_of_the_owner_changes(request, monkeypatch, _own_world):
    _now.update(live="live" in request.keywords, asked=[])
    if _now["live"]:
        for name in DEAD_END:
            monkeypatch.delenv(name)
    before, logs = _theirs(), {f: f.read_bytes() for f in OWN.glob("review/*/remarks.log")}
    yield
    assert not _now["asked"], f"this test asked {_now['asked']}: it needs a stand-in, or the mark `live`"
    after = _theirs()
    at_the_page = [f.parent for f, was in logs.items() if after.get(f, (0, 0))[1] > len(was)]  # the owner, meanwhile
    changed = [f for f, was in before.items() if after.get(f) != was]
    changed = [f for f in changed if not (f.name.startswith("remarks.") and f.parent in at_the_page)]
    assert not changed, f"this test changed {changed}"
    assert all(f.read_bytes().startswith(was) for f, was in logs.items()), "words of the owner are gone"
