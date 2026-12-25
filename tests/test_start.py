"""The program as an agent starts it: the installed command, in a process of its own, over stdin and stdout."""

import json
import os
import subprocess
import sys
import threading
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from estonian_hiking_trails_mcp import park as parks
from estonian_hiking_trails_mcp import server

COMMAND = Path(sys.executable).with_name("estonian-hiking-trails-mcp")


@pytest.fixture
def folder(tmp_path):
    """A data folder of its own with links to the real map. An attempt to renew it was made just now, so none is begun."""
    if not (parks.DATA / "park.pickle").exists():
        pytest.skip("no local copy of the park")
    for name in ("park.pickle", "layers", "trees", "tracks.geojson"):
        if (parks.DATA / name).exists():
            (tmp_path / name).symlink_to(parks.DATA / name)
    (tmp_path / "last-attempt").touch()
    return tmp_path


def _start(folder, *words):
    return subprocess.Popen(
        [COMMAND, *words],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=os.environ | {"ESTONIAN_HIKING_TRAILS_DATA": str(folder)},
    )


def test_the_command_that_the_readme_names():
    (command,) = [e for e in entry_points(group="console_scripts") if e.name == COMMAND.name]
    assert command.load() is server.main and COMMAND.exists()


@pytest.mark.connects
def test_the_server_talks_over_stdin_and_stdout(folder):
    """Every line that it writes is an answer: one `print` left in the code would break the talk with the agent, and no test
    that calls the functions would see it."""
    park = parks.load()
    with _start(folder) as program:

        def ask(number, method, **params):
            words = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
            late = threading.Timer(120, program.kill)  # it may have to build the network first
            late.start()
            program.stdin.write(json.dumps(words) + "\n")
            program.stdin.flush()
            try:
                while line := program.stdout.readline():
                    answer = json.loads(line)  # fails for anything that is no message
                    if answer.get("id") == number:
                        return answer["result"]
            finally:
                late.cancel()
            raise AssertionError("it ended, or gave no answer for two minutes")

        try:
            me = {"name": "test", "version": "1"}
            hello = ask(1, "initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo=me)
            assert (
                hello["serverInfo"]["name"] == "estonian-hiking-trails-mcp" and "owner's rules" in hello["instructions"]
            )
            program.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
            assert len(ask(2, "tools/list")["tools"]) == 7
            data = ask(3, "tools/call", name="park_data", arguments={})
            told = json.loads(data["content"][0]["text"])
            assert told["data_date"] == park.date and len(told["closed_zones"]) == len(park.zones)
            place = ask(4, "tools/call", name="find_place", arguments={"name": "Võsu", "kind": "village"})
            assert "Võsu" in place["content"][0]["text"], "letters with dots arrive whole"
            wrong = ask(5, "tools/call", name="check_route", arguments={"route": "muike-1km-00000"})
            assert wrong["isError"] and "Use an id that" in wrong["content"][0]["text"]
        finally:
            program.stdin.close()
    assert program.wait(20) == 0, "and it ends when the agent does"


def test_it_does_not_start_a_thread_for_each_processor():
    """Every agent has a server of its own, and numpy's threads would keep a processor busy each."""
    asked = "import os, estonian_hiking_trails_mcp; print(os.environ['OPENBLAS_NUM_THREADS'])"
    clean = {name: value for name, value in os.environ.items() if name != "OPENBLAS_NUM_THREADS"}
    assert subprocess.run([sys.executable, "-c", asked], capture_output=True, text=True, env=clean).stdout == "1\n"


@pytest.mark.parametrize(
    "words, told",
    [(["--help"], "serves agents"), (["tracks"], "tracks FILE.gpx"), (["tracks", "none.gpx"], "refresh` first")],
)
def test_a_wrong_command_says_what_there_is(tmp_path, words, told):
    done = subprocess.run(
        [COMMAND, *words],
        capture_output=True,
        text=True,
        timeout=60,
        env=os.environ | {"ESTONIAN_HIKING_TRAILS_DATA": str(tmp_path)},
    )
    assert done.returncode and told in done.stderr and "Traceback" not in done.stderr
    assert not list(tmp_path.glob("tracks*"))
