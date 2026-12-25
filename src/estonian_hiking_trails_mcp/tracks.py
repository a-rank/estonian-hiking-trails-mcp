"""The user's own GPS tracks. What they have walked is a way, whatever the maps say. The tracks stay in the data folder."""

from __future__ import annotations

import datetime as dt
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString
from shapely.ops import substring

from . import coords

STRIDE = 12.0  # metres between the points that are kept: less is the noise of the receiver
FASTEST = 2.5  # metres a second: above it one drives or rides
BESIDE = 20.0  # metres between a track and the way it was walked on, as the map has it
STEP = 10.0
PAUSE = 600  # seconds without a point after which one may have gone on by other means
NIGHT = 4 * 3600  # seconds without a point after which it is another walk, wherever it goes on
LEAP = (
    30  # metres between two points that nobody walks in the time between them: the receiver was wrong before or after
)
HERE = ZoneInfo("Europe/Tallinn")  # a walk belongs to the day on which it began here
UNDATED = "undated"  # walked, but the file does not say when


def read(path: Path) -> list[tuple[str, LineString]]:
    """The walked parts of a GPX file, each with the day on which it began. Drives, gaps in the signal and the scribble that a
    receiver makes while one rests are left out. A file with a fault gives a ValueError that does not repeat what stands
    there: it is the owner's."""
    out = []
    local = lambda e: e.tag.rsplit("}", 1)[-1]  # noqa: E731
    try:
        root = ET.fromstring(path.read_bytes())
    except (ET.ParseError, LookupError, ValueError):  # a LookupError is an unknown encoding
        raise ValueError(f"{path.name} is no GPX file that can be read") from None
    for number, part in enumerate((e for e in root.iter() if local(e) == "trkseg"), 1):
        points, times = [], []
        for p in (e for e in part if local(e) == "trkpt"):
            when = next((c.text for c in p if local(c) == "time"), None)
            try:
                lat, lon = float(p.get("lat")), float(p.get("lon"))
                if not (abs(lat) <= 90 and abs(lon) <= 180):  # nan is neither
                    raise ValueError
                times.append(dt.datetime.fromisoformat(when.strip()).timestamp() if when else np.nan)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"{path.name}, track part {number}, point {len(points) + 1}: no coordinates, or a time that can't be read"
                ) from None
            points.append((lat, lon))
        xy = np.c_[coords.x_y(*np.array(points).T)] if points else np.empty((0, 2))
        if len(xy) > 1 and np.isfinite(xy).all():  # else it is on the other side of the earth
            out += _walked(xy, np.array(times))
    return out


def _walked(xy: np.ndarray, times: np.ndarray) -> list[tuple[str, LineString]]:
    """What was walked of one recording. It is taken apart first where the receiver or its clock leaps, so that no line is
    drawn over ground where nobody was."""
    metres, seconds = np.hypot(*np.diff(xy, axis=0).T), np.diff(times)
    still = (seconds <= 0) | (metres > 4 * FASTEST * np.maximum(seconds, 1))  # false without times
    cuts = (metres > 150) | (seconds > PAUSE) & (metres > 50) | (seconds > NIGHT) | still & (metres > LEAP)
    cuts = np.flatnonzero(cuts) + 1
    return [walk for some, when in zip(np.split(xy, cuts), np.split(times, cuts)) for walk in _on_foot(some, when)]


def _on_foot(xy: np.ndarray, times: np.ndarray) -> list[tuple[str, LineString]]:
    keep = [0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - xy[keep[-1]])) >= STRIDE:
            keep.append(i)
    if len(keep) < 2:
        return []
    xy, times = xy[keep], times[keep]
    metres, seconds = np.hypot(*np.diff(xy, axis=0).T), np.diff(times)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.nan_to_num(metres / seconds, nan=0.0)  # without times it is taken for a walk
    speed[seconds <= 0] = 99.0  # a clock that stands still or runs back does not show that one was on foot
    around = np.lib.stride_tricks.sliding_window_view(np.pad(speed, 3, mode="edge"), 7)
    usual = np.median(around, axis=-1)  # of seven steps: the receiver jumps now and then, also on foot
    cuts = np.flatnonzero((metres > 150) | (usual > FASTEST)) + 1
    out = []
    for some, when in zip(np.split(xy, cuts), np.split(times, cuts)):
        points = _without_scribble(some)
        if len(points) > 1 and (line := LineString(points)).length >= 100:
            when = when[~np.isnan(when)]
            day = dt.datetime.fromtimestamp(when[0], HERE).date().isoformat() if len(when) else ""
            out.append((day, line.simplify(4)))
    return out


def _without_scribble(points: np.ndarray) -> np.ndarray:
    """Where it is back at the same spot after less than 150 m, what lies between is cut out."""
    out, i = [], 0
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    while i < len(points):
        out.append(points[i])
        ahead = points[i + 1 : np.searchsorted(at, at[i] + 150)]
        back = np.flatnonzero(np.hypot(*(ahead - points[i]).T) < STRIDE)
        i += int(back[-1]) + 2 if len(back) else 1
    return np.array(out)


def _within(line: LineString, area) -> list[LineString]:
    """The parts of a walk inside an area, cut right at its edge. (An intersection would cut it wherever it crosses itself,
    too.)"""
    if not area.intersects(line):
        return []
    if area.covers(line):
        return [line]
    return [substring(line, at, at + metres) for _, at, metres in coords.passes(line, np.array([area]))]


def collect(files: list[Path], area) -> tuple[bytes, tuple[int, float]]:
    """The walks in and around the park, as the content of the file that `load` reads; and how many days of walking they are,
    and the km. Files without any such walk are a ValueError, so that they replace nothing."""
    shapely.prepare(area)
    walks = [
        (date, part) for f in files for date, line in read(f) for part in _within(line, area) if part.length >= 100
    ]
    if not walks:
        raise ValueError(
            "These files have no recorded walk of 100 m or more in or around the park (a planned route is none), so the "
            "tracks that were taken in before stay as they are."
        )
    found = [
        {
            "type": "Feature",
            "properties": {"date": date},
            "geometry": {
                "type": "LineString",
                "coordinates": [[round(o, 6), round(a, 6)] for a, o in zip(*coords.lat_lon(*np.array(w.coords).T))],
            },
        }
        for date, w in walks
    ]
    content = json.dumps({"type": "FeatureCollection", "features": found}).encode()
    return content, (len({date for date, _ in walks}), sum(w.length for _, w in walks) / 1000)


def load(file: Path) -> tuple[list[str], np.ndarray]:
    """The dates and lines that were stored; none if there are none."""
    found = json.loads(file.read_text())["features"] if file.exists() else []
    lines = [LineString(np.c_[coords.x_y(*np.array(f["geometry"]["coordinates"]).T[::-1])]) for f in found]
    return [f["properties"]["date"] for f in found], np.array(lines, dtype=object)


def _points(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """About every 10 m of each line, evenly from end to end, so that a line and its reverse have the same points: the number
    of the line, the metres along it, and the direction there."""
    long = shapely.length(lines)
    count = np.maximum(1, np.round(long / STEP).astype(int))
    which = np.repeat(np.arange(len(lines)), count)
    at = (np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count) + 0.5) * (long / count)[which]
    return which, at, _direction(lines, which, at, 12)


def _direction(lines: np.ndarray, which: np.ndarray, at: np.ndarray, reach: float) -> np.ndarray:
    ends = [
        shapely.get_coordinates(
            shapely.line_interpolate_point(lines[which], np.clip(at + d, 0, shapely.length(lines[which])))
        )
        for d in (-reach, reach)
    ]
    along = ends[1] - ends[0]
    return along / np.maximum(np.hypot(*along.T), 1e-6)[:, None]


def alongside(lines: np.ndarray, others: np.ndarray, within: float) -> tuple[np.ndarray, ...]:
    """The points of the lines, and which of the others run beside each in the same direction: number of the line and metres
    along it for each point; then for each pair the number of the point and of the other line, nearest first.

    Every piece of another line that is near is looked at, not only the nearest: a walk may cross a way first and follow it
    later. Where the other line has ended before, it runs beside nothing."""
    which, at, along = _points(lines)
    spots = shapely.line_interpolate_point(lines[which], at)
    points, line = shapely.get_coordinates(others, return_index=True)
    a = np.flatnonzero((line[1:] == line[:-1]) & (points[1:] != points[:-1]).any(1))  # where a piece begins
    pieces, line = shapely.linestrings(np.stack([points[a], points[a + 1]], axis=1)), line[a]
    size = shapely.length(pieces)
    before = np.cumsum(size) - size
    first = np.r_[True, line[1:] != line[:-1]]
    before -= np.maximum.accumulate(np.where(first, before, 0)) if len(a) else 0  # metres along its own line
    i, k = STRtree(pieces).query(spots, predicate="dwithin", distance=within)
    j, there = line[k], before[k] + shapely.line_locate_point(pieces[k], spots[i])
    direction = _direction(others, j, there, 8)
    gap = shapely.get_coordinates(spots[i]) - shapely.get_coordinates(shapely.line_interpolate_point(others[j], there))
    tip = (there < 0.1) | (there > shapely.length(others[j]) - 0.1)
    same = np.abs((along[i] * direction).sum(1)) > 0.82  # within 35 degrees
    same &= ~tip | (np.abs((gap * direction).sum(1)) <= STEP / 2)  # beside it, not beyond its end
    i, j, gap = i[same], j[same], np.hypot(*gap[same].T)
    order = np.lexsort((gap, i))
    return which, at, i[order], j[order]


def follow(lines: np.ndarray, others: np.ndarray, within: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point of the lines the nearest of the others that runs in the same direction, or -1."""
    which, at, i, j = alongside(lines, others, within)
    i, first = np.unique(i, return_index=True)
    out = np.full(len(which), -1)
    out[i] = j[first]
    return which, at, out


def unmapped(line: LineString, ways: np.ndarray) -> list[LineString]:
    """The parts of a track of 60 m or more that follow no known way. A way that is only crossed does not break them."""
    _, at, on = follow(np.array([line], dtype=object), ways, BESIDE)
    off, half = on < 0, line.length / len(on) / 2
    for i, j in _runs(~off):
        if j - i < 4 and i > 0 and j < len(off):
            off[i:j] = True
    return [
        substring(line, max(at[i] - half, 0), min(at[j - 1] + half, line.length)) for i, j in _runs(off) if j - i >= 6
    ]


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def dates(ways: np.ndarray, days: list[str], tracks: np.ndarray) -> np.ndarray:
    """For each way the last day on which it was walked, or "": the walks of that one day follow at least 60 % of it. A walk
    without a date counts as `UNDATED`, and only where there is no dated one."""
    out = np.full(len(ways), "", dtype="U10")
    if not len(tracks):
        return out
    near = np.unique(STRtree(ways).query(tracks, predicate="dwithin", distance=BESIDE)[1])
    which, _, i, j = alongside(ways[near], tracks, BESIDE)
    calendar = sorted(set(days))  # "" comes first
    number = {day: k for k, day in enumerate(calendar)}
    once = np.unique(np.c_[i, np.array([number[day] for day in days])[j]], axis=0)  # each point once for each day
    share = np.zeros((len(near), len(calendar)))
    np.add.at(share, (which[once[:, 0]], once[:, 1]), 1)
    share /= np.bincount(which, minlength=len(near))[:, None]
    enough = share >= 0.6
    last = len(calendar) - 1 - np.argmax(enough[:, ::-1], axis=1)
    out[near] = np.where(enough.any(1), np.array([day or UNDATED for day in calendar])[last], "")
    return out
