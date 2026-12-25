"""Estonian map coordinates (EPSG:3301: x easting, y northing) and latitude, longitude; and measuring along a line."""

from __future__ import annotations

import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import LineString

_lock = threading.Lock()  # a Transformer must not be used by two threads at once
_out = Transformer.from_crs(3301, 4326, always_xy=True)
_in = Transformer.from_crs(4326, 3301, always_xy=True)


def lat_lon(x, y):
    with _lock:
        lon, lat = _out.transform(x, y)
    return lat, lon


def x_y(lat, lon):
    with _lock:
        return _in.transform(lon, lat)


@dataclass(frozen=True)
class Bounds:
    """The part of the map between two parallels and two meridians, and inside a county or municipality if one is given."""

    south: float = -90.0
    west: float = -180.0
    north: float = 90.0
    east: float = 180.0
    unit: str = ""
    shape: shapely.Geometry | None = field(default=None, repr=False)

    def holds(self, x, y):
        lat, lon = lat_lon(x, y)
        inside = (self.south <= lat) & (lat <= self.north) & (self.west <= lon) & (lon <= self.east)
        return inside if self.shape is None else inside & shapely.contains_xy(self.shape, x, y)

    def __str__(self) -> str:
        limits = {"north of": self.south, "south of": self.north, "east of": self.west, "west of": self.east}
        said = [f"{side} {value:.4f}" for side, value in limits.items() if abs(value) < 90]
        return ", ".join([f"in {self.unit}"] * bool(self.unit) + said)


def text(x: float, y: float) -> str:
    """The form that every tool takes and gives: "59.55283,25.97713"."""
    lat, lon = lat_lon(x, y)
    return f"{lat:.5f},{lon:.5f}"


def parse(words: str) -> tuple[float, float] | None:
    """x, y from "lat,lon"; None if the words are not two numbers."""
    m = re.fullmatch(
        r"(?:.*\bat)?\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*", words
    )  # also "Käsmu at 59.6,25.9"
    if not m:
        return None
    lat, lon = float(m[1]), float(m[2])
    if 20 < lat < 30 and 57 < lon < 61:  # the other way round
        lat, lon = lon, lat
    x, y = x_y(lat, lon)
    return (float(x), float(y)) if np.isfinite(x) and np.isfinite(y) else None


def gpx(file: Path, kinds=("trk", "rte")) -> list[tuple[str, list[list[tuple]]]]:
    """The tracks and routes of a GPX file: the name of each, and of each of its parts the points: latitude, longitude, and when, as they
    are written there. An unknown encoding or no XML gives a ValueError that does not repeat what stands there."""
    local, out = lambda e: e.tag.rsplit("}", 1)[-1], []  # noqa: E731
    text = lambda e, tag: next((c.text for c in e if local(c) == tag and c.text), "").strip()  # noqa: E731
    try:
        root = ET.fromstring(file.read_bytes())
    except (ET.ParseError, LookupError, ValueError):
        raise ValueError(f"{file.name} is no GPX file that can be read") from None
    for one in (e for e in root if local(e) in kinds):  # not what a program has put into its `extensions`
        parts = [e for e in one if local(e) == "trkseg"] if local(one) == "trk" else [one]
        points = [[p for p in part if local(p) in ("trkpt", "rtept")] for part in parts]
        out.append(
            (text(one, "name"), [[(p.get("lat"), p.get("lon"), text(p, "time")) for p in some] for some in points])
        )
    return out


def legs(line: LineString) -> tuple[np.ndarray, np.ndarray]:
    """The straight pieces of a line in walking order, and at how many metres each begins. What is measured on them counts
    each time that one passes; an intersection with the whole line would count a stretch walked twice only once."""
    xy = shapely.get_coordinates(line)
    xy = xy[np.r_[True, (np.diff(xy, axis=0) != 0).any(1)]]
    pieces = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    return pieces, np.cumsum(shapely.length(pieces)) - shapely.length(pieces)


def along(line: LineString, metres: np.ndarray) -> np.ndarray:
    """The points at so many metres along a line. For a long line and many points this takes a hundredth of the time that shapely does."""
    points = np.array(line.coords)[:, :2]
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    return np.stack([np.interp(metres, at, v) for v in points.T], axis=1)


def evenly(lines: np.ndarray, step: float, least: int = 1, up=np.ceil) -> tuple[np.ndarray, np.ndarray]:
    """Points along many lines, evenly from end to end, about `step` metres apart and at least so many on each: the number of the line and
    the metres along it. So a line and its reverse have the same points."""
    long = shapely.length(lines)
    count = np.maximum(least, up(long / step).astype(int))
    which = np.repeat(np.arange(len(lines)), count)
    return which, (np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count) + 0.5) * (long / count)[which]


def heading(lines: np.ndarray, at: np.ndarray, reach: float) -> np.ndarray:
    """The direction of each line at so many metres, as a unit vector, measured from `reach` metres before to as many after."""
    long = shapely.length(lines)
    a, b = (
        shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(at + d, 0, long)))
        for d in (-reach, reach)
    )
    return (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-6)[:, None]


def tips(lines: np.ndarray) -> np.ndarray:
    """Where the lines begin and end: of line k the points 2 k and 2 k + 1."""
    return shapely.get_coordinates(shapely.get_point(np.repeat(lines, 2), np.tile([0, -1], len(lines))))


def nearest(i: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of pairs, given by their first part i and a gap: each i once, and which of its pairs has the smallest gap."""
    order = np.lexsort((gap, i))
    i, first = np.unique(i[order], return_index=True)
    return i, order[first]


def passes(line: LineString, shapes: np.ndarray, index: STRtree | None = None) -> list[tuple[int, float, float]]:
    """Where a line runs through areas, in walking order and as often as it does: the number of the area, the metres from the
    start, and the metres inside."""
    pieces, at = legs(line)
    i, j = (index or STRtree(shapes)).query(pieces, predicate="intersects")
    parts, which = shapely.get_parts(shapely.intersection(pieces[i], shapes[j]), return_index=True)
    inside = shapely.length(parts) > 0
    parts, i, j = parts[inside], i[which[inside]], j[which[inside]]
    ends = [shapely.line_locate_point(pieces[i], shapely.get_point(parts, k)) for k in (0, -1)]
    begin, metres = at[i] + np.minimum(*ends), shapely.length(parts)
    out: list[list] = []
    for k in np.lexsort((begin, j)):
        if out and out[-1][0] == j[k] and begin[k] - sum(out[-1][1:]) < 1:
            out[-1][2] = float(begin[k] + metres[k] - out[-1][1])
        else:
            out.append([int(j[k]), float(begin[k]), float(metres[k])])
    return [tuple(v) for v in sorted(out, key=lambda v: v[1])]
