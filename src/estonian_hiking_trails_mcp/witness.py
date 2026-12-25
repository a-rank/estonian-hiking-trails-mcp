"""A second source for each way: OpenStreetMap, and the gap that a way leaves in the trees.

ETAK, the official map, keeps forest rides that have grown over, and calls some roads earth that are gravel by now. So its
ways are compared with OpenStreetMap, which people correct on foot, and with the heights of the trees, scanned from the air
between 2020 and 2023. Where the limits below come from: measured on the ways west of Võsu, 2026-12-23.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely import STRtree

from . import coords, services

# What OpenStreetMap calls hard. The surface decides; without one the grade of a track, then the class of the road. An
# "unclassified" road without a surface is hard in ETAK 19 times out of 20; "service" says nothing about the surface.
HARD_SURFACES = {
    *("asphalt", "paved", "concrete", "concrete:plates", "concrete:lanes", "paving_stones", "sett", "cobblestone"),
    *("gravel", "fine_gravel", "compacted", "pebblestone", "chipseal", "metal"),
}
HARD_GRADES = {"grade1", "grade2"}
HARD_ROADS = {
    *("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street"),
    *("motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "cycleway"),
}
SAME_WAY = 10.0  # metres between the two maps; nine paths in ten are closer than 5 m
SAME_ROAD = 5.0  # for a hard road, so that a path beside it is not taken for the road
FEWEST_WAYS = 3000

SIDE = 2000  # a tile of tree heights in metres, and in pixels
COLOURS = {  # of the layer nDSM: height above the ground in metres, the middle of each class
    (255, 255, 255): 0.5,
    (128, 172, 89): 4,
    (159, 194, 89): 7.5,
    (195, 216, 89): 10,
    (234, 242, 89): 12,
    (255, 241, 89): 14,
    (255, 210, 89): 16,
    (255, 183, 89): 18.5,
    (255, 153, 89): 24,
    (255, 111, 89): 30,
}
ON, ASIDE = np.arange(-3, 4), np.r_[np.arange(-15, -7), np.arange(8, 16)]  # metres to the side of a way


def is_graded(tags: dict) -> bool:
    """A track of grade 1 or 2 with no surface: perhaps gravel. ETAK calls 59 % of the grade 2 tracks hard, and two of
    those that it calls earth are known to be earth. So where ETAK has the way too, ETAK decides."""
    return "surface" not in tags and tags.get("tracktype", "") in HARD_GRADES


def is_hard(tags: dict) -> bool:
    """Whether OpenStreetMap calls a way asphalt, gravel or another hard ground."""
    if surface := tags.get("surface"):
        return surface in HARD_SURFACES
    return is_graded(tags) or "tracktype" not in tags and tags["highway"] in HARD_ROADS


def fetch_ways(area: shapely.Geometry, had: int) -> tuple[bytes, int]:
    """All ways of OpenStreetMap in an area, and how many."""
    ring = area.buffer(400).simplify(300).exterior
    body = services.osm_ways(list(zip(*coords.lat_lon(*np.array(ring.coords).T))))
    count, fewest = len(json.loads(body)["elements"]), max(FEWEST_WAYS, int(0.8 * had))
    if count < fewest:
        raise services.ServiceError(f"OpenStreetMap: only {count} ways, expected at least {fewest}")
    return body, count


def _samples(lines: np.ndarray, step: float):
    """Points along lines: the number of the line, position, and direction as a unit vector."""
    length = shapely.length(lines)
    n = np.maximum(2, np.ceil(length / step).astype(int))
    which = np.repeat(np.arange(len(lines)), n)
    s = (np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[which] * length[which]
    at = lambda d: shapely.get_coordinates(  # noqa: E731
        shapely.line_interpolate_point(lines[which], np.clip(s + d, 0, length[which]))
    )
    along = at(3) - at(-3)
    return which, at(0), along / np.maximum(np.hypot(*along.T), 1e-6)[:, None]


PATHS = {"path": "path", "footway": "path", "bridleway": "path", "steps": "path", "track": "earth road"}  # our words


def _lines(body: bytes) -> tuple[list[dict], np.ndarray]:
    """The ways of an answer: tags, and shapes in our coordinates."""
    ways = [w for w in json.loads(body)["elements"] if len(w.get("geometry", [])) > 1]
    count = np.array([len(w["geometry"]) for w in ways])
    x, y = coords.x_y(*(np.array([p[k] for w in ways for p in w["geometry"]]) for k in ("lat", "lon")))
    return [w["tags"] for w in ways], shapely.linestrings(np.c_[x, y], indices=np.repeat(np.arange(len(ways)), count))


def soft_ways(body: bytes) -> dict[str, np.ndarray]:
    """Paths and tracks of OpenStreetMap that are neither hard nor closed to walkers, by our names for them."""
    tags, shapes = _lines(body)
    shut = {"no", "private"}
    kinds = [
        ""
        if is_hard(t) or {t.get("foot"), t.get("access") if "foot" not in t else None} & shut
        else PATHS.get(t["highway"], "")
        for t in tags
    ]
    return {kind: shapes[[k == kind for k in kinds]] for kind in ("path", "earth road")}


def bridges(body: bytes) -> np.ndarray:
    tags, shapes = _lines(body)
    return shapes[[t.get("bridge", "no") != "no" for t in tags]]


def compare(lines: np.ndarray, body: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each line the share that OpenStreetMap has too, the share where it calls the way hard by its surface or class,
    and the share where only a grade says so.

    A way counts if it runs beside the line in the same direction: one that only crosses says nothing.
    """
    tags, shapes = _lines(body)
    points, way = shapely.get_coordinates(shapes, return_index=True)
    a = np.flatnonzero(way[1:] == way[:-1])  # the last point of each way begins no segment
    begin, end = points[a], points[a + 1]
    solid = np.array([is_hard(t) for t in tags])[way[a]]
    graded = np.array([is_graded(t) for t in tags])[way[a]]
    segments = shapely.linestrings(np.stack([begin, end], axis=1))
    along = (end - begin) / np.maximum(np.hypot(*(end - begin).T), 1e-6)[:, None]

    which, spots, direction = _samples(lines, 10)
    points = shapely.points(spots)
    i, j = STRtree(segments).query(points, predicate="dwithin", distance=SAME_WAY)
    gap = shapely.distance(points[i], segments[j])
    fits = (np.abs((direction[i] * along[j]).sum(1)) > 0.87) & (~solid[j] | (gap <= SAME_ROAD))  # within 30 degrees
    i, j, gap = i[fits], j[fits], gap[fits]
    order = np.lexsort((gap, i))
    i, nearest = np.unique(i[order], return_index=True)
    total = np.bincount(which, minlength=len(lines))
    share = lambda flags: np.bincount(which[i], flags, minlength=len(lines)) / total  # noqa: E731
    j = j[order][nearest]
    return share(np.ones(len(i))), share((solid & ~graded)[j]), share(graded[j])


def corners(lines: np.ndarray) -> list[tuple[int, int]]:
    """The south-west corners of the tiles that lines and the 15 m beside them touch."""
    x0, y0, x1, y1 = shapely.total_bounds(lines)
    found = [
        (x, y)
        for x in range(int(x0 // SIDE) * SIDE, int(x1) + SIDE, SIDE)
        for y in range(int(y0 // SIDE) * SIDE, int(y1) + SIDE, SIDE)
    ]
    boxes = np.array([shapely.box(x - 20, y - 20, x + SIDE + 20, y + SIDE + 20) for x, y in found])
    return [found[k] for k in np.unique(STRtree(lines).query(boxes, predicate="intersects")[0])]


def _tile(folder: Path, corner: tuple[int, int]) -> Path:
    return folder / f"{corner[0]}_{corner[1]}.png"


def missing(folder: Path, wanted: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [c for c in wanted if not _tile(folder, c).exists()]


def fetch_tiles(folder: Path, wanted: list[tuple[int, int]], write) -> str:
    """Download the tiles that are not there yet, four at a time. Returns the first error, or ""."""

    def one(corner):
        x, y = corner
        try:
            body = services.trees((x, y, x + SIDE, y + SIDE), SIDE)
            unknown = float(np.isnan(_heights(body)).mean())
            if unknown > 0.02:
                raise services.ServiceError(
                    f"tree heights: {unknown:.0%} of a tile has colours that are not in the key"
                )
            write(_tile(folder, corner), body)
        except services.ServiceError as e:
            return str(e)
        return ""

    with ThreadPoolExecutor(4) as pool:
        return next((e for e in list(pool.map(one, missing(folder, wanted))) if e), "")


def _heights(body: bytes) -> np.ndarray:
    """Heights in metres from a picture of the layer; nan for the letters of the owner's name."""
    image = Image.open(io.BytesIO(body))
    if image.mode != "P" or image.size != (SIDE, SIDE):
        raise services.ServiceError(f"tree heights: a picture of {image.size} in mode {image.mode}")
    palette = np.array(image.getpalette("RGB")).reshape(-1, 3)
    table = np.full(256, np.nan, dtype=np.float32)
    for colour, height in COLOURS.items():
        table[: len(palette)][np.abs(palette - colour).max(1) <= 3] = height
    return table[np.asarray(image)]


def gaps(lines: np.ndarray, source: np.ndarray, folder: Path) -> np.ndarray:
    """How much lower the trees are over each line than beside it, from 0 to 1: 0 where there is no gap, and on open
    ground, where a gap can't be seen; nan where no heights are known.

    One line is short and trees are uneven, so it is averaged with up to two neighbours on each side that belong to the
    same way (`source`). Of known forest roads and of rides 59 % reach 0.2, of lines moved 40 m into the forest one in ten.
    """
    which, spots, along = _samples(lines, 3)
    offsets = np.r_[ON, ASIDE]
    seen = np.full((len(which), len(offsets)), np.nan, dtype=np.float32)

    def read(corner):
        file = _tile(folder, corner)
        return corner, _heights(file.read_bytes()) if file.exists() else None

    with ThreadPoolExecutor(4) as pool:
        for (x0, y0), heights in pool.map(read, corners(lines)):
            if heights is None:
                continue
            near = np.flatnonzero((np.abs(spots - (x0 + SIDE / 2, y0 + SIDE / 2)) <= SIDE / 2 + 16).all(1))
            x = np.floor(spots[near, :1] - along[near, 1:] * offsets - x0).astype(int)
            y = np.floor(spots[near, 1:] + along[near, :1] * offsets - y0).astype(int)
            inside = (x >= 0) & (x < SIDE) & (y >= 0) & (y < SIDE)
            k, o = np.nonzero(inside)
            seen[near[k], o] = heights[SIDE - 1 - y[inside], x[inside]]
    known = ~np.isnan(seen)
    column = lambda values: np.bincount(which, values, minlength=len(lines))  # noqa: E731
    total = np.stack([column(np.where(k, s, 0)) for s, k in zip(seen.T, known.T)], axis=1)
    count = np.stack([column(k) for k in known.T], axis=1)

    alone = _gap(total, count)
    follows = np.r_[(source[1:] == source[:-1]) & (_tips(lines, -1)[:-1] == _tips(lines, 0)[1:]).all(1), False]
    total, count = _with_neighbours(total, follows), _with_neighbours(count, follows)
    together = _gap(total, count)
    return np.where(alone < 0.05, np.minimum(alone, together), together)  # neighbours can't open what is closed


def _tips(lines: np.ndarray, end: int) -> np.ndarray:
    return shapely.get_coordinates(shapely.get_point(lines, end))


def _with_neighbours(values: np.ndarray, follows: np.ndarray) -> np.ndarray:
    """Each row with the two rows before and after it, as far as they follow each other."""
    out, one = values.copy(), np.flatnonzero(follows)
    two = one[follows[np.minimum(one + 1, len(follows) - 1)] & (one + 2 < len(follows))]
    for step, k in ((1, one), (2, two)):
        np.add.at(out, k, values[k + step]), np.add.at(out, k + step, values[k])
    return out


def _gap(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        on, aside = np.nanmin(_none(mean[:, : len(ON)]), axis=1), np.nanmean(_none(mean[:, len(ON) :]), axis=1)
        gap = np.where(aside > 5, 1 - on / aside, 0.0)  # on open ground everything is low: that shows no way
    return np.where(np.isfinite(on) & np.isfinite(aside), gap, np.nan)


def _none(values: np.ndarray) -> np.ndarray:
    """Rows without any value get inf, so that numpy has no reason to warn; they are sorted out afterwards."""
    values = values.copy()
    values[np.isnan(values).all(1)] = np.inf
    return values
