"""What a route looks like to people: map pictures and GPX files."""

from __future__ import annotations

import contextlib
import datetime as dt
import functools
import math
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, box
from shapely.ops import substring

from . import checks, coords, services
from . import park as parks
from .park import Park, Place
from .routes import NoRoute, Route

BACKGROUNDS = {
    "map": ("alus", "pohi_vv"),
    "photo": ("fotokaart", "EESTIFOTO"),
    "relief": ("fotokaart", "reljeef"),
    "trees": ("fotokaart", "nDSM"),
}
CLOSE_UP = {"map": 600, "photo": 260, "relief": 220, "trees": 220}  # metres across
ROUTE, TRAIL, BAN = (214, 0, 110), (240, 130, 0), (200, 20, 20)
WHITE, BLACK, OTHER = (255, 255, 255), (0, 0, 0), (60, 60, 60)
GROUND = {  # what the route runs on: its colour, and the words for it on the map
    "path": (ROUTE, "Magenta: path"),
    "forest ride": ((0, 130, 40), "green: clearing"),
    "earth road": ((130, 75, 20), "brown: earth road"),
    "own track": ((255, 130, 190), "pink: only in your own tracks"),
    "beach": ((225, 175, 0), "yellow: beach"),
    "shore": ((15, 25, 115), "navy: along the sea shore"),
    "ditch bank": ((0, 100, 230), "blue: along a ditch"),
    "river bank": ((0, 165, 185), "turquoise: along a river"),
    "ridge": ((105, 50, 200), "violet: along a ridge"),
    "power line": ((150, 150, 0), "olive: under a power line"),
    "hard": ((70, 70, 70), "grey: asphalt or gravel"),
    "no path": (BLACK, "black dashes: no path"),
}


class _Sheet:
    """A picture of a box of the map, drawn on in map coordinates."""

    def __init__(self, background: str, area: services.Box, width: int, height: int):
        self.area = area
        service, layer = BACKGROUNDS[background]
        if (area[2] - area[0]) / width > 6.3:  # these two come back blank at more than 6.35 m a pixel
            if background == "trees":
                raise NoRoute("Tree heights are drawn up to 9 km across. Give `km` for close-ups of the route.")
            if background == "map":
                layer = "MA-ALUS"
        # The service gets a box on a coarse grid, not the exact place: a route may follow the owner's own tracks.
        step = next(s for s, m in ((100, 1000), (250, 3000), (500, 1e9)) if area[2] - area[0] < m)
        x0, y0, x1, y1 = (int(f(v / step) * step) for f, v in zip((math.floor,) * 2 + (math.ceil,) * 2, area))
        scale = width / (area[2] - area[0])
        big = services.picture(service, layer, (x0, y0, x1, y1), round((x1 - x0) * scale), round((y1 - y0) * scale))
        across, down = big.width / (x1 - x0), big.height / (y1 - y0)  # no whole pixels: each way has a scale of its own
        part = (area[0] - x0) * across, (y1 - area[3]) * down, (area[2] - x0) * across, (y1 - area[1]) * down
        self.image = big.resize((width, height), Image.Resampling.BICUBIC, box=part)
        self.draw = ImageDraw.Draw(self.image)
        self.taken: list[tuple[float, float, float, float]] = []

    def at(self, x: float, y: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self.area
        return (x - x0) / (x1 - x0) * self.image.width, (y1 - y) / (y1 - y0) * self.image.height

    def line(self, shape, color, width: int, edge: int = 0) -> None:
        for part in shapely.get_parts(shape.intersection(box(*self.area))):
            if part.geom_type == "LineString" and not part.is_empty:
                points = [self.at(*c) for c in part.coords]
                if edge:
                    self.draw.line(points, WHITE, width + 2 * edge, joint="curve")
                self.draw.line(points, color, width, joint="curve")

    def fill(self, shape, color, alpha: int) -> None:
        cover = Image.new("L", self.image.size, 0)
        brush = ImageDraw.Draw(cover)
        for part in shapely.get_parts(shape.intersection(box(*self.area))):
            if part.geom_type == "Polygon" and not part.is_empty:
                brush.polygon([self.at(*c) for c in part.exterior.coords], fill=alpha)
                for hole in part.interiors:
                    brush.polygon([self.at(*c) for c in hole.coords], fill=0)
        self.image.paste(Image.new("RGB", self.image.size, color), mask=cover)
        self.line(shape.boundary, color, 2)

    def dot(self, x: float, y: float, words: str, color, size: int = 13) -> None:
        u, v = self.at(x, y)
        self.draw.ellipse([u - size, v - size, u + size, v + size], WHITE, color, 3)
        self.draw.text((u, v), words, BLACK, _font(size + 2), anchor="mm")
        self.taken.append((u - size, v - size, u + size, v + size))

    def sign(self, x: float, y: float, words: str) -> None:
        """A blue road sign, for the car."""
        u, v = self.at(x, y)
        self.draw.rounded_rectangle([u - 16, v - 16, u + 16, v + 16], 5, (0, 70, 170), WHITE, 3)
        self.draw.text((u, v), words, WHITE, _font(20), anchor="mm")
        self.taken.append((u - 16, v - 16, u + 16, v + 16))

    def label(self, x: float, y: float, words: str, size: int = 13) -> None:
        """A name beside a small dot, where it covers no other name; else only the dot."""
        u, v = self.at(x, y)
        self.draw.ellipse([u - 4, v - 4, u + 4, v + 4], (0, 90, 200), WHITE)
        wide = self.draw.textlength(words, _font(size))
        for left, top in (
            (u + 8, v - size / 2),
            (u - 8 - wide, v - size / 2),
            (u - wide / 2, v + 8),
            (u - wide / 2, v - 10 - size),
        ):
            spot = (left, top, left + wide, top + size)
            if (
                0 <= left
                and spot[2] <= self.image.width
                and 0 <= top
                and spot[3] <= self.image.height
                and not any(spot[0] < t[2] and t[0] < spot[2] and spot[1] < t[3] and t[1] < spot[3] for t in self.taken)
            ):
                self.taken.append(spot)
                self.draw.text((left, top), words, (0, 40, 120), _font(size), stroke_width=3, stroke_fill=WHITE)
                return


@functools.cache
def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        with contextlib.suppress(OSError):
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size)  # has no Estonian letters


def _with_foot(picture: Image.Image, *texts: str) -> Image.Image:
    """The picture with a strip below that says what its colours mean and where the map is from, in as many lines as that takes. On the map
    itself it would cover the south end of a long route."""
    fits, lines = lambda words: _font(14).getlength(words) <= picture.width - 20, []  # noqa: E731
    for text in texts:
        items, line = re.split(r"(?<=[,.]) ", text), ""
        # A line ends with a whole item, or in a narrow picture with a whole word.
        for item in items if all(map(fits, items)) else text.split():
            if line and not fits(f"{line} {item}"):
                lines.append(line)
                line = ""
            line = f"{line} {item}".strip()
        lines.append(line)
    out = Image.new("RGB", (picture.width, picture.height + 20 * len(lines) + 10), WHITE)
    out.paste(picture)
    for k, line in enumerate(lines, 1):
        ImageDraw.Draw(out).text((10, picture.height + 20 * k), line, BLACK, _font(14), anchor="ls")
    return out


def _credit(background: str) -> str:
    what = {"map": "Põhikaart", "photo": "Ortofoto", "relief": "Reljeefvarjutus", "trees": "Puude kõrgus"}[background]
    key = "White: under 2 m, green: 2 to 9 m, yellow to red: forest. " if background == "trees" else ""
    return f"{key}{what}: Maa- ja Ruumiamet {dt.date.today():%d.%m.%Y}"


def _zones(sheet: _Sheet, park: Park, day: dt.date | None, alpha: int = 80) -> None:
    for zone in park.zones:
        if zone.closed_on(day) and zone.shape.intersects(box(*sheet.area)):
            sheet.fill(zone.shape, BAN, alpha)


def marked(park: Park, area) -> np.ndarray:
    """The marked trails in an area, piece by piece."""
    net, i = park.network, park.network.index.query(area, predicate="intersects")
    return net.lines[i[(net.marked[i] > 0.5) & ~net.own[i] & (net.way[i] != parks.WAY_NAMES.index("forest ride"))]]


def _marked(sheet: _Sheet, park: Park, width: int = 3) -> None:
    sheet.line(shapely.multilinestrings(marked(park, box(*sheet.area))), TRAIL, width)


def _labels(sheet: _Sheet, some: list[Place]) -> None:
    done: list[Place] = []
    for p in some:
        if p.kind == "bus stop":  # the stops for the two directions have one name
            if any(p.name == q.name and math.hypot(p.x - q.x, p.y - q.y) < 300 for q in done):
                continue
            done.append(p)
        sheet.label(p.x, p.y, f"{p.name} [bus]" if p.kind == "bus stop" else p.name)


def draw_route(park: Park, route: Route, background: str, day: dt.date | None) -> Image.Image:
    """The whole route, coloured by what it runs on, with a number at each km. Closed zones red, marked trails orange."""
    walks = [LineString(route.access["points"])] if route.access else []
    x0, y0, x1, y1 = shapely.total_bounds([route.line, *walks, *([Point(route.car)] if route.car else [])])
    pad = max(300, (1200 - max(x1 - x0, y1 - y0)) / 2)
    area = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    scale = 1500 / max(area[2] - area[0], area[3] - area[1])
    sheet = _Sheet(background, area, *(round(scale * (area[k + 2] - area[k])) for k in (0, 1)))
    _zones(sheet, park, day)
    _marked(sheet, park)
    for walk in walks:
        sheet.line(walk, ROUTE, 2, edge=1)
    sheet.line(route.line, ROUTE, 5, edge=2)
    ways = checks.drawn(park, route.line)
    for a, b, way in checks._stretches(ways, route.line):
        part = substring(route.line, a * 1000, b * 1000)
        color = GROUND.get(way, (OTHER,))[0]
        sheet.line(part, WHITE if way in parks.WILD else color, 5)
        if way in parks.WILD:  # dashes: no way is mapped there
            for at in np.arange(0, part.length, 16 / scale):
                sheet.line(substring(part, at, at + 10 / scale), color, 5)
    step = 1 if route.line.length < 12_000 else 2
    for km in range(step, int(route.line.length / 1000) + 1, step):
        sheet.dot(*route.line.interpolate(km * 1000).coords[0], str(km), ROUTE)
    if not route.car or walks:
        sheet.dot(*route.line.coords[0], "S", (0, 120, 0), 16)
    if route.car:
        sheet.sign(*route.car, "P")
    near = [
        p
        for p in park.places
        if p.kind in ("sight", "camp site", "bus stop") and Point(p.x, p.y).distance(route.line) <= 80
    ]
    _labels(sheet, sorted(near, key=lambda p: (p.kind == "bus stop", p.what == "ancient stone graves")))
    return _with_foot(
        sheet.image,
        f"{route.name}, {route.line.length / 1000:.1f} km. "
        + ", ".join(f"{words} {ways.count(way) / len(ways):.0%}" for way, (_, words) in GROUND.items() if way in ways)
        + (". P: the car" if route.car else ""),
        f"Red: closed zone. Orange: marked trail. From maps, not tried out. {_credit(background)}",
    )


def draw_spots(park: Park, route: Route, background: str, km: list[float], day: dt.date | None) -> Image.Image:
    """Close-ups along the route, three in a row. The route is drawn as dots, so that the ground stays visible. Closed zones
    are red here too, and marked trails a thin orange line."""
    size, across, long = 500, CLOSE_UP[background], route.line.length
    if off := [f"{v:g}" for v in km if not 0 <= v * 1000 <= long + 5]:  # the check rounds to 10 m
        raise NoRoute(f"Km {', '.join(off)} is not on the route, which is {long / 1000:.1f} km long.")

    def one(at: float) -> Image.Image:
        middle = min(at * 1000, long)
        p = route.line.interpolate(middle)
        area = (p.x - across / 2, p.y - across / 2, p.x + across / 2, p.y + across / 2)
        sheet = _Sheet(background, area, size, size)
        _zones(sheet, park, day, 45)
        _marked(sheet, park, 1)
        for metres in np.arange(max(0, middle - across), min(long, middle + across), across / 11):
            u, v = sheet.at(*route.line.interpolate(metres).coords[0])
            sheet.draw.ellipse([u - 3, v - 3, u + 3, v + 3], ROUTE)
        sheet.draw.text(
            (8, 8),
            f"km {round(middle / 1000, 2):g}, {across} m across",
            (255, 235, 0),
            _font(20),
            stroke_width=3,
            stroke_fill=BLACK,
        )
        return sheet.image

    with ThreadPoolExecutor(3) as pool:
        tiles = list(pool.map(one, km))
    columns = min(3, len(tiles))
    out = Image.new("RGB", (columns * size, math.ceil(len(tiles) / columns) * size), WHITE)
    for i, tile in enumerate(tiles):
        out.paste(tile, (i % columns * size, i // columns * size))
    return _with_foot(out, _credit(background))


def draw_place(park: Park, place: Place, background: str, width_km: float, day: dt.date | None) -> Image.Image:
    """The land around a place, with a grid of coordinates, so that points for a route can be read from the picture."""
    half = width_km * 500
    sheet = _Sheet(background, (place.x - half, place.y - half, place.x + half, place.y + half), 1400, 1400)
    _zones(sheet, park, day)
    _marked(sheet, park)
    south, west = coords.lat_lon(sheet.area[0], sheet.area[1])
    north, east = coords.lat_lon(sheet.area[2], sheet.area[3])
    step = next(s for s in (0.002, 0.005, 0.01, 0.02, 0.05) if (north - south) / s <= 7)
    for low, high, size, is_lat in ((south, north, step, True), (west, east, 2 * step, False)):
        for k in range(math.ceil(low / size), int(high / size) + 1):
            value = k * size
            ends = [(value, west - 1), (value, east + 1)] if is_lat else [(south - 1, value), (north + 1, value)]
            x, y = coords.x_y(*np.linspace(*ends, 200).T)
            line = LineString(np.c_[x, y]).intersection(box(*sheet.area))
            sheet.line(line, (90, 90, 90), 1)
            # At its left or upper end: a meridian is not upright, on a map of 4 km its two ends lie 120 m apart.
            tip = 0 if is_lat else -1
            u, v = sheet.at(*line.coords[tip]) if line.geom_type == "LineString" and not line.is_empty else (-99, -99)
            if not 35 < (v if is_lat else u) < 1365:
                continue
            words = f"{value:.3f}"
            sheet.draw.text(
                (5, v) if is_lat else (u, 5),
                words,
                BLACK,
                _font(17),
                anchor="lm" if is_lat else "mt",
                stroke_width=3,
                stroke_fill=WHITE,
            )
    wanted = {"bus stop": 0, "car park": 1, "camp site": 2, "sight": 3}
    inside = [p for p in park.places if p.kind in wanted and box(*sheet.area).contains(Point(p.x, p.y))]
    _labels(sheet, sorted(inside, key=lambda p: (wanted[p.kind], p.what == "ancient stone graves"))[:60])
    return _with_foot(
        sheet.image,
        f"{width_km:g} km across, grid in latitude and longitude. Red: closed zone. Orange: marked trail. "
        + _credit(background),
    )


def _spots(line: LineString, facts: dict, day: str, where: str) -> list[tuple[str, str, str]]:
    """What a check found along a line, as points for a phone: the place, a name, and the words."""
    at = lambda km: coords.text(*line.interpolate(float(km) * 1000).coords[0])  # noqa: E731
    out = []
    for z in facts["closed_zones_on_the_route"]:
        that_day = {True: f", also on {day}", False: f", but not on {day}", None: ""}[z.get("closed_that_day")]
        words = f"{z['zone']}: closed {z['closed']}{that_day}"
        out += [(at(km), f"Closed zone{where}", words) for km in z["from_km"]]
    roads = facts["major_asphalt_roads_crossed"]
    for note in [*(roads if roads != "none" else []), *facts["look_at_on_site"]]:
        note = re.sub(r"in your own track of [\d-]+|in a track of yours that has no date", "walked before", note)
        if m := re.search(r"\((\d+\.\d+,\d+\.\d+)\)", note):
            out.append((m[1], f"Look here{where}", note.split(" (")[0]))
        elif m := re.match(r"km (\d[^:]*): (.*)", note):  # it may name several places: each gets its point
            out += [(at(re.match(r"[\d.]+", v)[0]), f"Look here{where}", f"km {v}: {m[2]}") for v in m[1].split(", ")]
        elif m := re.match(r"km (\d+(?:\.\d+)?)", note):
            out.append((at(m[1]), f"Look here{where}", note))
    return out


def gpx(route: Route, facts: dict) -> str:
    """The route as GPX 1.1: the track with heights, and points for sights, camp sites, closed zones and what to look at. The
    file may be passed on, so it does not tell when the owner walked where."""
    line = route.line.simplify(1.0)
    x, y = np.array(line.coords).T
    lat, lon = coords.lat_lon(x, y)
    heights = parks.heights(x, y)
    about = {"version": "1.1", "creator": "estonian-hiking-trails-mcp", "xmlns": "http://www.topografix.com/GPX/1/1"}
    root = ET.Element("gpx", about)

    def add(parent, tag, words=None, **attributes):
        e = ET.SubElement(parent, tag, attributes)
        e.text = words
        return e

    about = (
        f"{facts['km']} km. Put together from maps, not tried out as a whole. Date checked: {facts['date']}. "
        + (f"Closed zones: {'; '.join(zones)}. " if (zones := checks.zones_in_words(facts)) != "none" else "")
        + f"Data: Maa- ja Ruumiamet, Keskkonnaagentuur, RMK, © OpenStreetMap contributors, {facts['data_date']}."
    )
    meta = add(root, "metadata")
    add(meta, "name", route.name), add(meta, "desc", about)
    add(meta, "time", dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    spots = [(s["at"], s["name"], s["what"]) for s in facts["sights"] + facts["camp_sites_within_500_m"]]
    spots += _spots(route.line, facts, facts["date"], "")
    if way := route.access:
        spots += _spots(
            LineString(way["points"]), facts["the_way_to_the_start"], facts["date"], ", on the way to the start"
        )
    for at, name, words in spots:
        point = add(root, "wpt", lat=at.split(",")[0], lon=at.split(",")[1])
        add(point, "name", name), add(point, "desc", words)
    if route.car:
        la, lo = coords.lat_lon(*route.car)
        point = add(root, "wpt", lat=f"{la:.6f}", lon=f"{lo:.6f}")
        add(point, "name", "Car"), add(point, "desc", facts["parking"]), add(point, "sym", "Parking Area")
    track = add(root, "trk")
    add(track, "name", route.name), add(track, "desc", about)
    segment = add(track, "trkseg")
    for la, lo, z in zip(lat, lon, heights):
        add(add(segment, "trkpt", lat=f"{la:.6f}", lon=f"{lo:.6f}"), "ele", f"{z:.1f}")
    if way:  # a track of its own: it is not part of the route and may lead along a road
        track = add(root, "trk")
        add(track, "name", f"{checks.TO_START}{way['place']}")
        segment = add(track, "trkseg")
        for la, lo in zip(*coords.lat_lon(*np.array(way["points"]).T)):
            add(segment, "trkpt", lat=f"{la:.6f}", lon=f"{lo:.6f}")
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
