"""Finds places by name, or around a point."""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import replace

import shapely
from shapely.geometry import Point

from . import coords, services
from .park import Park, Place, units
from .routes import NoRoute, plain

KINDS = (
    "bus stop",
    "car park",
    "village",
    "sight",
    "camp site",
    "marked trail",
    "swimming",
    "harbour",
    "water",
    "name",
    "food",
    "lodging",
)  # where names are equal, the first kind wins: a route can start at a stop


def _rank(words: str, p: Place) -> int | None:
    """How well a place fits, 0 is best; None if it does not."""
    name, aka = plain(p.name), [plain(a.strip()) for a in p.aka.replace(";", ",").split(",") if a.strip()]
    if name == words:
        return 0
    if words in aka:
        return 1
    if name.startswith(words + " "):
        return 2
    everything = f" {name} {' '.join(aka)} {plain(p.village)} {plain(p.what)}"
    if all(f" {w}" in everything for w in words.split()):
        return 3 if any(f" {w}" in f" {name}" for w in words.split()) else 4
    return 5 if words in name else None


def find(park: Park, words: str, kind: str = "any", limit: int = 10) -> list[Place]:
    """Places whose name fits, best first. If none does, similar names, then street addresses."""
    asked, words = words.strip(), plain(words.strip())
    some = [p for p in park.places if kind in ("any", p.kind)]
    ranked = [(r, KINDS.index(p.kind), len(p.name), p.name, p) for p in some if (r := _rank(words, p)) is not None]
    if ranked:
        return [v[-1] for v in sorted(ranked, key=lambda v: v[:4])[:limit]]
    close = difflib.get_close_matches(words, {plain(p.name) for p in some}, n=limit, cutoff=0.8)
    if close:
        return [p for name in close for p in some if plain(p.name) == name][:limit]
    if kind != "any":
        return []
    try:
        return addresses(park, asked)[:limit]
    except services.ServiceError as e:
        raise NoRoute(f"The map knows no place called {asked!r}, and the address search failed: {e}") from e


def addresses(park: Park, words: str) -> list[Place]:
    """Street addresses and farms from the national address search, those in the park only."""
    return [
        Place(name, "address", "address", x, y)
        for name, x, y in services.addresses(words, 50)  # it knows all of Estonia, and has no filter for a place
        if park.covered.contains(Point(x, y))
    ]


def around(
    park: Park, here: Place, kind: str = "any", metres: float = 2000, limit: int = 10, some: list[Place] | None = None
) -> list[tuple[int, Place]]:
    """Places near a point, of all or of `some`: (metres away, place), nearest first."""
    some = park.places if some is None else some
    gaps = [(round(math.hypot(p.x - here.x, p.y - here.y)), p) for p in some if kind in ("any", p.kind)]
    return sorted((g for g in gaps if g[0] <= metres), key=lambda v: v[0])[:limit]


def locate(park: Park, words: str) -> Place:
    """The one place that is meant: "lat,lon" or a name."""
    if spot := coords.parse(words):
        return Place(words.strip(), "point", "point", *spot)
    found = find(park, words, limit=30)
    if not found:
        raise NoRoute(f'No place called {words!r} in Lahemaa. Use find_place, or give coordinates as "lat,lon".')
    best = found[0]
    if best.kind == "address":
        return best
    rank = _rank(plain(words.strip()), best)
    if rank is None:  # only the spelling is similar
        raise NoRoute(f"No place called {words!r}. Similar names: {_choices(found)}")
    rivals = [
        p for p in found if _rank(plain(words.strip()), p) == rank and math.hypot(p.x - best.x, p.y - best.y) > 1500
    ]
    if rivals:
        raise NoRoute(
            f"{words!r} can mean several places. Give the coordinates of the right one: " + _choices([best, *rivals])
        )
    return best


def parking(park: Park, words: str) -> list[Place]:
    """The place where the car is to stand, or near which; none if it may stand anywhere."""
    words = words.strip()
    if plain(words) in ("", "any"):
        return []
    named = [p for p in park.places if p.kind == "car park" and plain(p.name) == plain(words)]
    return named[:1] or [locate(park, words)]


def _unit(words: str) -> tuple[str, shapely.Geometry] | None:
    """The county or municipality that people mean by Harjumaa, Harju county, Kuusalu vald or Kuusalu municipality."""
    asked = re.sub(r"^(the|in|only in)\s+|\s+(side|part)( of .+)?$", "", plain(words.strip(" ,;")))
    for name, shape in units().items():
        short, kind = plain(name).rsplit(" ", 1)
        others = {"maakond": ("maa", " county", ""), "vald": (" parish", " municipality"), "linn": (" town", " city")}
        if asked in {plain(name), *(short + end for end in others.get(kind, ()))}:
            return name, shape
    return None


def part(park: Park, words: str) -> coords.Bounds | None:
    """The part of the park that is meant by "Harjumaa", "west of Võsu", or both and more: "Harjumaa, north of Loksa".
    "Between Kotka and Nõmmeveski" is a circle that reaches a little beyond both."""
    if not words.strip():
        return None
    if two := re.fullmatch(
        r"\W*(?:the )?(?:area |land |forest )?between (.+?) and (.+?)\W*", words, flags=re.IGNORECASE
    ):
        a, b = (locate(park, w) for w in two.groups())
        half = max(1500.0, 0.7 * math.hypot(a.x - b.x, a.y - b.y))
        middle = Point((a.x + b.x) / 2, (a.y + b.y) / 2)
        return coords.Bounds(unit=f"the land between {a.name} and {b.name}", shape=middle.buffer(half))
    before, *limits = re.split(
        r"[,;]?\s*(?:\band\s+)?\b(north|south|east|west) of\s+", words.strip(), flags=re.IGNORECASE
    )
    unit = _unit(before) if before.strip() else None
    if before.strip() and not unit:
        raise NoRoute(
            f"Can't read the area {words!r}. It can be {', '.join(sorted(units())) or 'a county'}, limits like 'west of "
            "Võsu', both: 'Harjumaa, north of Loksa', or 'between Kotka and Nõmmeveski'. For loops near a place use `near`."
        )
    out = coords.Bounds(unit=unit[0], shape=unit[1]) if unit else coords.Bounds()
    for side, name in zip(limits[::2], limits[1::2]):
        side, number = side.lower(), re.fullmatch(r"(\d\d(?:\.\d+)?)\s*°?\s*[NE]?", name.strip(), flags=re.IGNORECASE)
        if number:
            lat = lon = float(number[1])
            if not (57 < lat < 61 if side in ("north", "south") else 20 < lon < 30):
                raise NoRoute(f"{side} of {name}: Lahemaa lies between 59.4 and 59.8 north, 25.4 and 26.3 east.")
        else:
            p = locate(park, name)
            lat, lon = coords.lat_lon(p.x, p.y)
        limit = {"north": {"south": lat}, "south": {"north": lat}, "east": {"west": lon}, "west": {"east": lon}}
        out = replace(out, **limit[side])
    return out


def _choices(some: list[Place]) -> str:
    return "; ".join(
        f"{p.name} ({p.what}{', ' + p.village if p.village else ''}) at {coords.text(p.x, p.y)}" for p in some[:6]
    )


def starts(park: Park, words: str) -> list[Place]:
    """Where a hike without a car can begin: the stops of that name, else those at the place, else the place itself.

    One name often covers several: Viru raba is a pair of stops on the highway and a car park at the bog, 2 km away.
    "any" means all bus stops in the park.
    """
    arrive = [p for p in park.places if p.kind in ("bus stop", "car park")]
    if plain(words.strip()) == "any":
        return [p for p in arrive if p.kind == "bus stop" and park.outline.contains(Point(p.x, p.y))]
    named = [p for p in arrive if plain(p.name) == plain(words.strip())]
    if named and max(math.hypot(p.x - named[0].x, p.y - named[0].y) for p in named) < 5000:
        return named
    place = locate(park, words)
    if place.kind in ("point", "address"):
        return [place]
    area = place.area or Point(place.x, place.y)
    return [p for p in arrive if area.distance(Point(p.x, p.y)) <= 500] or [place]
