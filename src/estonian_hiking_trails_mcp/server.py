"""The MCP server: seven tools for agents that plan hikes in Lahemaa."""

import contextlib
import datetime as dt
import functools
import io
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from . import checks, coords, output, places, review, routes, services
from . import park as parks
from .park import HOME, NotReady
from .routes import NoRoute, Route

INSTRUCTIONS = """\
Plans new hiking routes in Lahemaa National Park, Estonia, on a local copy of the official map data.

The owner's rules:
1. Paths and earth roads first, then forest clearings ("forest ride", siht) and ridges: at least half of a route. The rest is \
on beaches, the sea shore, river and ditch banks, and short links ("no path"). Past houses only on a road or path, never \
behind them. Asphalt or gravel only for that, 300 m at most. No fields.
2. A loop never crosses its own path or a major asphalt road (numbered state road), is no rectangle, and makes no detours. \
Gravel roads may be crossed. Under 5 km is short.
3. Closed zones are not left out: the user decides. Always name them, with the season and the km.
4. Parking only matters if the user asks for it. Then the car stands on an asphalt or gravel road.
search_routes keeps to them; after plot_route see ground, km_off_forest_ways, crosses_itself, major_asphalt_roads_crossed.

Steps: search_routes finds new routes in a part of the park (`area`) or near a place (`near`). plot_route goes through \
points you choose; draw_map of a place shows the land to choose them from. Then check_route, and draw_map to look at the \
route. With `km`, draw_map shows close-ups of the spots in look_at_on_site: in "relief" a real path is a thin line, in \
"trees" an open clearing is a white or green one. export_gpx makes the file for a phone.

km_unconfirmed is the length on ways that only one map shows, with no gap in the trees to confirm them. Over half of these \
may be gone. Tell the user where they are.

Always tell the user where the route starts, that it comes from maps and is not tried out, what to look at on site, and \
which parts are closed and when.

Rules the tools can't check: private land may be walked unless it is fenced or marked, but not through yards. Camping and \
fires only at prepared, marked places. A group over 10 needs the consent of Keskkonnaamet in a special management zone \
(sihtkaitsevöönd). Bus times are not in this data."""

mcp = MCPServer("estonian-hiking-trails-mcp", instructions=INSTRUCTIONS, log_level="WARNING")

Where = Annotated[str, Field(description='A place name from find_place, or "lat,lon" such as "59.55283,25.97713"')]
Day = Annotated[
    str,
    Field(
        description="Date of the hike, YYYY-MM-DD, if the user named one, not today's. The answer then says which closed "
        "zones on the route are closed on that day; without it you get their seasons"
    ),
]
Parking = "The car always stands on an asphalt or gravel road, and no car park is needed. "
RouteId = Annotated[str, Field(description="Id from search_routes or plot_route, such as muike-16km-3fa2b")]


def tool(title: str, writes: bool = False, asks: bool = False):
    """A tool whose expected failures reach the agent as text; the SDK hides the text of all others. `writes`: it saves files
    for the user, or changes the map data (a route that is only kept to be asked for again does not count). `asks`: it may
    send a request to an outside service."""

    def register(work):
        @functools.wraps(work)
        def safe(*args, **kwargs):
            try:
                return work(*args, **kwargs)
            except (NoRoute, NotReady, services.ServiceError) as e:
                raise ToolError(str(e)) from e

        mcp.tool(
            title=title,
            structured_output=False,
            annotations=ToolAnnotations(
                read_only_hint=not writes, destructive_hint=False, idempotent_hint=True, open_world_hint=asks
            ),
        )(safe)
        return work

    return register


def _day(text: str) -> dt.date | None:
    if not text.strip():
        return None
    try:
        return dt.date.fromisoformat(text.strip())
    except ValueError:
        raise NoRoute(f"The date {text!r} is not of the form YYYY-MM-DD.") from None


def _place(p, **more) -> dict:
    return {
        "name": p.name,
        "kind": p.kind,
        "what": p.what,
        "at": coords.text(p.x, p.y),
        **({"village": p.village} if p.village else {}),
        **more,
    }


@tool("Find a place", asks=True)
def find_place(
    name: Annotated[
        str, Field(description="Part of a name; accents don't matter. Leave empty to list what is near a point")
    ] = "",
    near: Annotated[str, Field(description='Only places around this one: a name or "lat,lon"')] = "",
    kind: Literal[("any", *places.KINDS)] = "any",
    within_km: Annotated[float, Field(gt=0, le=20, description="With `near`: how far to look")] = 2,
    limit: Annotated[int, Field(ge=1, le=50)] = 10,
) -> dict:
    """Find bus stops, car parks, sights, camp sites, villages, bogs, capes, lakes and more in Lahemaa, by name or
    around a point. Use it first, to get the exact name or coordinates for the other tools. A name that the map does
    not know is looked up in the national address search."""
    park = parks.load()
    if near:
        here = places.locate(park, near)
        some = (
            places.find(park, name, kind, 10_000) if name else None
        )  # may be addresses, which are no places of the park
        found = [
            _place(p, metres_away=gap) for gap, p in places.around(park, here, kind, within_km * 1000, limit, some)
        ]
    elif name:
        found = [_place(p) for p in places.find(park, name, kind, limit)]
    elif kind != "any":
        found = [_place(p) for p in sorted(park.places, key=lambda p: p.name) if p.kind == kind][:limit]
    else:
        raise NoRoute("Give a name, a point in `near`, or a kind.")
    return (
        {"places": found}
        if found
        else {
            "places": [],
            "hint": "Nothing found. Try a shorter part of the name, another kind, or a larger within_km.",
        }
    )


@tool("Search for new routes", asks=True)
def search_routes(
    min_km: Annotated[
        float, Field(ge=2, le=40, description="5 if the user gives no length: they find shorter loops too short")
    ],
    max_km: Annotated[float, Field(ge=3, le=45, description="10 if the user gives no length")],
    area: Annotated[
        str,
        Field(
            description='The part of Lahemaa in which the whole route stays: a county or municipality ("Harjumaa", "Kuusalu '
            'vald"), limits ("west of Võsu", "west of 25.9, north of Loksa"), both, or "between Kotka and Nõmmeveski". '
            "Empty: everywhere"
        ),
    ] = "",
    near: Annotated[
        str, Field(description='A place that the route should pass or come close to: a name or "lat,lon"')
    ] = "",
    parking: Annotated[
        str,
        Field(
            description="Only if the user asks where to leave the car, or names a place for it; else leave it empty. "
            + Parking
            + 'A place name: a good spot near it. "lat,lon": exactly there. "any": the tool picks the spots'
        ),
    ] = "",
    start: Annotated[
        str,
        Field(description='Only if the user names a start: a bus stop or another place, or "any" for any bus stop'),
    ] = "",
    end: Annotated[str, Field(description="With `start`: where to end, for a route from A to B. Empty: a loop")] = "",
    date: Day = "",
    avoid_closed_zones: Annotated[
        bool, Field(description="Only if the user wants no closed zones; else they are shown and the user decides")
    ] = False,
    min_paths: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="Smallest share on paths, earth roads, forest clearings and ridges together. The rest is on "
            "beaches, the sea shore, the banks of rivers and ditches, and short links",
        ),
    ] = 0.5,
    mapped_ways_only: Annotated[
        bool,
        Field(
            description='Leave it out, unless the user says that they do not want to leave the paths ("no bushwhacking"). '
            "By default a route may also follow ridges, river and ditch banks, the sea shore and the strips under power "
            "lines, and lead straight on for up to 300 m, as the owner likes; the check names each such stretch. True forbids "
            "all of these, so never set it for a walk along a river, a ridge or the sea"
        ),
    ] = False,
    max_marked: Annotated[
        float,
        Field(
            ge=0, le=1, description="Largest share on trails that are already marked (RMK and others); lower is newer"
        ),
    ] = 0.25,
    max_unconfirmed: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="Largest share on ways that only one map shows. More than half of these may not be there any more, "
            "so tell the user if you raise it",
        ),
    ] = 0.25,
    max_other_km: Annotated[
        float,
        Field(
            ge=0,
            le=20,
            description="Leave it out, unless the user says that more asphalt or gravel road is fine: the owner wants only "
            "what leads past a house or over a bridge, up to 300 m at a time and a tenth of a loop, and that is allowed "
            "anyway. Km allowed on such ground",
        ),
    ] = 0,
    count: Annotated[int, Field(ge=1, le=8)] = 4,
) -> dict:
    """Find new hiking loops of a wanted length that never cross their own path or a major asphalt road: mostly on paths,
    earth forest roads, forest clearings and ridges, past sights, off the marked trails, round, without detours, and not in the
    shape of a rectangle. For each piece of such a loop the other ways there were compared, and none makes it better by the rules.
    Call this when the user wants a route and has not named the points on the way. The answer has the best routes, which
    overlap by less than half and come from several places if they can, the closed zones on them, and why others were
    dropped. If none fits, change the length, the place or the area, or relax the limit that dropped the most; never
    max_other_km on your own."""
    if min_km > max_km:
        raise NoRoute("min_km is larger than max_km.")
    if start.strip() and parking.strip():
        raise NoRoute("Give `parking` for a hike by car or `start` for one without a car, not both.")
    if end.strip() and not start.strip():
        raise NoRoute("Give `start` too, or leave out `end`.")
    if routes.plain(end.strip()) == routes.plain(start.strip()):
        end = ""  # back to the start: a loop
    park, day = parks.load(), _day(date)
    last, part = places.locate(park, end) if end else None, places.part(park, area)
    here = places.locate(park, near) if near.strip() else None
    car = bool(parking.strip())
    begin = places.starts(park, start) if start.strip() else places.parking(park, parking)
    if last and len(begin) == 1 and np.hypot(last.x - begin[0].x, last.y - begin[0].y) < 50:
        last = None  # the same spot in other words: a loop
    if car and not begin and here:  # a spot near there, not there exactly
        begin = [replace(p, kind="name") for p in places.parking(park, near)]

    def look(low: float, high: float):
        return routes.search(
            park,
            day,
            begin,
            last,
            low,
            high,
            max_marked,
            max_other_km,
            count,
            part,
            car=car,
            max_doubt=max_unconfirmed,
            min_soft=min_paths,
            wild=not mapped_ways_only,
            near=here,
            avoid_closed=avoid_closed_zones,
        )

    found, tried = look(min_km, max_km)
    out = {
        "routes": [checks.summary(checks.check(park, r, day)) for r in found],
        "tried": tried,
        **({"area": str(part)} if part else {}),
        "data_date": park.date,
    }
    if not found:
        out["hint"] = "Nothing fits. Change the length, start elsewhere, or relax the limit that dropped the most."
    if not begin and not here and min_km > 2.5:
        apart = lambda r, others: all(r.line.distance(o.line) > 500 for o in others)  # noqa: E731
        spots: list[Route] = []
        for r in found:
            spots += [r] if apart(r, spots) else []
        if len(spots) < count:
            with contextlib.suppress(NoRoute):
                out["shorter_loops_in_other_places"] = [
                    f"{r.id}: {r.name}, {r.line.length / 1000:.1f} km"
                    + (
                        ""
                        if (zones := checks.zones_in_words(checks.check(park, r, day))) == "none"
                        else f". {'; '.join(zones)}"
                    )
                    for r in look(2, min_km)[0]
                    if apart(r, found)
                ]
    return out


@tool("Plot a route through points", asks=True)
def plot_route(
    points: Annotated[
        list[Where],
        Field(
            min_length=1,
            max_length=30,
            description="Points in walking order. With `parking` only those on the way; else at least two, and for a loop "
            "repeat the start at the end",
        ),
    ],
    parking: Annotated[
        str,
        Field(
            description="Only if the user asks for it: where to leave the car; the route then begins and ends there. "
            + Parking
            + 'A name or "lat,lon": the nearest such road is taken'
        ),
    ] = "",
    date: Day = "",
    name: Annotated[str, Field(description="Your name for the route")] = "",
    mapped_ways_only: Annotated[
        bool, Field(description="Only if the user wants no bushwhacking, as in search_routes")
    ] = False,
) -> dict:
    """Plot the best way on mapped roads and paths through points that you choose, in order. Call this when you or the
    user know where the route should go, or to change a route: add a point that pulls it to another way. It keeps to
    paths, earth roads and forest clearings, in this order, off its own path and out of yards where it can; closed zones
    on it are named. Where only other ground connects the points it takes the least of it. If km_off_forest_ways is not 0
    or crosses_itself is not "no", move the points or change their order; check_route says where the trouble is."""
    park, day = parks.load(), _day(date)
    stops, car = [places.locate(park, p) for p in points], places.parking(park, parking)
    if parking.strip() and not car:
        raise NoRoute("Name the place for the car, or leave `parking` empty.")
    route, gaps = routes.plot(park, stops, name=name.strip(), car=car[0] if car else None, wild=not mapped_ways_only)
    out = checks.summary(checks.check(park, route, day))
    far = [f"{p.name}: {gap:.0f} m" for p, gap in zip(stops, gaps) if gap > 60]
    if far:
        out["points_off_the_route"] = far
    return out


def _route(park, text: str):
    return checks.from_gpx(text) if text.lower().endswith(".gpx") else routes.read(text.strip())


@tool("Check a route")
def check_route(
    route: Annotated[str, Field(description="Route id, or the path of a GPX file made elsewhere")],
    date: Day = "",
) -> dict:
    """Check a route for a date before you recommend it: closed zones, the ground, every stretch off the forest ways,
    climb, land owners, yards, fields, streams with no bridge, wetlands, sights and camp sites, and a list of what to look at
    on site; the way from a stop or the car to its start has the same check of its own. Also checks a GPX file from
    elsewhere. Give the user the lists and what is not in the data."""
    park = parks.load()
    return checks.check(park, _route(park, route), _day(date))


@tool("Draw a map", writes=True, asks=True)
def draw_map(
    subject: Annotated[
        str,
        Field(
            description='A route id to see the route, or a place (name or "lat,lon") to see '
            "the land around it with a coordinate grid"
        ),
    ],
    background: Annotated[
        Literal["map", "photo", "relief", "trees"],
        Field(
            description="map: official base map. photo: aerial photo. relief: laser scan of the ground, shows paths "
            "and ditches under trees. trees: their height, shows open rides"
        ),
    ] = "map",
    km: Annotated[
        list[float],
        Field(max_length=9, description="With a route id: close-ups at these km instead of the whole route"),
    ] = [],
    width_km: Annotated[float, Field(ge=0.3, le=12, description="With a place: width of the map")] = 4,
    date: Day = "",
) -> list:
    """See a route or an area as a picture. Closed zones are red, marked trails orange. The route has km numbers, and a
    colour for each kind of ground: magenta on paths, green on clearings, brown on earth roads, black dashes where there is
    no path; the foot of the map names the others. Use it to choose points for plot_route, to look at a finished route, and to check doubtful spots in the
    relief. The picture is also saved as a file for the user."""
    park, day = parks.load(), _day(date)
    if re.fullmatch(r"[a-z0-9-]+-\d+km-[0-9a-f]{5}", subject.strip()):
        route = routes.read(subject.strip())
        picture = (
            output.draw_spots(park, route, background, km, day)
            if km
            else output.draw_route(park, route, background, day)
        )
        stem = f"{route.id}-{background}" + ("-" + "-".join(f"{v:g}" for v in km) if km else "")
    else:
        place = places.locate(park, subject)
        picture = output.draw_place(park, place, background, width_km, day)
        stem = f"{routes.plain(place.name).replace(' ', '-').replace(',', '-')}-{width_km:g}km-{background}"
    data = io.BytesIO()
    picture.save(data, "JPEG", quality=85)
    file = HOME / "routes" / f"{re.sub(r'[^a-z0-9.-]+', '-', stem)}.jpg"
    parks._write(file, data.getvalue())
    return [Image(data=data.getvalue(), format="jpeg"), f"Saved as {file}"]


@tool("Export GPX", writes=True)
def export_gpx(
    route: RouteId,
    date: Day = "",
    folder: Annotated[str, Field(description="Folder for the file; empty for the project's routes folder")] = "",
) -> str:
    """Save a route as a GPX file for a phone or GPS: the track with heights, the sights, and the spots to look at."""
    park = parks.load()
    r = routes.read(route.strip())
    where = Path(folder).expanduser() if folder else HOME / "routes"
    if not where.is_absolute() or folder and not where.is_dir():
        raise NoRoute(f"There is no folder {where}. Give the full path of an existing folder.")
    file = where / f"{r.id}.gpx"
    parks._write(file, output.gpx(r, checks.check(park, r, _day(date))).encode(), private=False)
    return f"Saved as {file}"


@tool("About the map data", writes=True, asks=True)
def park_data(
    refresh: Annotated[
        bool, Field(description="Download everything again in the background; takes a few minutes")
    ] = False,
) -> dict:
    """How old the map data is, where it comes from, all closed zones with their seasons, and the rules of the park.
    The data renews itself when it is a week old, so refresh only if the user asks."""
    news = {}
    if refresh:
        begun = parks.renew(everything=True)
        news = {
            "refresh": ("Started" if begun else "Already running") + "; takes a few minutes. Until then the tools use "
            "the old copy. Call this tool again for the result."
        }
    park = parks.load()
    net = park.network
    length, way = net.length, net.way
    mapped = net.good & ~np.isin(way, [parks.WAY_NAMES.index(w) for w in parks.WILD])
    # A track that only OpenStreetMap has is trusted in a search, but nothing else confirms it.
    single = net.alone & (net.walked == "") & (net.marked < 0.5)
    single_gap = single & (net.gap >= 0.2)
    old = {k: v for k, v in park.dates.items() if v != max(park.dates.values())}
    return news | {
        "data_date": park.date,
        "older_layers": old,
        "last_error": parks.last_error(),
        "compared_with": {
            "OpenStreetMap": park.dates.get(
                "osm", "not yet: its server is often busy, the next attempt comes by itself"
            ),
            "tree heights": "scans of 2020 to 2023" if park.complete else "not complete yet",
        },
        "km_of_forest_ways": {
            name: round(float(length[mapped & some].sum()) / 1000)
            for name, some in (
                ("on two maps, on a marked trail or walked by the owner", (net.sure == 2) & ~single),
                ("on one map, and a gap in the trees", (net.sure == 1) | (net.sure == 2) & single_gap),
                ("tracks that only OpenStreetMap has", (net.sure == 2) & single & ~single_gap),
                ("on one map only, and perhaps not there any more", net.sure == 0),
            )
        },
        "closed_zones": [f"{z.name}: {z.season}" for z in park.zones],
        "km_of_ways": {w: round(float(length[way == i].sum()) / 1000) for i, w in enumerate(parks.WAY_NAMES)},
        "rules": [
            "Esku and Remnispea reserves are closed all year; in the other zones being off the roads is banned in the "
            "season given (protection rules of Lahemaa, § 11 and § 16). The tools show them, and the user decides.",
            "Camping and fires only in yards or at prepared, marked places, else with the consent of Keskkonnaamet "
            "(§ 6). In a special management zone the same goes for events of over 10 people (§ 14).",
            "Private land may be walked unless it is fenced or marked, but not yards; a private road through a yard "
            "counts as closed (General Part of the Environmental Code Act, § 32 and § 33).",
            "Cars may drive on roads only (protection rules of Lahemaa, § 6). On private land a car needs the owner's "
            "permission, which is not presumed (General Part of the Environmental Code Act, § 32).",
        ],
        "rules_read_on": "2026-12-22",
        "rules_at": ["https://www.riigiteataja.ee/akt/105072023083", "https://www.riigiteataja.ee/akt/109072026021"],
        "sources": "Maa- ja Ruumiamet (ETAK, cadastre, place names, points of interest, heights, maps), "
        "Keskkonnaagentuur (EELIS), RMK, Muinsuskaitseamet; open data, name the source and date. © OpenStreetMap "
        "contributors, Open Database License",
        "not_in_data": checks.NOT_IN_DATA,
    }


def main() -> None:
    """`estonian-hiking-trails-mcp` serves agents over stdin and stdout. With `refresh` it downloads what is over a
    week old, with `refresh --all` everything. With `tracks FILE.gpx ...` it takes in your own GPS tracks, in place of
    those it had: where you have walked is a way. They stay in the data folder on this computer. With `review "west of
    Võsu"` it searches all loops there that do not repeat each other, and shows them in the browser, where you say what you
    think of each; `review` alone opens the same page again."""
    if sys.argv[1:2] == ["refresh"]:
        try:
            failed = parks.refresh(everything="--all" in sys.argv, say=lambda text: print(text, flush=True))
        except (NotReady, services.ServiceError) as e:
            sys.exit(str(e))
        sys.exit(f"{len(failed)} layers failed and keep their old copy." if failed else 0)
    if sys.argv[1:2] == ["tracks"] and len(sys.argv) > 2:
        try:
            days, km = parks.take_tracks([Path(f).expanduser() for f in sys.argv[2:]])
        except (NotReady, OSError, ValueError, SyntaxError) as e:  # a SyntaxError is what a file that is not XML gives
            sys.exit(f"{type(e).__name__}: {e}")
        print(f"{km:.1f} km on {days} days in and up to 1 km around the park. They are now part of the network.")
        return
    if sys.argv[1:2] == ["review"]:
        try:
            return review.main(sys.argv[2:])
        except (NoRoute, NotReady, services.ServiceError) as e:
            sys.exit(str(e))
    if len(sys.argv) > 1:
        sys.exit(main.__doc__)
    mcp.run()
