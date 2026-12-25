# estonian-hiking-trails-mcp

An [MCP](https://modelcontextprotocol.io/) server with which AI agents plan new hiking routes in Lahemaa National Park, Estonia. It
works on a local copy of the open map data of Maa- ja Ruumiamet, Keskkonnaagentuur, RMK and Muinsuskaitseamet, compared with
OpenStreetMap.

**Every route is put together from maps.** Nobody has tried it out as a whole. Fences, private-road signs, fallen trees and wet ground are not
in the data, so look at a new route on site before you share it.

## Set up

It needs [uv](https://docs.astral.sh/uv/) and about 250 MB of disk for the map. It is made and tested on Linux.

```
git clone https://github.com/a-rank/estonian-hiking-trails-mcp.git
cd estonian-hiking-trails-mcp
uv sync
uv run estonian-hiking-trails-mcp refresh     # downloads the park: usable after about a minute, complete after two or three
```

Then add the server to the settings of your MCP client, with the folder that you cloned it into:

```json
{
  "mcpServers": {
    "estonian-hiking-trails-mcp": {
      "command": "/path/to/estonian-hiking-trails-mcp/.venv/bin/estonian-hiking-trails-mcp",
      "args": []
    }
  }
}
```

Then ask, for example: "Find 5 hiking loops on the Harjumaa side of Lahemaa", or "a 6 to 9 km loop between Kotka and Nõmmeveski".

### Your own GPS tracks

```
uv run estonian-hiking-trails-mcp tracks walks.gpx     # an export from your GPS app; several files are fine
```

Where you have walked is a way from then on, also where no map has one ("own track"), and the check names the date of that walk.
Drives, breaks in the signal, leaps of the receiver and rests are left out, and so is everything more than 1 km outside the park. Each
import replaces the one before, so give all files again. If anything goes wrong, or a file has a fault, it is named and the walks that
were there stay.

- An own track costs a little more than an earth road, and does not count towards the half on paths, earth roads, clearings and
  ridges. Ground that you have walked takes points off a route, so new ground comes first.
- The last metres from a walk to the next mapped way count as ground without a path: nobody walked them.
- A walk shows that one gets over a river only right where it crosses that river. It opens neither a field nor a closed zone.
- The tracks stay on this computer: in `data/tracks.geojson`, in the network made from them (`data/park.pickle`) and in saved routes that
  follow them. These files are for you alone. An exported GPX file does not tell when you walked where. For a picture the map service
  gets a box on a coarse grid, not the exact place.

## Look at all loops and say what you think of them

```
uv run estonian-hiking-trails-mcp review "west of Võsu"     # or "Harjumaa", "north of Loksa", "between Kotka and Nõmmeveski"
uv run estonian-hiking-trails-mcp review                     # the same page again; add --again to search anew
uv run estonian-hiking-trails-mcp review --wlan              # and for a phone on the same Wi-Fi
```

The first time it searches the loops there, which takes 10 to 15 minutes for a region of that size, with a quarter of the processor at most, and then shows them on a page in the
browser, at <http://127.0.0.1:8807/>. There is a list, the map (also photo, relief and trees), and for each loop what the check says. Give each a
verdict and a comment, and click on the map to say something about a spot, also where no loop runs.

- **Loops do not repeat each other:** of two loops, at most 20 % of the shorter one is on the way of the other,
  and at least half of each loop is on no other at all, so that none is put together from pieces of its neighbours. Crossings do not
  count. The page tells which loops share a way. The limits are `SHARED` and `OWN` in `review.py`.
- Small rings of ways grow to loops of each length, and others come from points all over the land. Each is made as good as it gets, and
  those are taken that are worth most together: good ones, for as many km as possible. Then it goes on beside these and chooses anew,
  until nothing gets better.
- **There are two sets**, 5 to 13 km and 13 to 15 km, and a switch between them (`SETS`). On the same ground two or three short loops are
  worth more than a long one, so in one set no long one would be left. A long loop may run where short ones do; the page tells which, and
  what you said of them.
- **Every word is saved as you type**, in `data/review/<area>/`: `remarks.log` has every version and is only ever added to,
  `remarks.json` has the last ones for an agent to read ("read my comments on the loops"). If the program is stopped meanwhile, the page
  says so, keeps your words in the browser, also those of several windows, and saves them when it runs again. The page can be open on
  the laptop and on a phone at once: within a few seconds each shows what was said on the other.
- **`--again` works in what you said** (`mend.py`). A loop that you called good stays as it is. Only what the rules no longer allow is led
  another way, and what `wishes.json` in that folder says: for the id of a loop `through`, places with the way that you showed; `away`, what
  you did not like there; `begin`, where it could start; and `longer`. An agent writes this file from your comments. A good loop of
  which less than half would be left goes, with a word on it. One with a maybe is mended too, and is taken if it is among the best and a third
  of it is left. One with a no goes, and nothing that is nearly the same comes back. A mended loop keeps the verdict of the one that it was
  until you say another. The page shows what a mended loop was, and which of your wishes it meets.
- A loop keeps its number for ever, also when it is mended, and no other gets it. What you said about a loop that has gone is kept too. A
  page that is open tells when there are new loops.
- The links without a path that these loops use are kept in `links.geojson` beside them, so that a rebuilt network still has them.
- The page is only for this computer, because loops may follow your own tracks. With `--wlan` it is also at the address that the
  computer has on its Wi-Fi at that moment, which the program tells. There is no password: whoever is on that Wi-Fi can read and change
  everything. A computer on another network gets no answer. With a new address the program has to be started again.
- The browser asks the map service for the tiles of what you look at, as on any map page.

## Tools

| Tool | What it does |
|---|---|
| `find_place` | Bus stops, car parks, sights, camp sites, villages, lakes and other names; by name or around a point |
| `search_routes` | New loops of a wanted length in an `area` ("Harjumaa", "west of Võsu", "between Kotka and Nõmmeveski") or `near` a place. Only if you ask for it: where to leave the car (`parking`), a `start` and `end`, no closed zones (`avoid_closed_zones`) |
| `plot_route` | The best way through points that the agent chooses, also from the car and back |
| `check_route` | All the data says about a route on a date; also for a GPX file from elsewhere |
| `draw_map` | A route on the base map, aerial photo, relief or tree heights; close-ups along it; the land around a place |
| `export_gpx` | A GPX file with heights, sights and the spots to look at |
| `park_data` | Age and sources of the data, the closed zones and their seasons, the rules |

Pictures and GPX files are saved in `routes/`.

## How it plans

*The owner* is whoever runs the server. The rules are those of the person it was made for:

1. **Paths and earth roads first, then forest clearings (*sihid*) and ridges.** At least half of a route is on these. The rest is on land
   that one can follow without a path: beaches, the sea shore, the banks of rivers and ditches, and short links. No fields. **Past houses** a loop runs only on a road or path that is there,
   also between two houses, never behind them. For that, and over bridges, it may take asphalt or gravel, up to 300 m at a time and 10 % of
   the loop. Anywhere else it only crosses a gravel road, at most 30 m along it. All ground of this kind, with paths over open land and through yards, is at most 15 %. Openings in the forest of up to 5
   hectares or 80 m across count as forest, but over a field among them leads only a road or path of the official map: no clearing, no
   marked trail, and nothing that only OpenStreetMap has. This also goes for the way to the start and for `plot_route`.
2. **A loop never crosses or repeats its own path, does not look like a rectangle, and has no detours or zigzags.** It does not cross
   major asphalt roads: it stays on one side of the numbered state roads, which are all of asphalt. Gravel roads may be crossed; the
   answer lists each one. Good loops are 5 to 15 km long.
3. **Closed zones are shown, not left out: the user decides.** The answer names each zone on a route or at its edge, with its season.
4. **Parking counts only if the user asks for it.** Then the car stands on an asphalt or gravel road; no car park is needed.

- **Network:** the roads and paths of ETAK, its forest clearings, the parts of marked trails that ETAK lacks, and the paths and
  tracks that only OpenStreetMap has. A way that stops up to 10 m before another is led on to it. The map breaks clearings off at
  roads, power lines and bogs. Where two ends face each other up to 60 m apart, the clearing goes straight on; up to 150 m if both lie
  on one straight line. Such a longer break counts as uncertain, and the check says that no way is mapped there.
- **Land that one can follow without a path (`land.py`)**:
  - beaches (42 km in the park), and the rest of the sea shore (93 km) where the map draws a clear line: neither reeds nor a quay;
  - one bank of every ditch that is 2 m wide or more and 300 m long, measured straight on through its side ditches (288 km);
  - the banks of rivers and streams (257 km), 7 or 8 m from the water and from bend to bend: both banks if it is over 4 m wide, else the
    better one, and not where the ground falls more than 50 % across it;
  - ridges (303 km), found in the ground heights, over at least 200 m. Crests of ridges, dunes and old beach walls: the land falls 1 m or
    more to both sides within 50 m. Edges of terraces, escarpments and valleys: it falls 2 m or more to one side and is level on the
    other. The base map draws only the steepest of them. Any way that runs along one, also a path or a road, costs less and ranks
    higher; the check tells the share as `along_ridges`;
  - the open strip under power lines in the forest (105 km).

  Except by the sea, all of it keeps 75 m off yards, and so do forest clearings: nobody is led around the houses. It keeps 20 m
  off fields, also small ones that count as an opening in the forest. Where a ridge, bank or strip ends up to 150 m before the next way,
  a link leads on to it.
- **Short links:** where two ways are at most 300 m apart but far apart on foot, a route may go straight across the forest or a bog. So
  two ways that only meet at the edge of a state road can be joined before it, on the same side. Not
  over a lake, a quagmire (*õõtsik*), a stream over 2 m, a field, a slope over 35 %, or within 75 m of a yard. At most 15 % of a route
  is such ground, never more than 300 m at a time.
- **No bushwhacking:** with `mapped_ways_only` a route, and the way to its start, keeps to ways that a map has or that the owner has
  walked, and goes over no gap of more than 25 m in a clearing. Otherwise the check names every stretch without a path, and what it
  follows.
- **Clearings come from the history layer** `etak_ajalugu:e_503_siht_j_h`, the versions that are valid today. The live layer
  `etak:e_503_siht_j` is an old copy with 611 of 2,241.
- **What the owner knows better than the maps** can stand in a file `owner.json` in this folder: roads that are earth, whatever
  OpenStreetMap says, each as a line that keeps within 12 m of the road, latitude first:
  `{"earth": [{"line": [[59.5000, 25.9000], [59.5010, 25.9100]]}]}`. After a change there run
  `uv run estonian-hiking-trails-mcp refresh`; otherwise it counts from the next use of a tool on, some hours later at most.
- **Hard ground (`witness.py`):** a way that OpenStreetMap gives a hard surface, or the class of a hard road, counts as hard though
  ETAK calls it earth. Where OpenStreetMap has only a track grade of 1 or 2, ETAK decides, and the check says "perhaps gravel".
- **Is the way there?** Of the 1,691 km of mapped forest ways in the park, a second map or a marked trail confirms 603 km, and a gap
  in the trees 571 km: they are at least a fifth lower than 8 to 15 m beside it. 11 km are tracks that only
  OpenStreetMap has; nearly all of these leave a groove in the ground, so they are used like the others. 505 km are on one map only.
  What the owner has walked counts as confirmed too.
  Judged by the grooves, more than half of these may be gone. A route may have up to 25 % there (`max_unconfirmed`), such routes come
  later in the ranking, and the check says where the stretches are.
- **What is a good loop** (`loops.worth`): round, on good ways, long, and it comes to an asphalt road where one can begin. Every kind of
  ground has a price for each metre: 1 for a path, 1.1 for an earth road, 1.35 for a clearing, 1.6 to 2 for ridges, shores and banks, 3
  to 40 for gravel, asphalt and land without a path. A way that only one map shows costs a quarter more, and so do marked trails and the
  noise of a main road (within 300 m); private land an eighth, and a way that the owner has walked before three quarters, because a route is
  to be new. To walk 200 m or more and end less than a third of that away from where one was takes points off too. The weights were
  chosen by a review of 190 loops: of a good loop and a refused one this prefers the good one in 88 of 100 pairs of short loops, and in 98
  of long ones.
- **The score** is that, and besides it counts sights, and takes off for straight legs at right angles and for the way to the start. A second
  route in the same place comes after good ones from other places.
- **No detour is left** (`loops.py`). A loop is a ring of links from crossing to crossing. For each two of its points the cheapest way
  outside it gives another loop. All of them are compared at once, the best one is taken, and so on until none is better. The loops that
  are offered then get a last look, by the score itself and at all lengths that were asked for: also over each point nearby, by the
  cheapest ways to it from two sides, so that ways that are not the cheapest have their chance. So the answer to "why not over that path?"
  is that it was tried, and that the loop with it is worse or breaks a rule. A test does it again for loops that were offered.
- **The search:** from points all over an area, around a place, or from the given starts it makes some thousand loops: for each turning
  point the two cheapest ways there that share no point (Suurballe's algorithm), and others that lead back another way. The most promising
  ones that differ are made as good as they get. Where one has too much of some ground, that gets dearer until it has not. What is
  chosen, others keep off; then it looks again beside that, up to three times. If it finds fewer than were asked for, it takes a closer
  look, and on small land it counts all loops there are. At eight places its answer was better than the best choice from 4,000 to 26,000
  loops made at random (2026-12-24).
- **Dropped:** routes with less than half on paths, earth roads, clearings and ridges, over 25 % on marked trails, over 60 % on straight
  legs at right angles, over 30 % to and fro, or over a river, or a stream or ditch 4 m wide or more, with no bridge on any map. Narrower
  ones may be crossed, but no more than three of 2 to 4 m on one route; a wider one that a marked trail or the owner gets over right
  there counts as one of these. The check lists each one without a bridge.
- **Only in the park:** the data reaches 1 km further, but the search keeps to ways in the park or at most 100 m beyond, and off islands.
- **Never used:** ways that the map draws in a river or lake. A road or path through a yard costs twice as much, and the check names it.
- **The start** is where a way of up to 300 m leads to an asphalt road, else where the loop comes nearest to a road that a car can reach.
  With `parking` it is where the car stands: on such a
  road, at most 500 m from the loop, not on private land or a main road unless the user names the spot. The way from there, or from
  a stop, is not part of the route and is given apart. It may lead along roads, but keeps off yards where it can.
- **`plot_route`** goes where the agent says. Asphalt and gravel are four times as dear there as in a search, so it takes little of them and
  says how much and where. It keeps off its own path if there is another way within a few km, and reports what is left.
- **Check:** `check_route` measures from the line alone, not from what the planner knew, and as often as one passes a place. The way
  from the stop or the car to the start goes through the same check (`the_way_to_the_start`); a search names what matters most there:
  closed zones, state roads, yards, fields, and water without a bridge. An exported GPX file has these points too, and when it is
  checked again, that way is still known. On the map a route is magenta on paths, green
  on clearings, brown on earth roads, yellow on beaches, navy along the rest of the shore, blue along ditches, turquoise along rivers,
  violet on ridges, olive under power lines, and grey on asphalt and gravel; dashes where there is no path.
- The same question gives the same routes, until the data changes.

## Data

- `data/layers/` holds 36 layers as GeoJSON, the ways of OpenStreetMap, and the ground heights every 10 m, for the park and 1 km
  around it. `data/trees/` holds the tree heights in squares of 1 m, 117 MB; they are scans of 2020 to 2023 and are downloaded
  once. To get them again, delete the folder and run `estonian-hiking-trails-mcp refresh`.
- It renews itself: when an agent uses a tool and a layer is a week old, that layer is downloaded in the background. Until then
  the old copy is used. If a service fails, its layer keeps the old copy and date; `park_data` shows both.
- A layer that comes back much smaller than before is refused, because these services answer some mistakes with "nothing
  found" and no error. So is one in which a closed zone, a road, a yard, a field or a water comes without its proper shape.
- A download, an import or a build that breaks off is made up for the next time; until then everything stays as it was.
- Only maps, unknown names in any tool (sent to the national address search) and the weekly renewal use the network.
- The public server of OpenStreetMap is often busy. It is asked again after 20, 60 and 120 seconds, then six hours later. Until
  then the old copy is used; without any copy the tools work and say that nothing was compared yet.
- The data is free to use, also commercially. Name the source and the date, as the maps and GPX files do. For OpenStreetMap that is
  "© OpenStreetMap contributors", under the Open Database License.

The rules in the texts were read on 2026-12-22: [protection rules of Lahemaa](https://www.riigiteataja.ee/akt/105072023083),
[access rights](https://www.riigiteataja.ee/akt/109072026021). A test compares the seasons in the data with the rules and
fails if the data changes; whether the rules have changed since then, someone has to read there.

## Limits

- What is walked without a path is a guess from the map: a bank may be overgrown or flooded by beavers, a bog too wet without frost, a
  beach under water.
- Many good walks through open forest follow nothing that the map shows. Only your own tracks can tell those ways.
- Confirmed does not mean easy to walk: OpenStreetMap can be old too, and the trees were scanned in 2020 to 2023. The check still
  lists every stretch on a forest ride.
- A narrow path under crowns leaves no gap in the trees. If OpenStreetMap lacks it, it counts as unconfirmed though it may be fine.
- Whether a numbered road is open to the public, and whether there is room or a ban for a car at a spot, is not known.
- Clearings run straight over everything. Many are narrow or half grown over, and some lead over steep edges; the check lists them.
- With `max_other_km` search near one place at a time: over a whole county it misses some.
- Bus times are not included.
- The layers with sites of protected species are left out on purpose; their closed zones are in.

## Code

| File | What |
|---|---|
| `services.py` | Requests to the map services, each in the one form that works |
| `park.py` | Download, renewal, and building the network |
| `witness.py` | The second source: OpenStreetMap and tree heights |
| `land.py` | Land that one can follow without a path: shores, banks, ridges and edges, strips, short links |
| `tracks.py` | The owner's GPS tracks: reading, what they add, what was walked when |
| `routes.py` | Shortest ways, the search for new routes, saved routes |
| `loops.py` | What a good loop is, and how a loop gets better piece by piece |
| `mend.py` | A loop that is there already, changed as the owner wants it |
| `places.py` | Names and places |
| `checks.py` | The check of a route |
| `output.py` | Pictures and GPX |
| `review.py`, `page/` | All loops of a part of the park that do not repeat each other, and the page to comment on them; the map on it is [Leaflet](https://leafletjs.com) 1.9.4, with its licence beside it |
| `server.py` | The tools and the command line |

## Tests

```
uv run pytest --quick    # after each change: two to four minutes
uv run pytest            # before a change is taken in: searches on the real map too, 20 to 45 minutes
uv run pytest -m live    # asks the real services
```

No test asks anybody outside this computer; one that tries fails. They work in a data folder of their own, with links to the downloaded map and
copies of the owner's remarks, so nothing in `data/` changes. Tests on the map are skipped as long as it is not downloaded, and those in
which programs talk to each other where a sandbox forbids that.

| File | What it looks at |
|---|---|
| `test_network.py` | The network of a small land that is drawn by hand; the download; several programs at once; the owner's tracks |
| `test_rules.py` | On made-up land: the owner's rules one by one, what a good loop is, whether a search finds as many as before, and what a loop that they like keeps |
| `test_told.py` | What the check, the tools, the pictures and the GPX files say; the review page in Chrome or Chromium, if there is one |
| `test_loops.py`, `test_offline.py` | Single functions |
| `test_start.py` | The program as a process of its own, as an agent starts it |
| `test_park.py`, `test_review.py` | The real map: searches, and a page for a small area. They use a network that is built with the code of today, once, and kept in `.pytest_cache` until the code or a layer changes |
| `test_owner.py` | Whether the program still agrees with the owner: with the verdicts, wishes and corrections of their reviews in `data/verdicts/`, if there are any. `tests/freeze.py` keeps a review there |

Whoever changes the network of ways raises `FORMAT` in `park.py`; else the program goes on with the one that it has saved. A fault that was
found gets a test that fails as long as it is there.
