# estonian-hiking-trails-mcp

An [MCP](https://modelcontextprotocol.io/) server with which AI agents plan new hiking routes in Estonia. It finds loops on paths, forest
roads, forest clearings, ridges and shores, mostly off the trails that are marked already, checks them against open map data, and exports
them for a phone.

<img src="docs/altja.jpg" width="100%" alt="A loop of 12 km by the sea at Altja, on the aerial photo">

<p>
<img src="docs/kasmu.jpg" height="420" alt="A loop of 10 km on the Käsmu peninsula, on the base map">
<img src="docs/parispea.jpg" height="420" alt="A loop of 10 km on the Pärispea peninsula, on the relief">
</p>

*Three loops that it found, drawn by its own tool. Magenta is a path, brown an earth road, green a forest clearing. Dashes lead over land
without a path, such as a beach (yellow), a ridge (violet) or a short link (black). The orange trails are marked already.*

**The routes are put together from maps, and nobody has tried them out.** Look at a new one on site before you share it.

## Set up

It needs [uv](https://docs.astral.sh/uv/) and about 250 MB of disk. It is made and tested on Linux.

```
git clone https://github.com/a-rank/estonian-hiking-trails-mcp.git
cd estonian-hiking-trails-mcp
uv sync
uv run estonian-hiking-trails-mcp refresh     # downloads the map, which takes two or three minutes
```

Then add the server to your MCP client, with the folder that you cloned it into:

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

## Use

Ask your agent in your own words:

- "Find a loop of 6 to 9 km near Käsmu."
- "Three loops of about 10 km that start at a bus stop."
- "A loop near Altja, and where can I leave the car?"
- "Check walk.gpx for the first of May. Is anything closed then?"

| Tool | What it does |
|---|---|
| `find_place` | Finds bus stops, car parks, sights, camp sites, villages and other names, also around a point |
| `search_routes` | Finds new loops of a wanted length in an area or near a place |
| `plot_route` | Finds the best way through points that the agent chooses |
| `check_route` | Tells what the maps say of a route or a GPX file on a date: closed zones, ground, water without a bridge, what to look at on site |
| `draw_map` | Draws a route or a place on the base map, the aerial photo, the relief or the tree heights |
| `export_gpx` | Makes a GPX file for a phone |
| `park_data` | Tells how old the data is, and which zones are closed when |

The server tells the agent its rules itself, so you need no special prompt. The map is kept on your computer and renews itself once a week.

## Data

Open data of Maa- ja Ruumiamet, Keskkonnaagentuur, RMK and Muinsuskaitseamet, and of
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under the Open Database License. If you pass a map on, name the
source and the date. The pictures above: Maa- ja Ruumiamet, 25.12.2026.
