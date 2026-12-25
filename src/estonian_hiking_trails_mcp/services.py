"""Requests to the public map services of Maa- ja Ruumiamet, the Estonian environment registers, and OpenStreetMap.

None of them needs a key. Several mistakes give an empty or wrong answer with HTTP 200 and no error, so each function
here holds the one form that was tested, and checks what came back.
"""

from __future__ import annotations

import http.client
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

WFS = "https://gsavalik.envir.ee/geoserver/wfs"
HEIGHTS = "https://teenus.maaamet.ee/ows/wcs-dtm"
PICTURES = "https://kaart.maaamet.ee/wms/"
ADDRESSES = "https://aks.geoportaal.ee/inaks/inaadress/gazetteer"
OSM = "https://overpass-api.de/api/interpreter"
OSM_WAITS = (0, 20, 60, 120)  # seconds before each attempt: the public server is often busy and asks for growing waits
USER_AGENT = "gis-client/1.0"
PAGE = 5000

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in EPSG:3301: easting, northing


class ServiceError(RuntimeError):
    """A map service refused a request, did not answer, or sent something else than was asked for."""


def _reason(body: bytes) -> str:
    found = re.search(rb"Exception(?:Text)?[^>]*>\s*(?:<!\[CDATA\[)?\s*([^<\]]+)", body)
    return (found.group(1) if found else body[:200]).decode("utf-8", "replace").strip()


def get(url: str, params: dict, timeout: float = 45) -> bytes:
    """One GET, tried once more if the network fails. A server that answers with an error is not asked again."""
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return reply.read()
        except urllib.error.HTTPError as e:
            raise ServiceError(f"{url} answered HTTP {e.code}: {_reason(e.read())}") from e
        except (OSError, http.client.HTTPException) as e:
            if attempt == 2:
                raise ServiceError(f"{url} did not answer: {e}") from e
            time.sleep(1)
    raise AssertionError("unreachable")


def features(layer: str, where: str) -> list[dict]:
    """Every feature of a WFS layer that matches a CQL filter, as GeoJSON with easting, northing.

    A count-only request stops at 5000, so this reads pages until a short one and compares with the server's total.
    A geometry written into `where` needs its CRS ('EPSG:3301'), else it is read as northing, easting and finds nothing.
    """
    found: list[dict] = []
    seen: set[str] = set()
    while True:
        body = get(
            WFS,
            {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": layer,
                "cql_filter": where,
                "outputFormat": "application/json",
                "count": PAGE,
                "startIndex": len(found),
            },
        )
        try:
            page = json.loads(body)
        except ValueError:
            raise ServiceError(f"{layer}: {_reason(body)}") from None
        found += page["features"]
        seen |= {f["id"] for f in page["features"]}
        if len(seen) != len(found):  # else a server that sends its first page again and again is asked for ever
            raise ServiceError(f"{layer}: the server sent some features twice, after {len(seen)} different ones")
        if len(page["features"]) < PAGE:
            break
    total = page.get("numberMatched")
    if isinstance(total, int) and total != len(found):
        raise ServiceError(f"{layer}: read {len(found)} features, but the server counts {total}")
    return found


def _image(url: str, params: dict) -> Image.Image:
    body = get(url, params, timeout=25)  # some agents give a tool 60 s, and there may be a second attempt
    try:
        return Image.open(io.BytesIO(body))
    except OSError:  # an error arrives as XML, often with HTTP 200
        raise ServiceError(f"{url}: {_reason(body)}") from None


def heights(box: Box, step: int = 10) -> np.ndarray:
    """Ground heights in metres on a grid of `step` metres, the north row first. At most 4096 cells a side."""
    x0, y0, x1, y1 = box
    # GeoTIFF, because the service's ASCII grid rounds to whole metres.
    tiff = _image(
        HEIGHTS,
        {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": f"dtm-{step}",
            "CRS": "EPSG:3301",
            "BBOX": f"{x0},{y0},{x1},{y1}",
            "RESX": step,
            "RESY": step,
            "FORMAT": "GTiff",
        },
    )
    tie, scale = tiff.tag_v2[33922], tiff.tag_v2[33550]
    if (tie[3], tie[4], scale[0]) != (x0, y1, step) or tiff.size != ((x1 - x0) // step, (y1 - y0) // step):
        raise ServiceError(f"{HEIGHTS}: asked for {box}, got {tiff.size} cells from {tie[3]}, {tie[4]}")
    return np.asarray(tiff, dtype=np.float32)


def picture(service: str, layer: str, box: Box, width: int, height: int) -> Image.Image:
    """A map picture. WMS 1.1.1 on purpose: 1.3.0 wants northing first and sends a blank picture otherwise."""
    return _image(
        PICTURES + service,
        {
            "service": "WMS",
            "version": "1.1.1",
            "request": "GetMap",
            "layers": layer,
            "styles": "",
            "srs": "EPSG:3301",
            "bbox": ",".join(f"{v:.1f}" for v in box),
            "width": width,
            "height": height,
            "format": "image/jpeg" if service == "fotokaart" else "image/png",
        },
    ).convert("RGB")


def trees(box: Box, size: int) -> bytes:
    """Heights above the ground (trees, houses) as a PNG with one exact colour for each class of height. A JPEG of it
    would blur the colours. Not drawn at more than 6 m a pixel."""
    body = get(
        PICTURES + "fotokaart",
        {
            "service": "WMS",
            "version": "1.1.1",
            "request": "GetMap",
            "layers": "nDSM",
            "styles": "",
            "srs": "EPSG:3301",
            "bbox": ",".join(f"{v:.0f}" for v in box),
            "width": size,
            "height": size,
            "format": "image/png",
        },
    )
    if not body.startswith(b"\x89PNG"):
        raise ServiceError(f"tree heights: {_reason(body)}")
    return body


def osm_ways(ring: list[tuple[float, float]]) -> bytes:
    """All roads and paths of OpenStreetMap inside a ring of (latitude, longitude), with their shapes, as JSON."""
    poly = " ".join(f"{lat:.4f} {lon:.4f}" for lat, lon in ring)
    query = f'[out:json][timeout:90];way[highway](poly:"{poly}");out tags geom;'
    error = None
    for wait in OSM_WAITS:
        time.sleep(wait)
        try:
            body = get(OSM, {"data": query}, timeout=120)
            if remark := json.loads(body).get("remark"):  # it ran out of time or memory: the answer is cut short
                raise ServiceError(f"OpenStreetMap: {remark}")
            return body
        except ValueError:
            error = ServiceError(f"OpenStreetMap: {_reason(body)}")
        except ServiceError as e:
            error = e
    raise ServiceError(f"OpenStreetMap is busy: {str(error)[:150]}")


def addresses(text: str, limit: int = 5) -> list[tuple[str, float, float]]:
    """Street addresses and farm names that match: (address, easting, northing). It does not know natural names."""
    reply = json.loads(get(ADDRESSES, {"address": text, "results": limit}, timeout=15))
    return [(a["ipikkaadress"], float(a["viitepunkt_x"]), float(a["viitepunkt_y"])) for a in reply.get("addresses", [])]
