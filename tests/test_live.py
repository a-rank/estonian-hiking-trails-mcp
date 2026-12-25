"""Asks the real services: `uv run pytest -m live`. Run it when a refresh fails, or before a change in services.py."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import shapely

from estonian_hiking_trails_mcp import coords, output, park, services, witness

pytestmark = pytest.mark.live


def test_every_layer_answers():
    """One small request for each layer: it exists, and its geometry field and the park filter work."""

    def one(name):
        layer, geometry, _ = park.LAYERS[name]
        body = services.get(
            services.WFS,
            {
                "service": "WFS",
                "version": "2.0.0",
                "request": "GetFeature",
                "typeNames": layer,
                "count": 1,
                "cql_filter": f"DWITHIN({geometry}, {park.PARK}, {park.MARGIN}, meters)",
                "outputFormat": "application/json",
            },
        )
        return name, b'"geometry":{' in body.replace(b" ", b"")

    with ThreadPoolExecutor(4) as pool:
        assert [n for n, ok in pool.map(one, park.LAYERS) if not ok] == []


def test_heights():
    z = services.heights((610000, 6598000, 611000, 6599000))
    assert z.shape == (100, 100) and 40 < z.min() < z.max() < 70


@pytest.mark.parametrize("service, layer", [("alus", "pohi_vv"), ("fotokaart", "EESTIFOTO"), ("fotokaart", "reljeef")])
def test_pictures_are_not_blank(service, layer):
    """The wrong axis order gives a white picture and no error."""
    assert np.asarray(services.picture(service, layer, (610000, 6598000, 612000, 6600000), 300, 300)).std() > 5


def test_tree_heights():
    """The key of the colours is still right: every pixel but those of the letters has a height."""
    heights = witness._heights(services.trees((606000, 6608000, 608000, 6610000), witness.SIDE))
    assert np.isnan(heights).mean() < 0.01 and 10 < np.nanmedian(heights) < 25


def test_openstreetmap(monkeypatch):
    monkeypatch.setattr(services, "OSM_WAITS", (0, 10))
    ring = [(59.59, 25.88), (59.59, 25.92), (59.62, 25.92), (59.62, 25.88)]
    try:
        ways = json.loads(services.osm_ways(ring))["elements"]
    except services.ServiceError as e:
        pytest.skip(str(e))  # the public server is often busy, and the program is made for that
    assert len(ways) > 50 and all(len(w["geometry"]) > 1 and w["tags"]["highway"] for w in ways)


@pytest.mark.parametrize("width_km", [2, 12, 40])
def test_maps_of_any_size_are_not_blank(width_km):
    """The detailed base map is not drawn at small scales; the service sends a white picture and no error."""
    half = width_km * 500
    sheet = output._Sheet("map", (600000 - half, 6602000 - half, 600000 + half, 6602000 + half), 1400, 1400)
    assert np.asarray(sheet.image).std() > 5


def test_addresses():
    found = services.addresses("Võsu Mere 6")
    assert "Mere tn 6" in found[0][0] and 610_000 < found[0][1] < 612_000
    many = services.addresses("Mere tn", 50)
    assert len(many) > 10, "as many as are asked for, not only five"


@pytest.mark.skipif(not (park.DATA / "park.pickle").exists(), reason="no local copy of the park")
def test_the_server_agrees_about_zones():
    """The service itself finds which ban zones a line touches: the same as we do. The lines are made up: the network holds the
    owner's own tracks, and these are not sent out."""
    p = park.load()
    lines = [
        ("Hara soo", [(59.572, 25.593), (59.572, 25.596), (59.584, 25.598)]),
        ("Esku", [(59.5707, 26.0585), (59.5707, 26.0612)]),
        ("Rüütli", [(59.5520, 25.7600), (59.5600, 25.7620)]),
        ("", [(59.5000, 25.9000), (59.5010, 25.9100)]),
    ]
    for name, points in lines:
        x, y = coords.x_y(*np.array(points).T)
        words = ", ".join(f"{a:.0f} {b:.0f}" for a, b in zip(x, y))
        line = shapely.from_wkt(f"LINESTRING ({words})")
        there = services.features("maaamet:kpo_piirangukeelualad", f"INTERSECTS(shape, SRID=3301;LINESTRING({words}))")
        here = [z for z in p.zones if z.shape.intersects(line)]
        known = lambda some: sorted((str(v["id"]), v["tyyp"], v["aeg"]) for v in some)  # noqa: E731
        ours = [v for shape, v in zip(*park._read("bans")) if shape.intersects(line)]
        assert known(f["properties"] for f in there) == known(ours), f"{name}: the same zones, not only as many"
        assert len(here) == len(ours) and (any(name in z.name for z in here) if name else not here), name
