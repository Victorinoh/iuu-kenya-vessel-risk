"""
00b_get_kenya_eez.py
Downloads the Kenyan EEZ boundary (Marine Regions, MRGID 8349) as GeoJSON and
saves it to data/external/kenya_eez.geojson for 01b_sar_detections.py.

Run from project root:
    python scripts\\00b_get_kenya_eez.py
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "external" / "kenya_eez.geojson"
OUT.parent.mkdir(parents=True, exist_ok=True)

params = {
    "service": "WFS",
    "version": "1.0.0",
    "request": "GetFeature",
    "typeName": "MarineRegions:eez",
    "CQL_FILTER": "mrgid=8349",
    "outputFormat": "application/json",
}
url = "https://geo.vliz.be/geoserver/MarineRegions/wfs?" + urllib.parse.urlencode(params)
print("Downloading Kenyan EEZ from Marine Regions ...")
with urllib.request.urlopen(url, timeout=120) as r:
    data = json.loads(r.read().decode("utf-8"))

# ---- checks ----
feats = data.get("features", [])
assert len(feats) == 1, f"Expected 1 feature, got {len(feats)}"
props = feats[0]["properties"]
assert props.get("mrgid") == 8349 and "Kenya" in props.get("geoname", ""), props.get("geoname")
geom = feats[0]["geometry"]
polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
pts = [pt for poly in polys for ring in poly for pt in ring]
lons, lats = [p[0] for p in pts], [p[1] for p in pts]
holes = sum(len(poly) - 1 for poly in polys)

OUT.write_text(json.dumps(data), encoding="utf-8")
print(f"Saved: {OUT}")
print(f"  {props['geoname']} | area {props.get('area_km2'):,} km2")
print(f"  {len(polys)} polygon part(s), {holes} island cut-outs, {len(pts):,} vertices")
print(f"  Longitude {min(lons):.2f} to {max(lons):.2f} E | Latitude {min(lats):.2f} to {max(lats):.2f}")
