"""Independent check of ICIMOD's HKH Snow Update 2026 ("snow persistence 27% below normal, November 2025 to March 2026,
fourth straight year of decline"), with a different route to the same quantity.

    python src/icimod_check_snow_persistence.py      (eo environment; about 1-2 hours)

Ours: MODIS Terra MOD10A2 v6.1 eight-day maximum snow extent (Planetary Computer), 0.05 degree, Third Pole domain
(shared-geodata, balanced variant), seasons November to March 2002-03 to 2025-26. Persistence per pixel = share of
valid composites flagged snow (value 200; 25 = no snow; others invalid). Region value = area-weighted mean over pixels.
Anomaly = season / mean of 2003-04 to 2022-23 minus 1. ICIMOD: MOD10A1 daily with cloud filling, 12 HKH basins,
normal 2003-2025 (as reported). Eight-day maximum extent counts a composite as snow if any day was snowy, so our
persistence is higher than ICIMOD's in absolute terms; the test is whether the anomalies and the run of low years agree.
Writes outputs/icimod_check_snow_persistence.csv.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
from odc.stac import load
from rasterio.features import geometry_mask

R = Path(__file__).resolve().parents[1]
DOM = Path.home() / "dev/shared-geodata/data/third_pole/domain_variants/third_pole_domain_balanced.geojson"
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)


def season(y, dom, bbox):
    it = [i for i in cat.search(collections=["modis-10A2-061"], bbox=bbox, datetime=f"{y-1}-11-01/{y}-03-31").items() if i.id.startswith("MOD10A2")]
    ds = load(it, bands=["Maximum_Snow_Extent"], bbox=bbox, crs="EPSG:4326", resolution=0.05, chunks={"x": 400, "y": 400}, groupby="solar_day")
    v = ds.Maximum_Snow_Extent
    snow = (v == 200).sum("time").compute().values; valid = v.isin([200, 25]).sum("time").compute().values
    t = ds.odc.geobox.affine
    inside = ~geometry_mask(dom.geometry, out_shape=snow.shape, transform=t)
    lat = t.f + (np.arange(snow.shape[0]) + .5) * t.e; w = np.cos(np.radians(lat))[:, None] * np.ones(snow.shape)
    ok = inside & (valid >= 10)
    p = snow[ok] / valid[ok]
    return {"season": f"{y-1}-{str(y)[2:]}", "end_year": y, "persistence": float(np.average(p, weights=w[ok])), "composites": int(np.median(valid[ok])),
            "scenes": len(it)}


def main():
    dom = gpd.read_file(DOM).to_crs(4326); bbox = list(dom.total_bounds)
    out = R / "outputs/icimod_check_snow_persistence.csv"; rows = []
    done = set(pd.read_csv(out).end_year) if out.exists() else set()
    if out.exists():
        rows = pd.read_csv(out).to_dict("records")
    for y in range(2003, 2027):
        if y in done:
            continue
        r = season(y, dom, bbox); rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).sort_values("end_year").to_csv(out, index=False)
    d = pd.DataFrame(rows).sort_values("end_year")
    base = d[(d.end_year >= 2004) & (d.end_year <= 2023)].persistence.mean()
    d["anomaly_pct"] = (d.persistence / base - 1) * 100
    d.to_csv(out, index=False); print(d.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
