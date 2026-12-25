"""ICIMOD snow-persistence check, version 2: ICIMOD's own method (Muhammad and Thapa 2020; HKH Snow Update 2025).

    python src/icimod_check_v2.py [domain.geojson] [tag]      (eo environment; several hours)

Method as ICIMOD describes it: MOD10A2 and MYD10A2 (Terra and Aqua, 8-day, collection 6.1 here), merged conservatively,
a pixel is snow only where both sensors map snow; cloud outside the season's maximum snow extent is set to no snow;
a remaining cloudy pixel takes the majority class of its eight neighbours, and stays cloudy only if all eight are cloudy.
Snow persistence per pixel = snow composites / valid composites over November to March; region value = area-weighted
mean. Anomaly against the 2003-04 to 2022-23 mean (ICIMOD's normal period to be confirmed from the 2026 report).
Differences that remain: the region (ICIMOD's HKH basins; pass their outline as the first argument once downloaded from
rds.icimod.org) and ICIMOD's addition of RGI glacier area as permanent snow.
Writes outputs/icimod_check_v2_<tag>.csv.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
from odc.stac import load
from rasterio.features import geometry_mask
from scipy import ndimage

R = Path(__file__).resolve().parents[1]
DOM = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "dev/shared-geodata/data/third_pole/domain_variants/third_pole_domain_balanced.geojson"
TAG = sys.argv[2] if len(sys.argv) > 2 else "thirdpole"
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)


def stack(prefix, y, bbox):
    it = [i for i in cat.search(collections=["modis-10A2-061"], bbox=bbox, datetime=f"{y-1}-11-01/{y}-03-31").items() if i.id.startswith(prefix)]
    ds = load(it, bands=["Maximum_Snow_Extent"], bbox=bbox, crs="EPSG:4326", resolution=0.05, chunks={"x": 450, "y": 450}, groupby="solar_day")
    v = ds.Maximum_Snow_Extent.compute()
    v["time"] = v.time.dt.floor("D"); return v, ds.odc.geobox.affine


def season(y, dom, bbox):
    t, tf = stack("MOD10A2", y, bbox); a, _ = stack("MYD10A2", y, bbox)
    import xarray as xr
    t, a = xr.align(t, a, join="inner")
    T, A = t.values, a.values
    validT, validA = np.isin(T, [25, 200]), np.isin(A, [25, 200])
    snow = (T == 200) & (A == 200)                                   # conservative: both sensors
    clear = validT & validA & ~snow & ((T == 25) | (A == 25))        # either sensor sees ground
    cloud = ~(snow | clear)
    maxext = ((T == 200) | (A == 200)).any(0)                        # seasonal maximum snow extent
    clear |= cloud & ~maxext[None]; cloud &= maxext[None]
    k = np.ones((3, 3)); k[1, 1] = 0
    for i in range(T.shape[0]):                                      # eight-neighbour majority for remaining cloud
        ns = ndimage.convolve(snow[i].astype(float), k, mode="constant"); nc = ndimage.convolve(clear[i].astype(float), k, mode="constant")
        c = cloud[i] & (ns + nc > 0)
        snow[i] |= c & (ns > nc); clear[i] |= c & (ns <= nc); cloud[i] &= ~c
    inside = ~geometry_mask(dom.geometry, out_shape=T.shape[1:], transform=tf)
    lat = tf.f + (np.arange(T.shape[1]) + .5) * tf.e; w = np.cos(np.radians(lat))[:, None] * np.ones(T.shape[1:])
    valid = (snow | clear).sum(0); ok = inside & (valid >= 10)
    p = snow.sum(0)[ok] / valid[ok]
    return {"season": f"{y-1}-{str(y)[2:]}", "end_year": y, "persistence": float(np.average(p, weights=w[ok])),
            "composites": int(T.shape[0]), "cloud_left_pct": float(cloud[:, ok].mean() * 100)}


def main():
    dom = gpd.read_file(DOM).to_crs(4326); bbox = list(dom.total_bounds)
    out = R / f"outputs/icimod_check_v2_{TAG}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["end_year"] for r in rows}
    for y in range(2003, 2027):
        if y in done:
            continue
        r = season(y, dom, bbox); rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).sort_values("end_year").to_csv(out, index=False)
    d = pd.DataFrame(rows).sort_values("end_year")
    d["anomaly_pct"] = (d.persistence / d[(d.end_year >= 2004) & (d.end_year <= 2023)].persistence.mean() - 1) * 100
    d.to_csv(out, index=False); print(d.tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
