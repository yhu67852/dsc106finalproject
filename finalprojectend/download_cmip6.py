"""
Download the CMIP6 variables for the final 3D-globe project and reduce them to a regular lat/lon grid.

  tasmax   MONTHLY mean of daily max temperature -> change in the hottest month's daytime high (degC)
           (small download; the default heat layer)
  tasmax_daily  DAILY max temperature -> change in the hottest single day of the year (degC)
           (very large download; optional, only if you need true daily extremes)
  pr       precipitation          -> change in mean rainfall                  (mm/day)
  mrsos    surface soil moisture  -> change (top 10 cm)                       (kg/m2)
  siconc   sea-ice concentration  -> change                                   (percentage points)
  zos      sea-surface height     -> change, regional sea level               (m)
  zostoga  global-mean thermosteric sea level -> change, one number per year  (m)

Everything is "decade mean minus 1995-2014 baseline", for SSP1-2.6 / 2.45 / 3-7.0 / 5-8.5, decades 2020s-2090s.

Install (works on Windows, no xesmf needed):
    pip install xarray zarr gcsfs fsspec pandas numpy scipy dask netCDF4

Usage:
    python download_cmip6.py                      # all six variables
    python download_cmip6.py --vars zostoga pr    # only some (start with zostoga: it is tiny)
    python download_cmip6.py --res 2.5            # finer grid for a smoother globe (default 5)
    python download_cmip6.py --export             # after downloading: write globe_data.json for the web globe
    python download_cmip6.py --export-only        # any time, no downloading: export whatever is finished so far

Notes
 * Models: the five you already use are preferred; if one does not have a variable (historical + all 4 SSPs,
   same ensemble member) the script automatically substitutes other models so every variable ends up with N models.
 * Resumable: each model/scenario result is cached in ./cmip6_cache, so if the run stops (network, laptop sleep),
   just run it again and it continues. tasmax (daily data) is the slow one: run it last or overnight, or use Colab.
 * Output: cmip6_<var>.nc  (dims: model, scenario, decade, lat, lon; zostoga has no lat/lon).
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

warnings.filterwarnings("ignore")
CATALOG = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"
PREFERRED = ["ACCESS-CM2", "AWI-CM-1-1-MR", "BCC-CSM2-MR", "CAMS-CSM1-0", "CAS-ESM2-0"]
SCEN = ["ssp126", "ssp245", "ssp370", "ssp585"]
EXPS = ["historical"] + SCEN
BASE = ("1995", "2014")
DECADES = list(range(2020, 2100, 10))          # decade centres: 2015-2024 -> "2020", ... 2085-2094 -> "2090"
CACHE = Path("cmip6_cache")

VARS = {  # var: (table_id, yearly reduction, unit conversion)
    "zostoga": ("Omon",  "mean", lambda x: x),
    "pr":      ("Amon",  "mean", lambda x: x * 86400),   # kg m-2 s-1 -> mm/day
    "mrsos":   ("Lmon",  "mean", lambda x: x),
    "siconc":  ("SImon", "mean", lambda x: x),
    "zos":     ("Omon",  "mean", lambda x: x),
    "tasmax":       ("Amon", "max",  lambda x: x, "tasmax"),   # monthly values -> annual max of the months (K)
    "tasmax_daily": ("day",  "max",  lambda x: x, "tasmax"),   # daily values -> annual hottest day (K)
}
HEAVY = {"tasmax_daily"}                         # not part of the default run


# ----------------------------------------------------------------------------- regridding (pure numpy)
def centres(res):
    return np.arange(-90 + res / 2, 90, res), np.arange(-180 + res / 2, 180, res)


def to_grid(da, res):
    """Bin-average any lat/lon layout (regular, curvilinear ocean grid, unstructured mesh) onto a res-degree grid."""
    clat, clon = centres(res)
    nlat, nlon = len(clat), len(clon)
    latn = next(c for c in ("lat", "latitude", "nav_lat") if c in da.coords)
    lonn = next(c for c in ("lon", "longitude", "nav_lon") if c in da.coords)
    lat, lon = da[latn], da[lonn]
    if lat.ndim == 1 and lat.dims == lon.dims:            # unstructured mesh (e.g. AWI-CM)
        lat2, lon2, sdims = lat.values, lon.values, lat.dims
    elif lat.ndim == 1:                                   # regular grid
        lat2, lon2 = np.meshgrid(lat.values, lon.values, indexing="ij")
        sdims = (lat.dims[0], lon.dims[0])
    else:                                                 # curvilinear (2-D lat/lon)
        lat2, lon2, sdims = lat.values, lon.values, lat.dims
    good = np.isfinite(lat2) & np.isfinite(lon2)
    lon2 = ((np.where(good, lon2, 0) + 180) % 360) - 180
    ilat = np.clip(((np.where(good, lat2, 0) + 90) // res).astype(int), 0, nlat - 1)
    ilon = np.clip(((lon2 + 180) // res).astype(int), 0, nlon - 1)
    ids, gflat = (ilat * nlon + ilon).ravel(), good.ravel()
    nd = da.sizes["decade"]
    vals = da.transpose("decade", *sdims).values.reshape(nd, -1)
    out = np.full((nd, nlat * nlon), np.nan)
    for k in range(nd):
        ok = np.isfinite(vals[k]) & gflat
        s = np.bincount(ids, weights=np.where(ok, vals[k], 0), minlength=nlat * nlon)
        c = np.bincount(ids, weights=ok.astype(float), minlength=nlat * nlon)
        out[k] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return xr.DataArray(out.reshape(nd, nlat, nlon), dims=("decade", "lat", "lon"),
                        coords=dict(decade=da.decade.values, lat=clat, lon=clon))


# ----------------------------------------------------------------------------- model selection
def pick_models(cat, var, table, n):
    """Models that have historical + all 4 SSPs for this variable with ONE common ensemble member.
    Returns [(model, member)], your preferred models first."""
    q = cat[(cat.variable_id == var) & (cat.table_id == table) & cat.experiment_id.isin(EXPS)]
    ok = {}
    for model, g in q.groupby("source_id"):
        common = set.intersection(*[set(g[g.experiment_id == e].member_id) for e in EXPS])
        if common:
            ok[model] = "r1i1p1f1" if "r1i1p1f1" in common else sorted(common)[0]
    order = [m for m in PREFERRED if m in ok] + sorted(m for m in ok if m not in PREFERRED)
    return [(m, ok[m]) for m in order[:n]]


def zstore(cat, model, member, exp, var, table):
    r = cat[(cat.source_id == model) & (cat.member_id == member) & (cat.experiment_id == exp) &
            (cat.variable_id == var) & (cat.table_id == table)].sort_values("grid_label")   # 'gn' before 'gr'
    return r.iloc[0].zstore


# ----------------------------------------------------------------------------- computation
def yearly(da, how):
    r = da.resample(time="YS")
    return r.max() if how == "max" else r.mean()


def window_mean(da, how, y0, y1):
    """Mean over years y0..y1 of the yearly statistic (max of daily values for tasmax), computed per window to save memory."""
    return yearly(da.sel(time=slice(str(y0), str(y1))), how).mean("time").compute()


def process(cat, fs, var, table, how, conv, model, member, res, vid=None):
    vid = vid or var
    import xarray as xr
    todo = [s for s in SCEN if not (CACHE / f"{var}_{model}_{s}.nc").exists()]
    if not todo:
        return
    op = lambda exp: xr.open_zarr(fs.get_mapper(zstore(cat, model, member, exp, vid, table)),
                                  consolidated=True, use_cftime=True)[vid]
    base = window_mean(conv(op("historical")), how, *BASE)
    for s in todo:
        fut = conv(op(s))
        dec = xr.concat([window_mean(fut, how, y - 5, y + 4) for y in DECADES],
                        dim=xr.DataArray(DECADES, dims="decade", name="decade"))
        delta = dec - base
        if var != "zostoga":
            delta = to_grid(delta, res)
        delta.rename(var).to_netcdf(CACHE / f"{var}_{model}_{s}.nc")
        print(f"  done {var} {model} {s}", flush=True)


def assemble(var, models):
    parts = []
    for m in models:
        for s in SCEN:
            f = CACHE / f"{var}_{m}_{s}.nc"
            if f.exists():
                parts.append(xr.open_dataarray(f).load().expand_dims(model=[m], scenario=[s]).rename(var))
    if parts:
        xr.merge(parts).to_netcdf(f"cmip6_{var}.nc")
        print(f"wrote cmip6_{var}.nc  ({len(models)} models)")


# ----------------------------------------------------------------------------- export for the 3D globe
def export_globe(res, path="globe_data.json", tas_dir="."):
    clat, clon = centres(res)
    out = {"res": res, "lat": clat.tolist(), "lon": clon.tolist(), "decades": DECADES, "scenarios": SCEN, "vars": {}}
    rnd = {"tasmax": 2, "pr": 3, "mrsos": 2, "siconc": 1, "zos": 3, "zostoga": 3, "tas": 2}
    kinds = {}

    def pack(a, name):
        a = a.reindex(scenario=SCEN, decade=DECADES)
        if "lat" in a.dims:
            a = a.transpose("scenario", "decade", "lat", "lon")
        v = np.round(a.values.astype(float), rnd[name])
        return np.where(np.isfinite(v), v, None).tolist()

    for v in [k for k in VARS if k != "tasmax_daily"]:
        f, name = Path(f"cmip6_{v}.nc"), v
        if v == "tasmax" and Path("cmip6_tasmax_daily.nc").exists():     # prefer true daily extremes if you downloaded them
            f, kinds[v], name = Path("cmip6_tasmax_daily.nc"), "daily", "tasmax_daily"
        elif v == "tasmax":
            kinds[v] = "monthly"
        if f.exists():
            ds = xr.open_dataset(f)[name]
            out["vars"][v] = {"mean": pack(ds.mean("model"), v), "n_models": int(ds.sizes["model"])}
            if v in kinds:
                out["vars"][v]["kind"] = kinds[v]
    tas_files = [Path(tas_dir) / f"{m}.nc" for m in PREFERRED]          # your existing mean-temperature files (5 degree)
    if res == 5 and all(p.exists() for p in tas_files):
        t = xr.concat([xr.open_dataarray(p) for p in tas_files], dim="model").mean("model")
        out["vars"]["tas"] = {"mean": pack(t, "tas"), "n_models": len(tas_files)}
    json.dump(out, open(path, "w"), separators=(",", ":"))
    print("wrote", path, f"({Path(path).stat().st_size // 1024} KB)")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vars", nargs="+", default=[v for v in VARS if v not in HEAVY], choices=list(VARS))
    ap.add_argument("--res", type=float, default=5.0, help="output grid spacing in degrees (default 5)")
    ap.add_argument("--models-per-var", type=int, default=5)
    ap.add_argument("--export", action="store_true", help="also write globe_data.json")
    ap.add_argument("--export-only", action="store_true",
                    help="no downloading: rebuild cmip6_<var>.nc from the cache and write globe_data.json from what exists")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)

    if a.export_only:
        for var in VARS:
            models = sorted({f.stem[len(var) + 1:].rsplit("_", 1)[0] for f in CACHE.glob(f"{var}_*_ssp*.nc")
                             if not (var == "tasmax" and f.name.startswith("tasmax_daily_"))})
            if models:
                assemble(var, models)
        export_globe(a.res)
        return

    if a.vars:
        import gcsfs
        cat = pd.read_csv(CATALOG)
        fs = gcsfs.GCSFileSystem(token="anon")
        for var in a.vars:
            table, how, conv, *v = VARS[var]
            vid = v[0] if v else var
            chosen = pick_models(cat, vid, table, a.models_per_var)
            print(f"\n== {var}: models = {[m for m, _ in chosen]}")
            if len(chosen) < 3:
                print(f"!! only {len(chosen)} models have {var} for all 4 SSPs in this catalog")
            for model, member in chosen:
                try:
                    process(cat, fs, var, table, how, conv, model, member, a.res, vid)
                except Exception as e:
                    print(f"!! {var} {model} failed: {type(e).__name__}: {str(e)[:120]}")
            assemble(var, [m for m, _ in chosen])
    if a.export:
        export_globe(a.res)


if __name__ == "__main__":
    main()