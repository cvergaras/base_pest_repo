"""Lake observations from the GLM output at the end of the coupled run.

Reads the final GLM profile (GLMmodel/GLM_tropical/output/output_all.nc, or
output.nc), analyses the salinity column for stratification and samples three
depths:

  shallow      thickness-weighted mean of the top SHALLOW_ZONE_M metres
  epilimnion   mean between EPI_TOP_M and the halocline (sharp salinity change);
               without a halocline: EPI_TOP_M down to BOTTOM_ZONE_M above the bed
  hypolimnion  mean below the halocline; without a halocline: the bottom
               BOTTOM_ZONE_M metres

A lake shallower than SHALLOW_ZONE_M (or resolved by a single GLM layer) gives
only two independent values: the shallowest GLM layer and the bottom layer; the
epilimnion row then repeats the shallow value (n_obs = 2) so the observation
file always has the same shape for PEST.

Writes lake_obs.csv with rows shallow / epilimnion / hypolimnion and columns
depth_m, salt, temp, tracer (MAXIMUM tracer concentration within the zone,
actual value) plus lake_depth_m, stratified, halocline_m, n_layers, n_obs.
"""
import os
import sys

import numpy as np
import pandas as pd
import netCDF4 as nc

GLM_OUTPUT_DIR = os.path.join("GLMmodel", "GLM_tropical", "output")
OUT_CSV = "lake_obs.csv"
TRACER_VAR = open("tracer_name.txt").read().strip() if os.path.exists("tracer_name.txt") else "SIL_rsi"

SHALLOW_ZONE_M = 3.0    # "very shallow": first 2-3 m
EPI_TOP_M = 5.0         # epilimnion sampled from here down to the halocline
BOTTOM_ZONE_M = 2.0     # hypolimnion when unstratified: bottom 2 m
DS_MIN = 0.05           # g/kg: minimum salinity jump across the halocline
GRAD_MIN = 0.02         # g/kg per m: minimum salinity gradient at the halocline
ROWS = ["shallow", "epilimnion", "hypolimnion"]
DRY_VALUE = -999.0      # written for salt/temp when the lake is dry / undefined (n_obs = 0).
                        # Never leave a field empty: pestpp's instruction file reads the CSV
                        # by position and an empty cell silently shifts the next columns in.


def read_final_profile(out_dir):
    for fn in ("output_all.nc", "output.nc"):
        p = os.path.join(out_dir, fn)
        if os.path.exists(p):
            break
    else:
        raise FileNotFoundError(f"no GLM output in {out_dir}")
    d = nc.Dataset(p)
    NS = np.atleast_1d(np.squeeze(d.variables["NS"][:])).astype(int)
    i = len(NS) - 1
    n = int(NS[i])
    get = lambda v: np.atleast_1d(np.squeeze(np.ma.filled(d.variables[v][i, :n], np.nan))).astype(float)
    z, salt, temp = get("z"), get("salt"), get("temp")   # bottom -> top, z = layer top height above bed
    tracer = get(TRACER_VAR) if TRACER_VAR in d.variables else np.full(n, np.nan)
    t_days = float(d.variables["time"][i]) / 24.0
    d.close()
    return dict(file=p, t_days=t_days, n=n, z=z, salt=salt, temp=temp, tracer=tracer)


def sample(prof):
    z, salt, temp, n, tracer = prof["z"], prof["salt"], prof["temp"], prof["n"], prof["tracer"]
    depth = float(z[-1]) if n else 0.0
    z_bot = np.concatenate(([0.0], z[:-1]))
    thick = z - z_bot
    centre_depth = depth - (z_bot + thick / 2.0)          # depth of layer centre below the surface
    meta = dict(lake_depth_m=round(depth, 4), n_layers=int(n), stratified=0, halocline_m=np.nan, n_obs=3)

    def zone_mean(mask, fallback_idx):
        if not mask.any():
            mask = np.zeros(n, bool); mask[fallback_idx] = True
        w = thick[mask]
        return (float(np.sum(salt[mask] * w) / np.sum(w)), float(np.sum(temp[mask] * w) / np.sum(w)),
                float(np.sum(centre_depth[mask] * w) / np.sum(w)),
                float(np.nanmax(tracer[mask])) if np.isfinite(tracer[mask]).any() else np.nan)

    rows = {}
    if n <= 1 or depth < SHALLOW_ZONE_M:
        # too shallow / unresolved: top layer and bottom layer only
        top, bot = n - 1, 0
        rows["shallow"] = (salt[top], temp[top], centre_depth[top], tracer[top])
        rows["epilimnion"] = rows["shallow"]
        rows["hypolimnion"] = (salt[bot], temp[bot], centre_depth[bot], tracer[bot])
        meta["n_obs"] = 2 if n > 1 else 1
        return rows, meta

    # --- stratification: sharpest salinity change between adjacent layer centres
    dz = np.diff(centre_depth[::-1])              # spacing between centres (top -> bottom), positive
    ds = np.diff(salt[::-1])                       # salinity change going downward (top -> bottom)
    grad = np.abs(ds) / np.where(dz > 0, dz, np.nan)
    halocline = None
    if n >= 2 and np.isfinite(grad).any():
        k = int(np.nanargmax(grad))                # interface index in top->bottom ordering
        if abs(ds[k]) >= DS_MIN and grad[k] >= GRAD_MIN:
            top_order = np.arange(n)[::-1]         # layer indices top -> bottom
            upper, lower = top_order[k], top_order[k + 1]
            halocline = float(depth - z_bot[upper])   # depth of the interface (bottom of the upper layer)
            meta.update(stratified=1, halocline_m=round(halocline, 4))

    rows["shallow"] = zone_mean(centre_depth <= SHALLOW_ZONE_M, n - 1)
    if halocline is not None:
        epi_top = EPI_TOP_M if halocline > EPI_TOP_M + 0.5 else SHALLOW_ZONE_M
        epi_mask = (centre_depth > epi_top) & (centre_depth <= halocline)
        # halocline within the shallow zone: the epilimnion is the shallow zone itself
        rows["epilimnion"] = zone_mean(epi_mask, upper)
        rows["hypolimnion"] = zone_mean(centre_depth > halocline, lower)
    else:
        epi_top = EPI_TOP_M if depth > EPI_TOP_M + BOTTOM_ZONE_M + 0.5 else SHALLOW_ZONE_M
        rows["epilimnion"] = zone_mean((centre_depth > epi_top) & (centre_depth <= depth - BOTTOM_ZONE_M),
                                       int(np.argmin(np.abs(centre_depth - depth / 2.0))))
        rows["hypolimnion"] = zone_mean(centre_depth > depth - BOTTOM_ZONE_M, 0)
    return rows, meta


def main():
    prof = read_final_profile(GLM_OUTPUT_DIR)
    rows, meta = sample(prof)
    df = pd.DataFrame(
        [(r, rows[r][2], rows[r][0], rows[r][1], rows[r][3]) for r in ROWS],
        columns=["obs", "depth_m", "salt", "temp", "tracer"],
    )
    for k, v in meta.items():
        df[k] = v
    if df[["salt", "temp"]].isna().any().any() or meta["lake_depth_m"] < 0.01:
        # dry or undefined lake: flag explicitly instead of NaN / empty cells
        df[["salt", "temp", "tracer"]] = DRY_VALUE
        df["n_obs"] = 0
        meta["n_obs"] = 0
    df["tracer"] = df["tracer"].fillna(DRY_VALUE)
    df.to_csv(OUT_CSV, index=False, float_format="%.6g", na_rep="-999")

    # Scalar lake observations over the WHOLE run from GLM's daily lake budget
    # (lake_all.csv = concatenation of the per-interval lake.csv files).
    scal = {"overflow_max_m3": DRY_VALUE, "overflow_total_m3": DRY_VALUE, "lake_level_max_m": DRY_VALUE}
    for fn in ("lake_all.csv", "lake.csv"):
        p = os.path.join(GLM_OUTPUT_DIR, fn)
        if os.path.exists(p):
            lk = pd.read_csv(p)
            if "Overflow Vol" in lk.columns:
                scal["overflow_max_m3"] = float(lk["Overflow Vol"].max())
                scal["overflow_total_m3"] = float(lk["Overflow Vol"].sum())
            if "Lake Level" in lk.columns:
                scal["lake_level_max_m"] = float(lk["Lake Level"].max())
            break
    pd.DataFrame({"name": list(scal), "value": list(scal.values())}).to_csv(
        "lake_scalar_obs.csv", index=False, float_format="%.6g", na_rep="-999")
    print("lake_scalar_obs.csv:", scal)
    print(f"lake_obs.csv from {prof['file']} at t={prof['t_days']:.1f} d: "
          f"depth={meta['lake_depth_m']} m, layers={meta['n_layers']}, stratified={meta['stratified']}, "
          f"halocline={meta['halocline_m']} m, n_obs={meta['n_obs']}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
