import argparse
import logging
import os

import flopy
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import interpolate
from typing import Optional, Tuple, Union

logger = logging.getLogger(__name__)

os.chdir(r"MF6model/modflow6model")

def _is_temperature_species(species: str) -> bool:
    return species.strip().lower() == "temp"


def _get_gwe_model(sim: flopy.mf6.MFSimulation) -> Optional[flopy.mf6.ModflowGwe]:
    for name in sim.model_names:
        m = sim.get_model(name)
        if isinstance(m, flopy.mf6.ModflowGwe):
            return m
    return None


def _transport_output_and_model(
    sim: flopy.mf6.MFSimulation, species: str
) -> Tuple[object, Union[flopy.mf6.ModflowGwe, flopy.mf6.ModflowGwt], bool]:
    """Return (output_accessor, transport_model, is_temperature).

    * ``temp`` → GWE + ``output.temperature()`` (model name is usually ``temp``).
    * Any other *species* → GWT named *species* + ``output.concentration()``.
    """
    if _is_temperature_species(species):
        try:
            gwe = sim.get_model(species)
        except Exception:
            gwe = _get_gwe_model(sim)
        if gwe is None:
            raise ValueError(
                "species 'temp' requires a GWE model (e.g. named 'temp') in the simulation."
            )
        if not isinstance(gwe, flopy.mf6.ModflowGwe):
            raise ValueError(
                f"Model {species!r} is not a GWE model; expected ModflowGwe for temperature."
            )
        return gwe.output.temperature(), gwe, True

    gwt = sim.get_model(species)
    if not isinstance(gwt, flopy.mf6.ModflowGwt):
        raise ValueError(
            f"Model {species!r} is not a GWT model; use species 'temp' for GWE temperature."
        )
    return gwt.output.concentration(), gwt, False


def interpolate_glm_to_mf6(
    z_gwf_mid: np.ndarray,
    z_lake: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Interpolate a GLM vertical profile onto MODFLOW 6 cell mid-point elevations.

    GLM uses a 1-D adaptive layer scheme (Lagrangian layers) while MODFLOW 6
    uses a fixed Eulerian grid.  This function maps GLM layer values onto the
    MODFLOW cell centres using piecewise-linear interpolation with extrapolation
    at the boundaries (to handle cases where the MODFLOW grid extends slightly
    above or below the active lake column).

    Parameters
    ----------
    z_gwf_mid : np.ndarray
        1-D array of MODFLOW cell mid-point elevations [m], ordered top to
        bottom (as returned by flopy's ``dis.botm`` arithmetic).
    z_lake : np.ndarray
        1-D array of GLM layer elevations [m], ordered bottom to top
        (as returned by :func:`get_z_glm_output`).
    values : np.ndarray
        1-D array of the variable values on the GLM grid, same length and
        ordering as *z_lake*.

    Returns
    -------
    np.ndarray
        1-D array of interpolated values at each MODFLOW cell mid-point,
        same length as *z_gwf_mid*.
    """
    interp_func = interpolate.interp1d(z_lake, values, fill_value="extrapolate")
    return interp_func(z_gwf_mid)


def lak_data_conn_update(ws_mf6: str) -> Optional[pd.DataFrame]:
    """Build an enriched LAK connection table from a MODFLOW 6 simulation on disk.

    Loads the simulation with flopy, extracts the LAK ``connectiondata``
    array, and augments it with derived geometry columns:

    * ``l``, ``c``, ``r`` — layer, mf6-row, mf6-col indices (unpacked from
      ``cellid`` which is stored as (layer, row, col) in MODFLOW 6 DIS).
    * ``lake_layer`` — the aquifer layer index associated with each connection.
      For horizontal connections this equals ``l``; for vertical connections
      it is ``l - 1`` (the cell directly below the lake bed).
    * ``top_lake_layer``, ``bottom_lake_layer`` — top and bottom elevations [m]
      of the aquifer cell containing the connection, used to compute the
      representative depth.
    * ``depth_link`` — elevation [m above model datum] of the connection
      mid-point, used for vertical interpolation of GLM profiles.  For
      horizontal connections this is the mid-point of the cell face; for
      vertical connections it is the bottom elevation of the lake bed cell.
    * ``elev_link`` — copy of ``depth_link`` before the datum shift.

    Parameters
    ----------
    ws_mf6 : str
        Path to the MODFLOW 6 simulation workspace (directory containing the
        ``.nam`` file).

    Returns
    -------
    pd.DataFrame or None
        Enriched connection table, or ``None`` if the simulation has no LAK
        package.
    """
    sim = flopy.mf6.MFSimulation.load(
        exe_name="mf6",
        sim_ws=ws_mf6,
        verbosity_level=0,
    )

    gwf = sim.get_model(sim.model_names[0])

    lak = gwf.get_package("lak")
    if lak is None:
        return None

    data_conn = pd.DataFrame(
        lak.connectiondata.get_data(),
        columns=[
            "ifno", "iconn", "cellid", "claktype", "bedleak",
            "belev", "telev", "connlen", "connwidth",
        ],
    )

    # Unpack (layer, row, col) tuples stored in cellid.
    # MODFLOW 6 DIS cellid order is (layer, row, col) → l, c, r.
    data_conn["l"], data_conn["c"], data_conn["r"] = zip(*data_conn["cellid"])

    # Assign the aquifer layer associated with each connection:
    #   - horizontal: the lake cell *is* in layer l
    #   - vertical  : the aquifer cell is one layer below the lake bed (l - 1)
    data_conn.loc[data_conn["claktype"] == "horizontal", "lake_layer"] = data_conn["l"]
    data_conn.loc[data_conn["claktype"] == "vertical",   "lake_layer"] = data_conn["l"] - 1
    data_conn = data_conn.astype({"lake_layer": int})

    # Extract the top and bottom elevations of the aquifer cell at each layer,
    # using only horizontal connections (which carry the cell face elevations).
    layer_elevations = (
        data_conn.loc[data_conn["claktype"] == "horizontal"]
        .drop_duplicates(subset=["l"])[["lake_layer", "telev", "belev"]]
    )

    data_conn = data_conn.merge(
        layer_elevations,
        on="lake_layer",
        how="left",
        suffixes=("", "_aux"),
    )
    data_conn["top_lake_layer"]    = data_conn["telev_aux"]
    data_conn["bottom_lake_layer"] = data_conn["belev_aux"]
    data_conn.drop(columns=["telev_aux", "belev_aux"], inplace=True)

    # Compute the representative depth of each connection:
    #   horizontal → cell mid-point: (top + bottom) / 2
    #   vertical   → bottom elevation of the lake bed cell (i.e. the leakage plane)
    mask_h = data_conn["claktype"] == "horizontal"
    mask_v = data_conn["claktype"] == "vertical"

    data_conn.loc[mask_h, "depth_link"] = (
        (data_conn.loc[mask_h, "top_lake_layer"] + data_conn.loc[mask_h, "bottom_lake_layer"]) / 2
    )
    data_conn.loc[mask_v, "depth_link"] = data_conn.loc[mask_v, "bottom_lake_layer"]

    # Store the absolute elevation before shifting to depth above datum.
    data_conn["elev_link"] = data_conn["depth_link"]

    # Shift depth_link so that zero corresponds to the deepest lake bed
    # (minimum non-zero belev), making it consistent with GLM's depth axis.
    datum = data_conn.loc[data_conn["belev"] != 0, "belev"].min()
    data_conn["depth_link"] -= datum

    return data_conn


def _nearest_idx(arr: np.ndarray, value: float) -> int:
    """Return the index of the element in *arr* closest to *value*."""
    return int(np.argmin(np.abs(arr - value)))


def plot_cross_section(
    mf6_workspace: str,
    glm_output_folder: str,
    species: str,
    days: float,
    cross_section_row: int = 34,
) -> plt.Figure:
    """Plot a cross-section with GLM values substituted into MODFLOW 6 lake cells.

    Parameters
    ----------
    mf6_workspace : str
        Path to the MODFLOW 6 simulation workspace.
    glm_output_folder : str
        Folder containing ``output_all.nc`` and ``lake_all.csv`` from GLM.
    species : str
        Selects both the MF6 transport model and the GLM NetCDF variable.
        Use ``"salt"`` for GWT concentration + variable ``salt``; use ``"temp"``
        for GWE temperature + variable ``temp``.
    days : float
        Simulation day to plot.  Negative values use Python-style indexing
        into the list of MODFLOW saved steps (e.g. ``-1`` = last step).
    cross_section_row : int
        MODFLOW row index at which to draw the cross section (0-based).
    """
    sim = flopy.mf6.MFSimulation.load(
        exe_name="mf6",
        sim_ws=mf6_workspace,
        verbosity_level=0,
    )
    logger.info("Model names: %s", sim.model_names)

    gwf = sim.get_model(sim.model_names[0])
    field_obj, _trans_model, is_temperature = _transport_output_and_model(sim, species)

    # Grid dimensions
    nlay = gwf.dis.nlay.data
    botm = gwf.dis.botm.array

    # ------------------------------------------------------------------ #
    # MODFLOW: find the saved step nearest to the requested day           #
    # ------------------------------------------------------------------ #
    mf6_times = np.array(field_obj.get_times())   # simulation days
    kstpkper  = field_obj.get_kstpkper()

    if days < 0:
        # Negative → Python-style index into the saved-step list.
        mf6_idx = len(mf6_times) + int(days)
        mf6_idx = max(0, min(mf6_idx, len(mf6_times) - 1))
        days    = float(mf6_times[mf6_idx])
    else:
        mf6_idx = _nearest_idx(mf6_times, days)

    mf6_day = float(mf6_times[mf6_idx])
    _kind = "temperature" if is_temperature else "concentration"
    print(f"MF6 ({_kind}):  requested {days:.1f} d → nearest saved index {mf6_idx}, "
          f"totim={mf6_day:.1f} d  {kstpkper[mf6_idx]}")

    conc = field_obj.get_data(kstpkper=kstpkper[mf6_idx])

    lak = gwf.get_package("LAK")
    if lak is None:
        raise ValueError("No lake package found in model")

    # Minimum horizontal-connection bottom elevation (used as datum for GLM depth axis).
    lake_connections = lak.connectiondata.get_data()
    bot = float(
        lake_connections["belev"][lake_connections["claktype"] == "horizontal"].min()
    )

    # Build enriched connection table with depth_link for interpolation.
    data_conn = lak_data_conn_update(mf6_workspace)

    # ------------------------------------------------------------------ #
    # GLM NC: find the record nearest to the requested day               #
    # The NC time variable is in hours since the simulation start date.  #
    # ------------------------------------------------------------------ #
    glm_nc_file = os.path.join(glm_output_folder, "output_all.nc")
    if not os.path.exists(glm_nc_file):
        raise FileNotFoundError(f"GLM output file not found: {glm_nc_file}")

    with nc.Dataset(glm_nc_file, "r") as ds:
        if "z" not in ds.variables:
            raise ValueError("Variable 'z' not found in GLM output")

        # Time axis: hours → days.
        glm_time_days = np.array(ds.variables["time"][:]) / 24.0
        glm_idx = _nearest_idx(glm_time_days, days)
        glm_day = float(glm_time_days[glm_idx])
        print(f"GLM NC: requested {days:.1f} d → nearest index {glm_idx}, "
              f"time={glm_day:.1f} d")

        z_var = ds.variables["z"]
        if species not in ds.variables:
            raise ValueError(
                f"GLM NetCDF has no variable {species!r}; "
                f"available keys include {sorted(ds.variables.keys())!r}"
            )
        glm_var = ds.variables[species]

        if z_var.ndim == 4:
            z_lake   = np.ma.compressed(z_var[glm_idx, :, 0, 0])
            glm_conc = np.ma.compressed(glm_var[glm_idx, :, 0, 0])
        else:
            z_lake   = np.ma.compressed(z_var[:, 0, 0])
            glm_conc = np.ma.compressed(glm_var[:, 0, 0])

    _glm_label = "Temperature (°C)" if is_temperature else "Salt (mg/L)"
    # Print GLM vertical profile (bottom → top).
    print(f"\n{'─'*44}")
    print(f"  GLM profile ({species}) at day {glm_day:.1f} d  ({len(z_lake)} layers)")
    print(f"  {'Elevation (m)':>14}  {_glm_label:>12}")
    print(f"  {'─'*14}  {'─'*12}")
    for z, s in zip(z_lake, glm_conc):
        print(f"  {z:>14.3f}  {s:>12.4f}")
    print(f"{'─'*44}\n")

    # Interpolate GLM vertical profile onto the depth of every lake connection.
    interpolated_conc = interpolate_glm_to_mf6(
        data_conn["depth_link"].values, z_lake, glm_conc
    )
    glm_interp_col = f"{species}_interp"
    data_conn[glm_interp_col] = interpolated_conc

    # ------------------------------------------------------------------ #
    # Read GLM lake stage                                                  #
    # ------------------------------------------------------------------ #
    for csv_name in ("lake_all.csv", "lake.csv"):
        glm_csv = os.path.join(glm_output_folder, csv_name)
        if os.path.exists(glm_csv):
            break
    else:
        raise FileNotFoundError(
            f"GLM lake CSV file not found in {glm_output_folder}"
        )

    lake_df = pd.read_csv(glm_csv)

    # Each row is one day's end-of-day record; row 0 = end of day 1.
    # Build a days array so we can use the same nearest-lookup approach.
    csv_days = np.arange(1, len(lake_df) + 1, dtype=float)
    csv_idx  = _nearest_idx(csv_days, days)
    csv_day  = float(csv_days[csv_idx])
    print(f"GLM CSV: requested {days:.1f} d → row {csv_idx} (day {csv_day:.1f})")

    if "Lake Level" in lake_df.columns:
        lake_stage = float(lake_df["Lake Level"].iloc[csv_idx])
    elif "lake_level" in lake_df.columns:
        lake_stage = float(lake_df["lake_level"].iloc[csv_idx])
    else:
        raise ValueError("Lake level column not found in GLM CSV file")

    # ------------------------------------------------------------------ #
    # Build GLM interpolation function (elevation above lake-bottom datum
    # → salinity).  z_lake is in GLM's depth-above-bottom coordinate;
    # the same datum (bot) was already used to compute depth_link.
    # ------------------------------------------------------------------ #
    interp_func = interpolate.interp1d(z_lake, glm_conc, fill_value="extrapolate")
    top_array   = gwf.dis.top.array          # (nrow, ncol)
    idomain     = gwf.dis.idomain.array      # (nlay, nrow, ncol); None if not set
    if idomain is None:
        idomain = np.ones(conc.shape, dtype=int)

    # lake_stage + bot = absolute water-surface elevation (lake_stage from
    # GLM CSV is elevation above the lake-bottom datum = bot).
    abs_lake_stage = lake_stage + bot

    # ---- Pass 1: boundary connection cells from data_conn ---------------
    # data_conn columns: l = MODFLOW layer, c = MODFLOW row, r = MODFLOW col
    cell_salt = (
        data_conn.groupby(["l", "c", "r"])[glm_interp_col]
        .mean()
        .reset_index()
    )
    for _, row in cell_salt.iterrows():
        lay    = int(row["l"])
        mf_row = int(row["c"])
        mf_col = int(row["r"])
        cell_bot = float(botm[lay, mf_row, mf_col])
        if cell_bot < abs_lake_stage:
            conc[lay, mf_row, mf_col] = float(row[glm_interp_col])

    # ---- Pass 2: inactive interior lake cells (idomain == 0) ------------
    # In MODFLOW 6 LAK models the cells inside the lake footprint are set
    # to idomain=0; transport output there is often 1e30 (inactive sentinel)
    # which plot_array masks → blank patch.  Fill them with the GLM profile.
    for lay in range(conc.shape[0]):
        cell_top_arr = top_array if lay == 0 else botm[lay - 1]
        for mf_row in range(conc.shape[1]):
            for mf_col in range(conc.shape[2]):
                if int(idomain[lay, mf_row, mf_col]) != 0:
                    continue
                cell_bot = float(botm[lay, mf_row, mf_col])
                if cell_bot >= abs_lake_stage:
                    continue
                cell_top = float(cell_top_arr[mf_row, mf_col])
                cell_mid = (cell_top + cell_bot) / 2.0
                depth    = cell_mid - bot          # height above lake-bottom datum
                conc[lay, mf_row, mf_col] = float(interp_func(depth))

    # ------------------------------------------------------------------ #
    # Plot                                                                 #
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(12, 6))

    pxs = flopy.plot.PlotCrossSection(
        model=gwf,
        ax=ax,
        line={"row": cross_section_row},
    )

    pxs.plot_grid(linewidth=0.1)

    strtArray = pxs.plot_array(
        conc,
        masked_values=[1e30],
        alpha=0.7,
        cmap="viridis",
        # vmin=,
    )

    pxs.plot_bc("LAK", color="black", linewidth=0.5, alpha=1)

    head = gwf.output.head().get_data(kstpkper=kstpkper[mf6_idx])
    wt_x, wt_elev = [], []
    for col in range(head.shape[2]):
        col_vals = head[:, cross_section_row, col]
        valid = col_vals[np.abs(col_vals) < 1e29]
        if len(valid) > 0:
            wt_elev.append(float(valid[0]))
            wt_x.append(col)
    if wt_elev:
        xs_x = [pxs.xcenters[j] for j in wt_x]
        ax.plot(xs_x, wt_elev, color="blue", linewidth=1.0,
                label="Water table", zorder=5)

    cbar = plt.colorbar(strtArray, ax=ax)
    if is_temperature:
        cbar.set_label("Temperature (°C)")
    elif species.lower() == "salt":
        cbar.set_label("Salinity (mg/L)")
    else:
        cbar.set_label(f"{species}")

    ax.set_ylabel("Elevation (m)")
    ax.set_xlabel("Distance (m)")
    ax.set_title(
        f"Cross section — row {cross_section_row}, "
        f"day {days:.0f}  (MF6: {mf6_day:.0f} d | GLM: {glm_day:.0f} d)"
    )
    if wt_elev:
        ax.legend(loc="best")
    plt.grid(False)  # Removes the grid
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description=(
            "Plot a MODFLOW 6 cross-section with GLM fields merged into lake cells. "
            "--species selects the GWT/GWE model and the GLM NetCDF variable "
            "(e.g. salt, temp)."
        )
    )
    parser.add_argument(
        "--mf6-workspace", default=".",
        help="MODFLOW 6 simulation workspace (default: current directory)",
    )
    parser.add_argument(
        "--glm-output-folder",
        default="../../GLMmodel/GLM_tropical/output",
        help="Folder containing output_all.nc and lake_all.csv from GLM",
    )
    parser.add_argument(
        "--species", default="salt",
        help=(
            "MF6 + GLM field: GWT model name and NetCDF variable (e.g. salt), "
            "or 'temp' for GWE temperature and NetCDF variable 'temp' (default: salt)"
        ),
    )
    parser.add_argument(
        "--days", type=float, default=-1.0,
        help=(
            "Simulation day to plot.  Each dataset is snapped to its nearest "
            "saved record.  Negative values index from the end of the MODFLOW "
            "saved-step list (e.g. -1 = last step).  Default: -1."
        ),
    )
    parser.add_argument(
        "--row", type=int, default=34,
        help="MODFLOW row index for the cross section (0-based, default: 34)",
    )
    parser.add_argument(
        "--output", default="cross_section.png",
        help="Output image file (default: cross_section.png)",
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="Figure DPI (default: 150)",
    )
    args = parser.parse_args()

    fig = plot_cross_section(
        mf6_workspace=args.mf6_workspace,
        glm_output_folder=args.glm_output_folder,
        species=args.species,
        days=args.days,
        cross_section_row=args.row,
    )
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved → {args.output}")
