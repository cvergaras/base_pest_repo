"""LAK stage-area-volume table (TAB6) built from the pit geometry.

MODFLOW 6 computes a stage-volume relation for a LAK package from its vertical
connections: the surface area at a stage is the summed area of every connected
column whose lake floor (top of the connected cell) lies at or below the stage.
That relation is a staircase, one step per distinct floor elevation. It is only
printed to the .lst after MF6 has run, so it is rebuilt here from the grid and
the connection data, and written as a TAB6 file *before* the first MF6 run.

clarena reads a LAK TAB6 table in preference to the .lst staircase (and then
skips its own area smoothing), so the same table defines the GLM morphometry
(&morphometry H, A) and MF6's stage-volume relation. Both models then share one
bathymetry, and no water is created or lost when the pre-mining stage is
handed to the coupled run.

The staircase is smoothed with a moving average over ``smooth_width`` metres.
Padding with the edge values keeps the area at the floor and at the rim
unchanged, and a symmetric average leaves the volume at the layer boundaries
unchanged to within the table resolution.
"""
import numpy as np

TAB_FILENAME = "pit_lak.tab"


def vertical_floors(top, botm, delr, delc, lak_conn):
    """Floor elevation and area of every vertical LAK connection.

    The connected cell sits directly below the lake, so the lake floor in that
    column is the top of the connected cell.
    """
    floors, areas = [], []
    for conn in lak_conn:
        cellid, ctype = conn[2], str(conn[3]).lower()
        if ctype != "vertical":
            continue
        k, i, j = (int(c) for c in cellid)
        floors.append(float(top[i, j] if k == 0 else botm[k - 1, i, j]))
        areas.append(float(delr[j] * delc[i]))
    if not floors:
        raise ValueError("no vertical LAK connections: cannot build a bathymetry table")
    return np.array(floors), np.array(areas)


def staircase_area(floors, areas, stages):
    """MF6 surface area at each stage (step function of the connection floors)."""
    order = np.argsort(floors)
    f, cum = floors[order], np.cumsum(areas[order])
    # MF6 counts a column once the stage is above its floor; the one exception
    # is the lowest floor, which counts from the first table row.
    s = np.asarray(stages, dtype=float)
    idx = np.searchsorted(f, s, side="left")
    first = s <= f[0]
    idx = np.where(first, np.searchsorted(f, f[0], side="right"), idx)
    return np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0)


def _smooth(z_fine, a_fine, width):
    """Centred moving average of ``a_fine`` over ``width`` m, edge-padded."""
    dz = z_fine[1] - z_fine[0]
    n = max(int(round(width / dz)), 1)
    if n % 2 == 0:
        n += 1
    if n == 1:
        return a_fine.copy()
    pad = n // 2
    p = np.pad(a_fine, pad, mode="edge")
    c = np.concatenate([[0.0], np.cumsum(p)])
    return (c[n:] - c[:-n]) / n


def build_table(top, botm, delr, delc, lak_conn, nrows=181, smooth_width=3.0,
                top_stage=None, fine_dz=0.02):
    """Return (stage, volume, sarea) arrays for the LAK TAB6 table.

    Parameters
    ----------
    top, botm, delr, delc : grid arrays (``dis.top``, ``dis.botm``, ...).
    lak_conn : LAK connection data as returned by ``get_lak_connections``.
    nrows : number of table rows from the pit floor to ``top_stage``.
    smooth_width : moving-average width in metres (0 keeps the raw staircase).
    top_stage : highest stage in the table; default the grid top over the pit.
    """
    floors, areas = vertical_floors(top, botm, delr, delc, lak_conn)
    z0 = float(floors.min())
    if top_stage is None:
        top_stage = float(max(top[0, 0], z0 + 1.0)) if np.ndim(top) else float(top)
    if top_stage <= z0:
        raise ValueError(f"top stage {top_stage} not above the pit floor {z0}")

    n_fine = int(np.ceil((top_stage - z0) / fine_dz)) + 1
    z_fine = np.linspace(z0, top_stage, n_fine)
    a_fine = staircase_area(floors, areas, z_fine)
    if smooth_width and smooth_width > 0:
        a_fine = _smooth(z_fine, a_fine, smooth_width)

    stage = np.linspace(z0, top_stage, nrows)
    sarea = np.interp(stage, z_fine, a_fine)
    # same trapezoid rule clarena uses when it rewrites the table from GLM H, A,
    # so MF6 and GLM integrate the identical (stage, area) rows
    volume = np.concatenate(
        [[0.0], np.cumsum(0.5 * (sarea[1:] + sarea[:-1]) * np.diff(stage))]
    )
    return stage, volume, sarea


def staircase_volume(top, botm, delr, delc, lak_conn, stages):
    """Exact MF6 stage-volume of the raw staircase (for checking the table)."""
    floors, areas = vertical_floors(top, botm, delr, delc, lak_conn)
    order = np.argsort(floors)
    f, a = floors[order], areas[order]
    stages = np.asarray(stages, dtype=float)
    vol = np.zeros_like(stages)
    for fi, ai in zip(f, a):
        vol += ai * np.clip(stages - fi, 0.0, None)
    return vol


def write_table_package(lak, stage, volume, sarea, filename=TAB_FILENAME):
    """Attach the table to a flopy ``ModflowGwflak`` package as TAB6."""
    import flopy

    rec = np.rec.fromarrays([stage, volume, sarea], names=["stage", "volume", "sarea"])
    flopy.mf6.ModflowUtllaktab(
        lak, nrow=len(stage), ncol=3, table=rec, filename=filename, parent_file=lak,
    )
    lak.ntables = 1
    lak.tables = [(0, filename)]
