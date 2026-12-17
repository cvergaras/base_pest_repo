import os
import warnings
import numpy as np
import pandas as pd
import pyemu
import flopy
from scipy.ndimage import binary_erosion

# Open files UCN
sim = flopy.mf6.MFSimulation.load(
    sim_ws="MF6model/modflow6model", 
    exe_name="mf6",
)

nameHead = "gwf_tropical"
nametrsp_dens = "dens_teos_10"
nametrsp_temp = "temp"
nametrsp = "salt"

conc_obj_path = "MF6model/modflow6model" #change to actual location

#gwt = sim.get_model(nametrsp)
gwf = sim.get_model(nameHead)

t = gwf.output.head().get_times()
h_pre = gwf.output.head().get_data(totim=t[-1])
h2 = np.ma.masked_equal(h_pre, 1e30)
vmin, vmax = h2.min(), h2.max()

concObj = flopy.utils.HeadFile(os.path.join(conc_obj_path, nametrsp + '.ucn'), text='CONCENTRATION')
t_c = concObj.get_times()
conc_t = concObj.get_data(totim=t_c[-1])
conc_tm = np.ma.masked_equal(conc_t, 1e30)

A = conc_tm
normal = 1.5

dis = gwf.get_package("dis")
#%% Create zones based on lake
parameters = (
    pd.read_csv(
        "Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)

circle = False
rectangle = False
oval = True
delr = dis.delr.array
delc = dis.delc.array
nlay, nrow, ncol = int(dis.nlay.get_data()), int(dis.nrow.get_data()), int(dis.ncol.get_data())
lay_max_pit = int(parameters.loc["Lay_max_pit"])

if circle:
    r = float(parameters.loc["radius"])
    k = 0
    Lx = delr.sum()
    Ly = delc.sum()
    x0 = Lx / 2.0
    y0 = Ly / 2.0
    # cell-centre coordinates
    xcenters = np.cumsum(delr) - delr / 2.0
    ycenters = np.cumsum(delc) - delc / 2.0
    # make 2D grids of cell centres
    X, Y = np.meshgrid(xcenters, ycenters)
    # circular zone radius

    # boolean mask for cells inside the circle
    circle_mask = (X - x0) ** 2 + (Y - y0) ** 2 <= r ** 2

    print(circle_mask.shape)  # (nrow, ncol)
    print(circle_mask.sum())  # number of cells in the circular zone

    zone = np.full((nlay, nrow, ncol), 1, dtype=int)

    current_mask = circle_mask.copy()
if oval:
    a = float(parameters.loc["a_oval"])
    b = float(parameters.loc["b_oval"])
    k = 0

    Lx = delr.sum()
    Ly = delc.sum()

    x0 = Lx / 2.0
    y0 = Ly / 2.0

    # cell-centre coordinates
    xcenters = np.cumsum(delr) - delr / 2.0
    ycenters = np.cumsum(delc) - delc / 2.0

    # make 2D grids of cell centres
    X, Y = np.meshgrid(xcenters, ycenters)

    # ellipse mask
    ellipse_mask = (
            ((X - x0) / (a / 2.0)) ** 2
            + ((Y - y0) / (b / 2.0)) ** 2
            <= 1.0
    )

    zone = np.full((nlay, nrow, ncol), 1, dtype=int)

    current_mask = ellipse_mask.copy()


if rectangle:
    k = 0
    Lx = delr.sum()
    Ly = delc.sum()
    x0 = Lx / 2.0
    y0 = Ly / 2.0
    # cell-centre coordinates
    xcenters = np.cumsum(delr) - delr / 2.0
    ycenters = np.cumsum(delc) - delc / 2.0
    # make 2D grids of cell centres
    X, Y = np.meshgrid(xcenters, ycenters)

    rectangle_mask = (
            (np.abs(X - x0) <= a / 2) &
            (np.abs(Y - y0) <= b / 2)
    )

    zone = np.full((nlay, nrow, ncol), 1, dtype=int)

    current_mask = rectangle_mask.copy()

for lay in range(k, min(lay_max_pit, nlay)):
    zone[lay, current_mask] = 0
    if (lay - k) % 2 == 1:
        current_mask = binary_erosion(current_mask)

lake_map = np.ma.masked_where(zone > 0, zone)



# defining zones to find outflow
bounds = [6000, 7000, 9000]

xzone = np.digitize(xcenters, bounds)

zgroup = np.zeros(nlay, dtype=int)

zgroup[0] = 0          # first layer
zgroup[1:lay_max_pit] = 1       # layer 2 to LM
zgroup[lay_max_pit:] = 2        # LM+1 to bottom

# Combine horizontal and vertical zoning
zone_obs = np.empty((nlay, nrow, ncol), dtype=int)

for k in range(nlay):
    zone_obs[k, :, :] = xzone[np.newaxis, :] + 1 + 4 * zgroup[k]

matrix_obs = zone_obs*zone

#%%
obs = np.zeros(12)

for i in range(12):
    # A zone can contain no cells for some pit geometries (small Radius / large
    # Lay_max_pit); max() on an empty selection raised ValueError and failed the
    # whole realisation in sweep hpc_30686987.
    _sel = A[matrix_obs == i + 1]
    # AGREED metric: peak salinity in the zone RELATIVE TO BACKGROUND,
    #     max(concentration) / background     (dimensionless; 1.0 = at background)
    # This previously stored max(|concentration - background|), an absolute
    # deviation, which (a) carries concentration units so it is not comparable
    # across sites/backgrounds, and (b) takes the absolute value, so a zone that
    # FRESHENED by 0.5 scored identically to one that SALINISED by 0.5 -- the
    # opposite outcome for a salinisation risk. Empty zones score 1.0 (= at
    # background, i.e. no salinisation), not 0.0, which under a ratio metric
    # would mean "fully fresh" and read as the most extreme value in the set.
    # Same NaN exposure as the tracer below: a zone can hold cells whose
    # concentration is not finite, and a single `nan` in the CSV makes
    # pestpp-swp discard the entire (otherwise complete) realisation.
    _v = (max(_sel) / normal) if _sel.size else 1.0
    obs[i] = _v if np.isfinite(_v) else 1.0

np.savetxt("zone_max_alt.csv", obs, delimiter=",")

#%% Tracer (AED SIL_rsi, released from the flooded pit-wall sediment zones):
# actual maximum concentration per aquifer zone, no background subtraction.
#TRACER_NAME = open("tracer_name.txt").read().strip() if os.path.exists("tracer_name.txt") else "SIL_rsi"
#trcObj = flopy.utils.HeadFile(os.path.join(conc_obj_path, TRACER_NAME + ".ucn"), text="CONCENTRATION")
#t_t = trcObj.get_times()
#trc = np.ma.masked_equal(trcObj.get_data(totim=t_t[-1]), 1e30)
#obs_trc = np.full(12, -999.0)          # -999 = zone has no active cells (never leave a field empty for PEST)
#for i in range(12):
#    sel = trc[matrix_obs == i + 1]
#    if sel.count() > 0:
#        v = float(sel.max())
        # A zone can hold active cells whose tracer value is still NaN (the GWT
        # field is not finite everywhere -- typically the dry/degenerate cells of
        # a lake that never filled). The count()>0 guard above does NOT catch
        # that, so `nan` reached the CSV and pestpp-swp aborted the whole
        # realisation while parsing it:
        #   InstructionFile error ... casting 'nan' to double yielded denormal
        #   value ... -> run failed
        # In sweep 30732976 this discarded 122 of 169 failures -- runs that had
        # completed the full coupled simulation and written every other
        # observation. Fall back to the same -999 sentinel used for empty zones.
#        obs_trc[i] = v if np.isfinite(v) else -999.0
#np.savetxt("zone_max_tracer.csv", obs_trc, delimiter=",")


#%% Water table per horizontal aquifer zone (x-bands 1-4, pit columns excluded),
# final coupled state divided by the PRE-MINING steady state used as the
# initial condition of tropical_pre.py (PreMining, end of stress period 1).
def water_table(head, botm, top=None):
    """Head of the uppermost cell that is valid (|h|<1e29) and wet (h > cell bottom).

    If `top` (ground surface, per column) is given the result is CLIPPED to it:
    any cell whose computed head sits above ground reports ground level instead.

    Why: the domain has no distributed discharge boundary -- the only outlet is
    the CHD ~6 km downstream -- so all recharge must be driven laterally and the
    steady-state head rises as R/K. In v4 that put the pre-mining water table
    above ground in 70% of realisations of x-band 1 (median 22.8 m, p90 166 m,
    max 449 m). Physically those are groundwater DISCHARGE areas: the excess
    would leave as seepage/runoff, which this model does not route. Reporting
    ground level there is the correct statement of what the model can say.

    This matters beyond tidiness. The unclipped excess scales as R/K, so it is
    largest exactly where k_md is smallest -- and k_md is the top-ranked
    parameter for large_drawdown (perm. importance 0.217) and
    aquifer_salinisation (0.180). Left unclipped the artefact is structured
    along the dominant axis of the sensitivity analysis, so it biases the
    ranking rather than merely adding scatter.

    NOTE this clips the OBSERVATION only. The MF6 head field itself is
    unchanged, so the coupled simulation still starts from the unclipped
    pre-mining heads (an EVTA package that did suppress them was trialled and
    removed by decision -- see tropical_pre.py).
    """
    nlay_, nrow_, ncol_ = head.shape
    wt = np.full((nrow_, ncol_), np.nan)
    for k in range(nlay_):
        valid = (np.abs(head[k]) < 1e29) & (head[k] > botm[k]) & np.isnan(wt)
        wt[valid] = head[k][valid]
    for k in range(nlay_):  # fallback: uppermost valid head even if below its bottom
        valid = (np.abs(head[k]) < 1e29) & np.isnan(wt)
        wt[valid] = head[k][valid]
    if top is not None:
        above = np.isfinite(wt) & (wt > top)
        wt = np.where(above, top, wt)
        water_table.n_clipped = int(above.sum())
        water_table.n_finite = int(np.isfinite(wt).sum())
    return wt

botm_arr = dis.botm.array
top_arr = dis.top.array                                          # ground surface per column
wt_final = water_table(h_pre, botm_arr, top_arr)
n_clip_final = getattr(water_table, "n_clipped", 0)
pre_hds = flopy.utils.HeadFile(os.path.join("PreMining", "gwf_tropical.hds"))
h_premining = pre_hds.get_data(totim=pre_hds.get_times()[0])   # t = 1 d: pre-mining steady state
wt_pre = water_table(h_premining, botm_arr, top_arr)
n_clip_pre = getattr(water_table, "n_clipped", 0)
print(f"water table clipped to ground level: {n_clip_pre} cells pre-mining, "
      f"{n_clip_final} cells final (of {wt_pre.size} columns)")
not_pit = zone[0] > 0                                            # exclude pit columns
xz = xzone[np.newaxis, :] + np.zeros((nrow, 1), dtype=int)       # x-band index per column (0..3)
ratio = np.full(4, -999.0); drawdown = np.full(4, -999.0); levels = []
for b_ in range(4):
    sel = not_pit & (xz == b_) & np.isfinite(wt_final) & np.isfinite(wt_pre)
    mf, mp = (float(wt_final[sel].mean()), float(wt_pre[sel].mean())) if sel.any() else (np.nan, np.nan)
    if sel.any() and abs(mp) > 1e-9:
        ratio[b_] = mf / mp
    # Drawdown (pre - post) is the datum-independent mining impact: positive means
    # mining lowered the water table. Both terms are now CLIPPED to ground level
    # (see water_table above), so where the pre-mining water table was above
    # ground this reads as "how far below ground did mining pull it", and a
    # discharge area that stays a discharge area correctly scores 0. The ratio mf/mp divides two elevations taken
    # from an arbitrary datum, so it flips sign whenever pre/post straddle zero
    # (29% of zone-values in sweep hpc_30686987) and diverges as mp -> 0.
    if sel.any() and np.isfinite(mf) and np.isfinite(mp):
        drawdown[b_] = mp - mf
    levels.append((b_ + 1, int(sel.sum()), mf, mp, drawdown[b_], ratio[b_]))
# Final safety net: pestpp-swp aborts a realisation on ANY non-finite value in
# an observation file, so scrub NaN/inf to the -999 sentinel before writing.
# These arrays are seeded with -999 but mf/mp can still be NaN when a zone has
# no finite water table.
ratio = np.where(np.isfinite(ratio), ratio, -999.0)
drawdown = np.where(np.isfinite(drawdown), drawdown, -999.0)
np.savetxt("zone_wt_ratio.csv", ratio, delimiter=",")
np.savetxt("zone_wt_drawdown.csv", drawdown, delimiter=",")
np.savetxt("zone_wt_levels.csv", levels, delimiter=",")
#pd.DataFrame(
#    levels,
#    columns=["xzone", "ncells", "wt_final_mean_m", "wt_premining_mean_m", "drawdown_m", "ratio"],
#).to_csv("zone_wt_levels.csv", index=False, float_format="%.6g", na_rep="-999")
print("water table drawdown per x-zone (m):", np.round(drawdown, 3).tolist())
print("water table ratio per x-zone:", np.round(ratio, 4).tolist())
