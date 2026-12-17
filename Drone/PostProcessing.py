import os
import warnings
import numpy as np
import pandas as pd
import pyemu
import flopy
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt
import netCDF4 as nc
from matplotlib import colormaps

#path_main = "Drone_new/Drone_new"
path = os.path.join("MF6model/modflow6model")
preHead = os.path.join("PreMining")
# Open files UCN
sim = flopy.mf6.MFSimulation.load(
    sim_ws=path,  # "modflow6model", #change to modflow6model once it ran
    exe_name="mf6",
)

nameHead = "gwf_tropical"
nametrsp_dens = "dens_teos_10"
nametrsp_temp = "temp"
nametrsp = "salt"


conc_obj_path = path  # change to actual location

gwf = sim.get_model(nameHead)
gwt = sim.get_model(nametrsp)

t = gwf.output.head().get_times()
h_pre = gwf.output.head().get_data(totim=t[-1])
h_end = np.ma.masked_equal(h_pre, 1e30)
hmin, hmax = h_end.min(), h_end.max()

head_stst = flopy.utils.HeadFile(os.path.join(preHead, nameHead + '.hds'), text='HEAD')
t_h = head_stst.get_times()
h_0 = head_stst.get_data(totim=t_h[0])

concObj = flopy.utils.HeadFile(os.path.join(conc_obj_path, nametrsp + '.ucn'), text='CONCENTRATION')
t_c = concObj.get_times()
conc_t = concObj.get_data(totim=t_c[-1])
conc_tm = np.ma.masked_equal(conc_t, 1e30)
conc_plume = np.ma.masked_greater(conc_tm, 1.49)
vmin, vmax = conc_tm.min(), conc_tm.max()

H = h_pre - h_0
A = conc_tm
normal = 1.5

dis = gwf.get_package("dis")

#%% Salinity
nc_file = os.path.join("GLMmodel/GLM_tropical/output/output_all.nc")
# %% Create zones based on lake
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
lay_max_pit = 10#int(parameters.loc["Lay_max_pit"])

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
    a = 1000#float(parameters.loc["a_oval"])
    b = 1000#float(parameters.loc["b_oval"])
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

zgroup[0:1] = 0  # first layer
zgroup[2:lay_max_pit] = 1  # layer 2 to LM
zgroup[lay_max_pit:] = 2  # LM+1 to bottom

# Combine horizontal and vertical zoning
zone_obs = np.empty((nlay, nrow, ncol), dtype=int)

for k in range(nlay):
    zone_obs[k, :, :] = xzone[np.newaxis, :] + 1 + 4 * zgroup[k]

matrix_obs = zone_obs * zone

# %%
obs = np.zeros(12)

for i in range(12):
    obs[i] = max(abs(A[matrix_obs == i + 1] - normal))

np.savetxt("zone_max_alt.csv", obs, delimiter=",")
# %% Heads
heads_diff = np.zeros(12)

for i in range(12):
    obs[i] = max(abs(H[matrix_obs == i + 1]))


# %%
# Postprocessing 2 - Lake Budget
a = zone + 1
a = a.astype(int)
# choose between lkt, lak or gwf for budget

lak = gwf.get_package("LAK")
zonbud = lak.output.zonebudget(a)

# zonbud.change_model_ws(namfile)
zonbud.write_input()
zonbud.run_model()
# exe_name='C:/Users/mose0081/Modflow/zbud6'
results = pd.read_csv("modflow6model/zonebud.csv")
results = results[results.zone == 2]
results.to_csv("zone_lak.csv")

# %%
# read in GLM output to compare that with the zone budget
df = pd.read_csv(os.path.join(path_main, 'GLMmodel/GLM_tropical/output/lake_all.csv'))
# group every 25 rows (rows are daily and evenly spaced, so this = 25-day bins)
subsampled = df.iloc[24::25].reset_index(drop=True)


# %%
a = subsampled['Tot Inflow Vol'].reset_index(drop=True)
b = results['GWF-IN'].reset_index(drop=True)

diff_sum = (a - b).sum()
print(diff_sum)

lake_stage = df['Lake Level'].reset_index(drop=True).iloc[-1]

# %%
fig_c, ax = plt.subplots(2, 1, figsize=(7, 5))
lak = gwf.get_package("lak")
conn = lak.connectiondata.get_data()
lakeno = conn['ifno']
belev = conn['belev']
lake_bottoms = {ln: belev[lakeno == ln].min() for ln in np.unique(lakeno)}[0]
print(lake_bottoms)

#
h_post = np.where(h_pre == 1e30, lake_bottoms+lake_stage, h_pre)

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[0],
    line={"row": int(len(delc) / 2)},
    extent=(0, 12000, -400, 100)
)

pa = crossview.plot_array(h_post, vmin=hmin, vmax=hmax, head=h_post, masked_values=[1e30])
#pa = crossview.plot_array(conc_tm, vmin=vmin, vmax=vmax, head=h_post, masked_values=[1e30])
ct = crossview.plot_surface(h_post[0, :, :], masked_values=[1e30], label="post recovery", color='black')
ct = crossview.plot_surface(h_0[0, :, :], masked_values=[1e30], ls="--", color='grey', label="pre mining")

crossview.plot_bc(name="LAK", package=lak, color='r')

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[1],
    line={"row": int(len(delc) / 2)},
    extent=(5000, 7000, -200, 100)
)

pa = crossview.plot_array(conc_tm, vmin=vmin, vmax=vmax, head=h_post, masked_values=[1e30])
pa = crossview.plot_array(h_post, vmin=hmin, vmax=hmax, head=h_post, masked_values=[1e30])
ct = crossview.plot_surface(h_post[0, :, :], masked_values=[1e30], label="post recovery", color='black')
ct = crossview.plot_surface(h_0[0, :, :], masked_values=[1e30], ls="--", color='grey', label="pre mining")

crossview.plot_bc(name="LAK", package=lak, color='r')

cbar = fig_c.colorbar(pa, ax=ax)
#fig_c.show()
fig_c.savefig('Pre-Postmining.png')
#%%
df["time"] = pd.to_datetime(df["time"].str[:10])

fig, ax1 = plt.subplots(figsize=(12, 5))

color_overflow = "#1f77b4"
color_outflow = "#2ca02c"
ax1.plot(df["time"], df["Overflow Vol"], color=color_overflow, linewidth=1.2, label="Overflow Vol")
ax1.plot(df["time"], df["Tot Outflow Vol"], color=color_outflow, linewidth=1.2, label="Tot Outflow Vol")
ax1.set_xlabel("Time")
ax1.set_ylabel("Volume")

ax2 = ax1.twinx()
color_stage = "#d62728"
ax2.plot(df["time"], df["Lake Level"], color=color_stage, linewidth=1.2, label="Lake Level")
ax2.set_ylabel("Lake Level", color=color_stage)
ax2.tick_params(axis="y", labelcolor=color_stage)

# combined legend from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

fig.suptitle("Overflow Vol, Tot Outflow Vol, and Lake Level over time")
fig.tight_layout()
#fig.show()
fig.savefig("Overflow_Inflow_outflow", dpi=200)
#%%
# from matplotlib.colors import BoundaryNorm
# import matplotlib.colors as mcolors
#
# fig_c, ax = plt.subplots(2, 1, figsize=(7, 5))
# cmap = plt.get_cmap('tab20_r', 12)
# cmap = plt.get_cmap('Set3', 12)
# cmap = mcolors.ListedColormap(plt.get_cmap('tab20').colors[:12])
# bounds = np.arange(0, 13)
# norm = BoundaryNorm(bounds, cmap.N)
#
# modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax[0], layer=2)
# pa = modelmap.plot_array(matrix_obs, norm=norm, cmap=cmap)
#
# crossview = flopy.plot.PlotCrossSection(
#     model=gwf,
#     ax=ax[1],
#     line={"row": int(len(delc) / 2)},
#     extent=(0, 12000, -400, 0)
# )
# pa = crossview.plot_array(matrix_obs, norm=norm, cmap=cmap)
#
# cbar = fig_c.colorbar(pa, ax=ax)
# cbar.ax.set_title('Zones')
#
# fig_c.show()