import matplotlib.pyplot as plt
import numpy as np
import flopy
import flopy.utils.binaryfile as bf
import pandas as pd
from scipy.ndimage import binary_erosion

# %%

parameters = (
    pd.read_csv(
        "Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)

delv = np.array([15] * 14 + [20] + [30] + [40] + [50] + [50], dtype=float)
len(delv)
sum(delv)

lay_max_pit = int(parameters.loc["Lay_max_pit"])
# radius of influence
s = np.sum(delv[:lay_max_pit])  # depth
print("Depth to dewater =", s)
K_md = float(parameters.loc["K_md"])  # m/d hydraulic conductivity
K_ms = K_md / (24 * 60 * 60)
lak_bedleak = K_md  # Lakebed leakance ($1/d$)
specific_yield = float(parameters.loc["specific_yield"])
specific_storage = float(parameters.loc["specific_storage"])

R_0 = 3000 * s * np.sqrt(K_ms)
print("Radius of influence =", int(R_0), "m")

rainfall = 1.3  # m/yr
evaporation = 0.9  # /yr
rain_d = rainfall / 365
et_d = evaporation / 365
rech_frac = float(parameters.loc["recharge_fraction"])#float(parameters.loc["rech_frac"])
rech = rain_d * rech_frac

# Built h2 as rule for K and R

h2 = float(parameters.loc["downstream_head"])

# radius for circular pit
circle = False
rectangle =  False
oval = True
r = float(parameters.loc["radius"])
Aniso = 0.1

# rectangular pit
a = float(parameters.loc["a_oval"])  # length in x direction # max = 700
b = float(parameters.loc["b_oval"]) # width in y direction # max = 700

if circle:
    area = np.pi * (r ** 2)
if rectangle:
    area = a * b
if oval:
    area = np.pi*(a / 2) * (b / 2)



print("Area [m2]", int(area))
# %%
h1 = 20
L = 8000
top = 0
k = K_md

workspace = './PreMining'
name = "gwf_tropical"

sim = flopy.mf6.MFSimulation(
    sim_name=name, exe_name="mf6", version="mf6", sim_ws=workspace
)

tdis = flopy.mf6.ModflowTdis(
    sim, pname="tdis", time_units="DAYS", nper=3, perioddata=[(1.0, 1, 1.0), (7300, 50, 1.0), (10, 10, 1.0)])

# PRE-MINING solver: deliberately AGGRESSIVE/LOOSE.
#
# Dewatering to the pit floor is a stiff nonlinear problem (NEWTON + drying
# cells), and with MODERATE/BICGSTAB it failed outright on ~38 of 500
# realisations in sweep 30732976 -- "Simulation convergence failure occurred 1
# time(s) / Premature termination", which aborts tropical_pre.py and discards
# the whole realisation before the coupled run even starts.
#
# COMPLEX raises outer iterations and enables under-relaxation; backtracking
# lets the solver retreat from a bad Newton step instead of diverging; the
# looser dvclose (0.05 m) is acceptable here because this run only has to
# produce a sane INITIAL CONDITION for the coupled model, not a final answer.
#
# IMPORTANT: this IMS is written into the template that the coupled model is
# built from, so these settings would otherwise leak into the transient coupled
# run -- where they are actively harmful (an earlier attempt produced an
# all-invalid head field, 0 of 88768 valid cells, with no reported failure).
# clarena resets them via `mf6.gwf_ims` in tropical_dyn.yaml, which is applied
# to the coupled GWF solution only. Keep the two in sync.
ims = flopy.mf6.ModflowIms(
    sim,
    pname="ims",
    complexity="COMPLEX",
    linear_acceleration="BICGSTAB",
    outer_maximum=200,
    inner_maximum=500,
    outer_dvclose=0.05,
    inner_dvclose=0.005,
    rcloserecord=[0.1, "STRICT"],
    backtracking_number=20,
    backtracking_tolerance=1.05,
    backtracking_reduction_factor=0.2,
    backtracking_residual_limit=1.0,
)

model_nam_file = f"{name}.nam"
gwf = flopy.mf6.ModflowGwf(
    sim,
    modelname=name,
    model_nam_file=model_nam_file,
    save_flows=True,
    newtonoptions="NEWTON UNDER_RELAXATION",
)

# delv = np.array([15] * 10 + [20] + [25] + [30] + [35] + [40], dtype=float)

botm = top - np.cumsum(delv)

x_side = np.array([
    25.0, 26.8, 28.7, 30.8, 32.9, 35.3, 37.8, 40.5, 43.3,
    46.4, 49.7, 53.2, 57.0, 61.0, 65.3, 69.9, 74.9, 80.1,
    85.8, 91.8, 98.3, 105.2, 112.6, 120.6, 129.1, 138.2,
    148.0, 158.4, 169.6, 181.5, 194.3, 208.0, 222.7, 238.3,
    255.1, 270.0
], dtype=float)

x_side = np.array([
    25.0, 29.9, 35.7, 42.6, 51.0, 60.9, 72.8, 86.9, 103.9,
    124.1, 148.3, 177.2, 211.7, 253.0, 302.3, 361.2, 431.6,
    515.7, 616.2, 750, 1100
], dtype=float)

sum(x_side)

y_side = np.array([
    25.0, 33.2, 44.1, 58.5, 77.7, 103.1, 136.9, 181.8, 241.4, 320.6, 427.7
])
#y_side = np.array([25, 37.5, 56.25, 84.375, 126.5625, 189.84375, 284.765625, 418.5546875, 627.1484375, 940, 1360])

y_side = np.array([
    25, 37, 55, 82, 123, 184,
    276, 414, 600, 800, 930, 974
])

sum(y_side)

x_side_upstream = np.array([
    25.0, 36.8, 54.1, 79.6, 117.0,
    172.1, 253.2, 372.5, 547.9, 805.9, 1207.5, 1828.4
])
sum(x_side_upstream)

delr = np.r_[x_side_upstream[::-1], np.full(40, 25.0), x_side]
delc = np.r_[y_side[::-1], np.full(40, 25.0), y_side]

print(delr.sum())  # about 8000 m
print(delc.sum())  # about 4000 m
print(len(delr), len(delc))  # 100, 50

nlay = len(delv)
nrow = len(delc)
ncol = len(delr)

print('total cell num ' + str(nlay * nrow * ncol))
dis = flopy.mf6.ModflowGwfdis(
    gwf,
    nlay=nlay,
    nrow=nrow,
    ncol=ncol,
    delr=delr,
    delc=delc,
    top=top,
    botm=botm,
    # idomain=idomain,
)

start = -1
ic = flopy.mf6.ModflowGwfic(gwf, pname="ic", strt=start)

npf = flopy.mf6.ModflowGwfnpf(
    gwf,
    icelltype=1,  # like layertype
    k=k,
    k33=Aniso * k,
    save_specific_discharge=True
)

gwfSto = flopy.mf6.ModflowGwfsto(
    gwf,
    save_flows=True,
    ss=specific_storage,
    sy=specific_yield,
    steady_state={0: True},
    transient={1: True},
    iconvert=1,
)

# rch = flopy.mf6.ModflowGwfrcha(gwf, irch=None, recharge=rech) #1.1 m/yr rainfall - if 5% recharge 25% recharge

spd = []
for i in range(nrow):
    for j in range(ncol):
        spd.append(((0, i, j), rech))

rch = flopy.mf6.ModflowGwfrch(
    gwf,
    stress_period_data=spd,
    pname="RCH"
)

# NO EVT on the aquifer (PRE-MINING model).
#
# An EVTA package (0.9 m/yr, 3 m extinction depth) was trialled here to stop the
# pre-mining water table rising above ground: the domain has no distributed
# discharge boundary, only the CHD ~6 km downstream, so all recharge must be
# driven laterally and the head rises as R/K -- a median 22.8 m above ground in
# x-band 1 of v4, p90 166 m, max 449 m.
#
# It has been REMOVED by decision: heads above ground are accepted as
# groundwater discharge/seepage areas that this model does not route as surface
# water, and the drawdown observation is instead CLIPPED to ground level in
# postprocessing.py (see water_table()). `evaporation` / `et_d` are retained --
# they are still the LAKE evaporation rate (lak_etrate).


chd_rec = []
b_lay = botm - h2
b_lay2 = b_lay[b_lay<0][0]
ind = np.where(abs(b_lay-b_lay2)<=0.01)
up_layer = ind[0][0]

for row_col in range(0, nrow):
    for l in range(up_layer, nlay):  # 7 for basecase
        chd_rec.append(((l, row_col, ncol - 1), h2))

chd = flopy.mf6.ModflowGwfchd(
    gwf,
    stress_period_data=chd_rec)

# %% Dewatering
# creating zone file of Mine void
# %%

if circle:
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

    zone = np.full((nlay, nrow, ncol), -1, dtype=int)

    current_mask = circle_mask.copy()
if oval:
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

    zone = np.full((nlay, nrow, ncol), -1, dtype=int)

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

    zone = np.full((nlay, nrow, ncol), -1, dtype=int)

    current_mask = rectangle_mask.copy()

for lay in range(k, min(lay_max_pit, nlay)):
    zone[lay, current_mask] = 0
    if (lay - k) % 2 == 1:
        current_mask = binary_erosion(current_mask)

lake_map = np.ma.masked_where(zone < 0, zone)

# %%
first = 1

ispd_drn = {}
ispd_drn[0] = []
ispd_drn[2] = []
for lay in range(0, lay_max_pit):
    print(lay)
    for i in range(nrow):
        for j in range(ncol):
            if zone[lay, i, j] == 0:
                depth = dis.botm.array[lay, i, j]
                if first:
                    ispd_drn[1] = [[lay + 1, i, j, depth - 1, 1000]]
                    first = 0
                else:
                    ispd_drn[1].append([lay + 1, i, j, depth - 1, 1000])
                    if lay == lay_max_pit - 1:
                        for leftover in range(nlay - lay_max_pit):
                            ispd_drn[1].append([lay_max_pit + leftover, i, j, depth - 1, 1000])

ispd_drn[2] = []

drn = flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=ispd_drn)

# ---------------------------------------------------------------------------
# SURFACE DRAIN (SURFDRN) -- the missing distributed discharge boundary.
#
# The domain's only outlet was the CHD ~6 km downstream, so every drop of
# recharge had to be driven laterally.  Measured on this grid (flood_test,
# job 30965380): at K=0.05 m/d that put the water table a median 400 m ABOVE
# ground, and 78% of recharge could not physically make the trip.  The head
# rose until the gradient could carry it, inflating the lateral Darcy flux
# ~50x (p95) and manufacturing a lateral flow system that should not exist --
# which then drives the advective tracer/salinity observations.
#
# This is a SEEPAGE FACE: water reaching ground level leaves as runoff, which
# the model does not route.  It is a separate package from the pit-dewatering
# drain above (`drn`, DRN_0) -- different pname, separately reported budget --
# so the two are never conflated.
#
# elev = ground (top = 0.0 m), conductance = 10000 m2/d: high enough that the
# head is pinned at ground (excess head ~ q/C ~ 5e-4 m) without being so stiff
# it hurts the Newton solve.
#
#   period 0 (pre-mining) : ENTIRE top layer -- no pit exists yet.
#   period 1 (mining)     : top layer EXCEPT the pit footprint, which is being
#                           actively dewatered by DRN_0.
#   period 2 (lake)       : top layer EXCEPT the pit footprint, now the LAK void.
# ---------------------------------------------------------------------------
SURFDRN_ELEV = float(top)        # ground surface (top is a scalar 0.0 here)
SURFDRN_COND = 10000.0           # m2/d

# columns occupied by the dewatering drain, taken from the package itself so
# this stays correct whatever layer indexing ispd_drn uses
_dewatered_cols = {(int(e[1]), int(e[2])) for e in ispd_drn[1]}

_surf_all, _surf_nopit = [], []
for i in range(nrow):
    for j in range(ncol):
        rec = [(0, i, j), SURFDRN_ELEV, SURFDRN_COND]
        _surf_all.append(rec)
        if (i, j) not in _dewatered_cols:
            _surf_nopit.append(rec)

ispd_surfdrn = {0: _surf_all, 1: _surf_nopit, 2: _surf_nopit}
surfdrn = flopy.mf6.ModflowGwfdrn(
    gwf,
    stress_period_data=ispd_surfdrn,
    save_flows=True,
    pname="SURFDRN",
    filename=f"{name}.surfdrn",
)
print(f"SURFDRN: {len(_surf_all)} cells pre-mining, {len(_surf_nopit)} during "
      f"mining/lake ({len(_dewatered_cols)} pit-footprint columns excluded), "
      f"elev={SURFDRN_ELEV} m, cond={SURFDRN_COND} m2/d")

# %% Lake
rain = rain_d
lak_strt = depth - 1  # h1[9, 115, 115]  # Starting lake stage ($ft$)
lak_etrate = et_d  # Lake evaporation rate ($ft/d$)

lak_spd = {
    0: [
        (0, "STATUS", "INACTIVE")
    ],

    2: [
        (0, "STATUS", "ACTIVE"),
        (0, "rainfall", rain),
        (0, "evaporation", lak_etrate),
    ]
}

idomain_wlakes, pakdata_dict, lak_conn = flopy.mf6.utils.get_lak_connections(
    gwf.modelgrid,
    lake_map,
    bedleak=lak_bedleak,
)

lak_packagedata = [[0, lak_strt, pakdata_dict[0], 100.0, "BOUNDNAME1"]]

budgetfile = "{}.lak.cbb".format(name)
budgetcsv = "{}.lak.csv".format(name)

lak = flopy.mf6.ModflowGwflak(
    gwf,
    print_stage=True,
    print_input=True,
    print_flows=True,
    save_flows=True,
    budget_filerecord=[budgetfile],
    # budgetcsv_filerecord=[budgetcsv],
    nlakes=1,
    noutlets=0,
    # packagedata= ([0, NewStrt[9,114,114], nlakeconn, aux, 'pit_lake']) ,
    packagedata=lak_packagedata,
    # ([lakeno, strt, nlakeconn, aux, boundname])
    connectiondata=lak_conn,
    perioddata=lak_spd,
    boundnames=True,
    pname="lak",
    auxiliary="CONCENTRATION"
)

# LAK stage-area-volume table (TAB6), built from the pit geometry BEFORE the
# first MF6 run. It reproduces MF6's own staircase (the stage/volume block that
# mf6 prints to the .lst, one step per distinct pit-floor elevation) with a light
# smoothing, and is attached to the LAK package so that MF6 uses it. clarena then
# finds this table (LAK TABLES block, preferred over the .lst staircase) and
# builds the GLM &morphometry H/A from the SAME rows, so both models share one
# bathymetry for any a_oval / b_oval / lay_max_pit.
import lak_bathymetry as lakb

LAK_TAB_NROWS = 181          # table rows from pit floor to model top
LAK_TAB_SMOOTH_M = 3.0       # moving-average width [m]; 0 keeps the raw staircase
_tab_stage, _tab_vol, _tab_area = lakb.build_table(
    dis.top.array, dis.botm.array, dis.delr.array, dis.delc.array, lak_conn,
    nrows=LAK_TAB_NROWS, smooth_width=LAK_TAB_SMOOTH_M,
)
lakb.write_table_package(lak, _tab_stage, _tab_vol, _tab_area)
print(f"LAK TAB6 {lakb.TAB_FILENAME}: {len(_tab_stage)} rows, stage "
      f"{_tab_stage[0]:.2f}..{_tab_stage[-1]:.2f} m, area {_tab_area[0]:.0f}..{_tab_area[-1]:.0f} m2, "
      f"volume {_tab_vol[-1]:.4g} m3")

obs_file = "{}.lak.obs".format('Gage')
csv_file = obs_file + ".csv"
obs_dict = {
    csv_file: [
        ("stage", "stage", (0,)),
        ("volume", "volume", (0,)),
        ("inflow", "inflow", (0,)),
        ("evaporation", "evaporation", (0,)),
        ("surface-area", "surface-area", (0,)),
        ("from-mvr", "from-mvr", "BOUNDNAME1"),
        ("storage", "storage", "BOUNDNAME1"),
        ("ext-inflow", "ext-inflow", (0,)),

    ]
}
lak.obs.initialize(
    filename=obs_file, digits=10, print_input=True, continuous=obs_dict
)
# %%
headfile = f"{name}.hds"
head_filerecord = [headfile]
budgetfile = f"{name}.cbb"
budget_filerecord = [budgetfile]
printrecord = [("HEAD", "LAST"), ("BUDGET", "Last")]
saverecord = [("HEAD", "Last"), ("BUDGET", "Last")]

oc = flopy.mf6.ModflowGwfoc(
    gwf,
    saverecord=saverecord,
    head_filerecord=head_filerecord,
    budget_filerecord=budget_filerecord,
    printrecord=printrecord,
)
# %%
sim.write_simulation()
success, buff = sim.run_simulation()
assert success, "MODFLOW 6 did not terminate normally."
# %%
t = gwf.output.head().get_times()
h2 = gwf.output.head().get_data(totim=t[-1])
h1 = gwf.output.head().get_data(totim=t[1])
h0 = gwf.output.head().get_data(totim=t[0])

vmin, vmax = h1.min(), h0.max()
# contour_intervals = np.arange(vmin, vmax, 2)
contour_intervals = np.linspace(vmin, vmax, 1000)
# %%
extent_pv = (0, 11000, 0, 8000)
# extent_pv = (5000, 6000, 4000, 5000)

fig, ax = plt.subplots(3, 1, figsize=(6, 7), sharex=True, sharey=True)
#####Steady State#####
modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax[0], layer=0, extent=extent_pv)
pa = modelmap.plot_array(h0, vmin=vmin, vmax=vmax)

linecollection = modelmap.plot_grid(lw=0.5, color="0.5")
contours = modelmap.contour_array(
    h0,
    levels=contour_intervals[::10],
    colors="black",
)
ax[0].clabel(contours, fmt="%2.1f")
ax[0].set_aspect("equal")

#### Dewatered #####
modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax[1], layer=0, extent=extent_pv)
pa = modelmap.plot_array(h1, vmin=vmin, vmax=vmax)

linecollection = modelmap.plot_grid(lw=0.5, color="0.5")
contours = modelmap.contour_array(
    h1,
    levels=contour_intervals[::100],
    colors="black",
)
ax[1].clabel(contours, fmt="%2.1f")
ax[1].set_aspect("equal")
###### Start recovery #####
modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax[2], layer=5, extent=extent_pv)
pa = modelmap.plot_array(h2, vmin=vmin, vmax=vmax)

# linecollection = modelmap.plot_grid(lw=0.5, color="0.5")
contours = modelmap.contour_array(
    h2,
    levels=contour_intervals[::20],
    colors="black",
)
ax[2].clabel(contours, fmt="%2.1f")
ax[2].set_aspect("equal")
modelmap.plot_bc(name="LAK", package=lak, color='r')

####
ax[0].set_title('Steady State')
ax[1].set_title('After dewatering')
ax[2].set_title('10 d Recovery')

cb = plt.colorbar(pa, shrink=0.5, ax=ax)
fig.show()
# %%
extent_cs = extent_pv = (0, 11000, -400 ,50)
#extent_cs =  (4500, 6500, -200, 5)

fig_c, ax = plt.subplots(3, 1, figsize=(7, 7), sharex = True, sharey=True)

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[0],
    line={"row": 23},
    extent = extent_cs,
)
pa = crossview.plot_array(h0, vmin=vmin, vmax=vmax, head=h0)
ct = crossview.plot_surface(h0[8, :, :], masked_values=[1e30])
linecollection = crossview.plot_grid(lw=0.5, color="0.5")
contours = crossview.contour_array(
    h0,
    levels=contour_intervals[::10],
    colors="black",
)
ax[0].clabel(contours, fmt="%2.1f")
crossview.plot_bc(name="CHD", package=chd, color='b')

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[1],
    line={"row": 23},
    extent=extent_cs
)


pa = crossview.plot_array(h1, vmin=vmin, vmax=vmax, head=h1)
ct = crossview.plot_surface(h1[2, :, :], masked_values=[1e30])
linecollection = crossview.plot_grid(lw=0.5, color="0.5")
contours = crossview.contour_array(
    h1,
    levels=contour_intervals[::100],
    colors="black",
)
ax[1].clabel(contours, fmt="%2.1f")
crossview.plot_bc(name="CHD", package=chd, color='b')


crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[2],
    line={"row": 23},
    extent=extent_cs
)

pa = crossview.plot_array(h2, vmin=vmin, vmax=vmax, head=h2)
ct = crossview.plot_surface(h2[5, :, :], masked_values=[1e30])
linecollection = crossview.plot_grid(lw=0.5, color="0.5")
contours = crossview.contour_array(
    h2,
    levels=contour_intervals[::20],
    colors="black",
)
ax[2].clabel(contours, fmt="%2.1f")
cb = plt.colorbar(pa, shrink=0.5, ax=ax)
crossview.plot_bc(name="CHD", package=chd, color='b')
crossview.plot_bc(name="LAK", package=lak, color='r')

grad = np.round((h0[18, 23, 0]-h0[18, 23, 60])/11000,4)
ax[0].set_title('Steady State;'+'i = '+str(grad))
ax[1].set_title('After dewatering')
ax[2].set_title('10 days Recovery')

fig_c.show()

# %% write new model
import pandas as pd
import os

old_ws = workspace
# Recovery (post-mining, lake) template: clarena's config original_model_path,
# postprocessing.py and the harvest below all expect MF6model/_coupled.
new_ws = os.path.join("MF6model", "_coupled")
os.makedirs("MF6model", exist_ok=True)

source_kper = 2  # third stress period
# Recovery period length: 100 years = 36000 d in 1440 steps of 25 d (coupling
# step). Keep in sync with config/tropical_dyn.yaml mf6.tdis.perioddata
# (clarena derives the coupling timestep from the yaml).
# RECOVERY_PERLEN / RECOVERY_NSTP let a smoke test shorten the recovery without
# editing this file; tropical_dyn.py reads the same two vars so the yaml stays
# in sync. Unset = the production 100 years.
new_perlen = float(os.environ.get("RECOVERY_PERLEN", 36000.0))
new_nstp = int(os.environ.get("RECOVERY_NSTP", 1440))
print(f"recovery period: {new_perlen} d in {new_nstp} steps "
      f"({new_perlen / new_nstp:.1f} d coupling step)")
new_tsmult = 1.0

sim = flopy.mf6.MFSimulation.load(
    sim_ws=old_ws,
    exe_name="mf6",
)

gwf = sim.get_model()

hobj = gwf.output.head()

times = hobj.get_times()
final_heads = hobj.get_data(totim=times[-1])

gwf.ic.strt.set_data(final_heads)

tdis = sim.get_package("tdis")
tdis.nper.set_data(1)
tdis.perioddata.set_data([
    (new_perlen, new_nstp, new_tsmult)
])
# %%
sto = gwf.get_package("sto")
sto.transient.set_data(True, key=0)
sto.steady_state.set_data(False, key=0)
# There are now TWO DRN packages (DRN_0 = pit dewatering, SURFDRN = seepage
# face), so get_package("drn") returns a LIST. Select the dewatering one by name.
_drns = gwf.get_package("drn")
if not isinstance(_drns, list):
    _drns = [_drns]
drn = next(p for p in _drns if p.package_name.upper() != "SURFDRN")
drn.stress_period_data.set_data({0: []})   # dewatering stops for the recovery run

# Disk: the coupled run does 1440 coupling steps. Saving/printing the GWF
# cell-by-cell budget every step wrote ~2.6 GB of gwf_tropical.cbb per worker at
# 272 steps (~14 GB at 1440) plus very large .lst files. Nothing reads the budget
# -- postprocessing.py uses the .hds/.ucn heads and concentrations only -- and
# 384/500 realisations in sweep v3 died with "Errno 122 Disk quota exceeded".
# clarena parses oc.save_budget from the yaml but never applies it to the GWF
# model, so it has to be switched off here, on the coupled template.
_oc = gwf.get_package("oc")
if _oc is not None:
    _oc.saverecord.set_data({0: [("HEAD", "ALL")]})
    _oc.printrecord.set_data({0: []})
    print("coupled OC: saving HEAD only (budget save/print disabled to bound disk)")
lak = gwf.get_package("lak")

# %%
# %% changeidomain, put on deepthought

new_p_d = {0: lak.perioddata.get_data(key=2)}

lak.perioddata.set_data(
    new_p_d,
)

lak_stage = pd.read_csv(os.path.join(old_ws, "Gage.lak.obs.csv")).to_numpy()

a = lak.packagedata.array
a[0][1] = lak_stage[-1][1]

# %%
dis = gwf.get_package("dis")
idomain = zone * -1
dis.idomain.set_data(idomain)

# %%
spd = []
for i in range(nrow):
    for j in range(ncol):
        if idomain[0, i, j] == 1:
            spd.append(((0, i, j), rech))

rch = flopy.mf6.ModflowGwfrch(
    gwf,
    stress_period_data=spd,
    pname="RCH"
)

# No EVT on the COUPLED template either, matching the pre-mining model above.
# See the note beside the pre-mining RCH package for why it was removed.

# SURFDRN on the COUPLED template.  The package came across with the reloaded
# pre-mining simulation carrying its three stress periods, but the coupled model
# has ONE, so its data must be rebuilt here.
#
# Placed on the top layer ONLY where no LAK void is defined -- the same
# idomain[0] == 1 test used for RCH just above.  Inside the void idomain is 0
# (set from `zone` a few lines up), so those cells are inactive and must carry
# no boundary: the lake's own water balance handles them, and a drain there
# would silently bleed the lake to ground level.
_surfdrn_coupled = [
    [(0, i, j), SURFDRN_ELEV, SURFDRN_COND]
    for i in range(nrow) for j in range(ncol)
    if idomain[0, i, j] == 1
]
_sd = gwf.get_package("SURFDRN")
if _sd is None:
    _sd = flopy.mf6.ModflowGwfdrn(
        gwf, stress_period_data={0: _surfdrn_coupled}, save_flows=True,
        pname="SURFDRN", filename=f"{name}.surfdrn")
else:
    _sd.stress_period_data.set_data({0: _surfdrn_coupled})

# Requirement check: the LAK void must be inactive, or the lake and the aquifer
# would both occupy the same cells.
_void = (idomain[0] == 0)
assert _void.sum() > 0, "LAK void has no idomain==0 cells in the top layer"
assert not any(idomain[0, i, j] == 0 for (_, i, j), _e, _c in
               [(r[0], r[1], r[2]) for r in _surfdrn_coupled]), \
    "SURFDRN placed inside the LAK void"
print(f"coupled SURFDRN: {len(_surfdrn_coupled)} top-layer cells "
      f"({int(_void.sum())} LAK-void cells excluded, idomain=0)")
# %% Observation well For now only Head but this need to be updated to include salinity and temp
# Observation wells 600 m downstream (+x) of the pit centre, on the centre row.
# a_oval/2 and b_oval/2 are bounded at 500 m in Parameter_input_impr_more.csv,
# so this cell can never fall inside the (inactive) pit. The previous fixed cell
# (row 24, col 34) sits only 63 m / -188 m from the centre and MF6 aborts with
# "Cell is outside active grid domain" for larger pits.
obs_col = int(np.argmin(np.abs(xcenters - (x0 + 600.0))))
obs_row = int(np.argmin(np.abs(ycenters - y0)))
print(f"Observation wells at row {obs_row}, col {obs_col} "
      f"(x={xcenters[obs_col]-x0:+.0f} m, y={ycenters[obs_row]-y0:+.0f} m from pit centre)")
obs_data = {
    "head_observations.csv": [
        ("OBS_WELL_1", "HEAD", (0, obs_row, obs_col)),
        ("OBS_WELL_2", "HEAD", (6, obs_row, obs_col)),
        ("OBS_WELL_3", "HEAD", (18, obs_row, obs_col)),
    ]
}

obs = flopy.mf6.ModflowUtlobs(
    gwf,
    pname="head_obs",
    filename="head_obs.obs",
    print_input=True,
    continuous=obs_data,
)
# %%
sim.set_sim_path(new_ws)
sim.write_simulation()

success, buff = sim.run_simulation(
    silent=False,
    report=True,
)
# %%
# t = gwf.output.head().get_times()
# h_pre = gwf.output.head().get_data(totim=t[-1])
# h2 = np.ma.masked_equal(h_pre, 1e30)
# vmin, vmax = h2.min(), h2.max()
# # contour_intervals = np.arange(vmin, vmax, 2)
# contour_intervals = np.linspace(vmin, vmax, 1000)
# #%%
# #extent_pv = (0, 11000, 0, 8000)
# extent_pv = (4500, 6500, 4000, 5000)
#
# fig, ax = plt.subplots(1, 1,  figsize=(6, 4))
#
# modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax, layer=2, extent = extent_pv)
# pa = modelmap.plot_array(h2, vmin=vmin, vmax=vmax, masked_values=[1e30])
#
#
# contours = modelmap.contour_array(
#     h2,
#     levels=contour_intervals[::20],
#     colors="black",
# )
# ax.clabel(contours, fmt="%2.1f")
# ax.set_aspect("equal")
# modelmap.plot_bc(name="LAK", package=lak, color='r')
#
# ####
# ax.set_title('20 yrs Recovery')
#
# cb = plt.colorbar(pa, shrink=0.5, ax=ax)
# fig.show()
# #%%
# extent_cs = extent_pv = (0, 11000, -400 ,50)
# #extent_cs =  (4500, 6500, -200, 5)
#
# fig_c, ax = plt.subplots(1, 1, figsize=(7, 3))
#
# crossview = flopy.plot.PlotCrossSection(
#     model=gwf,
#     ax=ax,
#     line={"row": 23},
#     extent=extent_cs
# )
#
# pa = crossview.plot_array(h_pre, vmin=vmin, vmax=vmax, head=h_pre)
# ct = crossview.plot_surface(h2[5, :, :], masked_values=[1e30])
# linecollection = crossview.plot_grid(lw=0.5, color="0.5")
# contours = crossview.contour_array(
#     h2,
#     levels=contour_intervals[::20],
#     colors="black",
# )
# ax.clabel(contours, fmt="%2.1f")
# cb = plt.colorbar(pa, shrink=0.5, ax=ax)
# crossview.plot_bc(name="CHD", package=chd, color='b')
# crossview.plot_bc(name="LAK", package=lak, color='r')
#
# ax.set_title('20 yrs Recovery')
# fig_c.show()
# %%
observations = pd.read_csv(
     "MF6model/_coupled/head_observations.csv"
)
# #observations.index = observations.index.astype(int)
observations.to_csv("MF6model/_coupled/simulated_heads.csv")
