import matplotlib.pyplot as plt
import numpy as np
import flopy
import flopy.utils.binaryfile as bf
import pandas as pd
import os
from scipy.ndimage import binary_erosion

# %%

parameters = (
    pd.read_csv(
        "Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)

# K, recharge fraction, and the optimised downstream head are taken from the
# final row written by Tropical_steadystate.py. The remaining geometry and
# storage parameters continue to come from Parameter_input_impr_more.csv.
steady_state_results = pd.read_csv("steady_state_outputs.csv")
if steady_state_results.empty:
    raise ValueError("steady_state_outputs.csv does not contain any results.")

required_columns = {
    "K_md",
    "recharge_fraction",
    "downstream_head",
}
missing_columns = required_columns.difference(steady_state_results.columns)
if missing_columns:
    raise KeyError(
        "steady_state_outputs.csv is missing the following columns: "
        + ", ".join(sorted(missing_columns))
    )

steady_state_parameters = steady_state_results.iloc[-1]

steady_state_workspace = "./PreMining"
steady_state_model_name = "gwf_tropical"

delv = np.array([100]+ [15] * 14 + [20] + [30] + [40] + [50] + [50], dtype=float)
len(delv)
sum(delv)

lay_max_pit = int(parameters.loc["Lay_max_pit"])
# radius of influence
s = np.sum(delv[:lay_max_pit])  # depth
print("Depth to dewater =", s)
K_md = float(steady_state_parameters["K_md"])  # m/d hydraulic conductivity
K_ms = K_md / (24 * 60 * 60)
lak_bedleak = 3.0E+30  # Lakebed leakance ($1/d$)
specific_yield = float(parameters.loc["specific_yield"])
specific_storage = float(parameters.loc["specific_storage"])

R_0 = 3000 * s * np.sqrt(K_ms)
print("Radius of influence =", int(R_0), "m")

rainfall = 5#1.3  # m/yr
evaporation = 0.9  # /yr
rain_d = rainfall / 365
et_d = evaporation / 365
rech_frac = float(steady_state_parameters["recharge_fraction"])
rech = rain_d * rech_frac

# Optimised downstream head that produced the target centre head.
downstream_head = float(steady_state_parameters["downstream_head"])

print("K from steady-state results =", K_md, "m/d")
print("Recharge fraction from steady-state results =", rech_frac)
print("Downstream head from steady-state results =", downstream_head, "m")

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
top = 100
k = K_md

workspace = './Mining'
name = "gwf_tropical"

sim = flopy.mf6.MFSimulation(
    sim_name=name, exe_name="mf6", version="mf6", sim_ws=workspace
)

tdis = flopy.mf6.ModflowTdis(
    sim,
    pname="tdis",
    time_units="DAYS",
    nper=2,
    perioddata=[
        (7300.0, 50, 1.0),  # dewatering
        (10.0, 10, 1.0),  # early recovery
    ],
)

ims = flopy.mf6.ModflowIms(
    sim,
    pname="ims",
    complexity="MODERATE",
    linear_acceleration="BICGSTAB",
    outer_dvclose=0.01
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

idomain = np.ones((nlay, nrow, ncol))
idomain[0, :, 11:] = 0

dis = flopy.mf6.ModflowGwfdis(
    gwf,
    nlay=nlay,
    nrow=nrow,
    ncol=ncol,
    delr=delr,
    delc=delc,
    top=top,
    botm=botm,
    idomain=idomain,
)

steady_state_head_path = os.path.join(
    steady_state_workspace,
    f"{steady_state_model_name}.hds",
)
if not os.path.isfile(steady_state_head_path):
    raise FileNotFoundError(
        "Could not find the steady-state head file: "
        f"{steady_state_head_path}"
    )

steady_state_head_file = bf.HeadFile(steady_state_head_path)
steady_state_times = steady_state_head_file.get_times()
if not steady_state_times:
    raise ValueError(
        f"No saved heads were found in {steady_state_head_path}."
    )

steady_state_heads = steady_state_head_file.get_data(
    totim=steady_state_times[-1]
)
expected_head_shape = (nlay, nrow, ncol)
if steady_state_heads.shape != expected_head_shape:
    raise ValueError(
        "The steady-state head array has shape "
        f"{steady_state_heads.shape}, but the dewatering model requires "
        f"{expected_head_shape}. The model grids must be identical."
    )

# MODFLOW uses very large values (normally 1e30) for dry or inactive cells in
# binary head files. Replace them before using the array as an initial
# condition. For each row/column location, use the first valid head found in
# the vertical column; if none exists, use the solved downstream head.
invalid_initial_heads = (
    ~np.isfinite(steady_state_heads)
    | (np.abs(steady_state_heads) > 1.0e20)
)
if invalid_initial_heads.any():
    steady_state_heads = steady_state_heads.copy()
    for row in range(nrow):
        for column in range(ncol):
            valid_layers = np.where(
                ~invalid_initial_heads[:, row, column]
            )[0]
            if valid_layers.size:
                replacement_head = steady_state_heads[
                    valid_layers[0], row, column
                ]
            else:
                replacement_head = downstream_head
            steady_state_heads[
                invalid_initial_heads[:, row, column], row, column
            ] = replacement_head

    print(
        "Replaced",
        int(invalid_initial_heads.sum()),
        "dry/inactive head values before setting initial conditions",
    )

print(
    "Initial heads loaded from "
    f"{steady_state_head_path} at time {steady_state_times[-1]} days"
)

ic = flopy.mf6.ModflowGwfic(
    gwf,
    pname="ic",
    strt=steady_state_heads,
)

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
    transient={0: True},
    iconvert=1,
)

# rch = flopy.mf6.ModflowGwfrcha(gwf, irch=None, recharge=rech) #1.1 m/yr rainfall - if 5% recharge 25% recharge

spd = []
for i in range(nrow):
    for j in range(ncol):
        if idomain[0, i, j] == 1:
            spd.append(((0, i, j), rech))
        elif idomain[0, i, j] == 0:
            spd.append(((1, i, j), rech))


rch = flopy.mf6.ModflowGwfrch(
    gwf,
    stress_period_data=spd,
    pname="RCH"
)

chd_rec = []
b_lay = botm - downstream_head
b_lay2 = b_lay[b_lay<0][0]
ind = np.where(abs(b_lay-b_lay2)<=0.01)
up_layer = ind[0][0]

for row_col in range(0, nrow):
    for l in range(up_layer, nlay):  # 7 for basecase
        chd_rec.append(((l, row_col, ncol - 1), downstream_head))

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
    if lay==0:
        if any(idomain[lay, current_mask] == 0):
            zone[lay, current_mask]=-1
    if (lay - k) % 2 == 1:
        current_mask = binary_erosion(current_mask)



lake_map = np.ma.masked_where(zone < 0, zone)

# %%
first = 1

ispd_drn = {}
ispd_drn[0] = []
ispd_drn[1] = []
for lay in range(0, lay_max_pit):
    print(lay)
    for i in range(nrow):
        for j in range(ncol):
            if zone[lay, i, j] == 0:
                depth = dis.botm.array[lay, i, j]
                if first:
                    ispd_drn[0] = [[lay + 1, i, j, depth - 1, 1000]]
                    first = 0
                else:
                    ispd_drn[0].append([lay + 1, i, j, depth - 1, 1000])
                    if lay == lay_max_pit - 1:
                        for leftover in range(nlay - lay_max_pit):
                            ispd_drn[0].append([lay_max_pit + leftover, i, j, depth - 1, 1000])

ispd_drn[1] = []

drn = flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=ispd_drn)

# %% Lake
rain = rain_d
lak_strt = depth - 1  # h1[9, 115, 115]  # Starting lake stage ($ft$)
lak_etrate = et_d  # Lake evaporation rate ($ft/d$)

lak_spd = {
    0: [
        (0, "STATUS", "INACTIVE")
    ],

    1: [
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

# LAK stage-area-volume table (TAB6) built from the pit geometry BEFORE the
# first MF6 run: MF6's own staircase (one step per distinct pit-floor elevation)
# with a light smoothing. clarena prefers a LAK table over the .lst staircase, so
# MF6 and GLM (&morphometry H/A) end up sharing this one bathymetry for any
# a_oval / b_oval / lay_max_pit. Same block as tropical_pre.py.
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
if len(t) < 2:
    raise RuntimeError(
        "Expected saved heads for both dewatering and early recovery, "
        f"but found {len(t)} saved time(s)."
    )

# h0 is loaded from the preceding steady-state model for comparison only. The
# new simulation itself contains just the two transient results h1 and h2.
h0 = steady_state_heads
h1 = gwf.output.head().get_data(totim=t[0])
h2 = gwf.output.head().get_data(totim=t[-1])

print(f"Dewatering heads saved at {t[0]} days")
print(f"Early-recovery heads saved at {t[-1]} days")

vmin, vmax = h1.min(), h0.max()
# contour_intervals = np.arange(vmin, vmax, 2)
contour_intervals = np.linspace(vmin, vmax, 1000)
# %%
extent_pv = (0, 12000, 0, 8000)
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
    line={"row": 34},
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
crossview.plot_inactive(color_noflow="0.3")

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[1],
    line={"row": 34},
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
crossview.plot_inactive(color_noflow="0.3")

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax[2],
    line={"row": 34},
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

if "gradient" in steady_state_parameters.index:
    grad = float(steady_state_parameters["gradient"])
else:
    x_cell_centres = np.cumsum(delr) - delr / 2.0
    gradient_distance = abs(x_cell_centres[60] - x_cell_centres[0])
    grad = (
        float(h0[18, 23, 0]) - float(h0[18, 23, 60])
    ) / gradient_distance
ax[0].set_title('Steady State;'+'i = '+str(grad))
ax[1].set_title('After dewatering')
ax[2].set_title('10 days Recovery')
crossview.plot_inactive(color_noflow="0.3")
fig_c.show()
#%%
import pandas as pd
import os

old_ws = workspace
if not os.path.exists(os.path.join(workspace, "..", "MF6model")):
    os.mkdir(os.path.join(workspace, "..", "MF6model"))
new_ws = os.path.join(workspace, "..", "MF6model", "_coupled")


source_kper = 2  # third stress period
# RECOVERY_PERLEN / RECOVERY_NSTP let a smoke test shorten the recovery without
# editing this file; tropical_dyn_old.py reads the same two vars so the yaml
# stays in sync. Unset = the production 100 years (36000 d, 1440 steps of 25 d).
new_perlen = float(os.environ.get("RECOVERY_PERLEN", 36000))
new_nstp = int(os.environ.get("RECOVERY_NSTP", 1440))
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
drn = gwf.get_package("drn")
drn.stress_period_data.set_data({0: []})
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
idomain[0, :, 11:] = 0
dis.idomain.set_data(idomain)

idomain_new = idomain.copy()
idomain_new[0, :, 11:] = 2
idomain_new[zone==0]=1
# %%
spd = []
for i in range(nrow):
    for j in range(ncol):
        if idomain_new[0, i, j] == 2 and zone[1, i, j]==-1:
            spd.append(((1, i, j), rech))
        if idomain[0, i, j] == 1:
            spd.append(((0, i, j), rech))

rch = flopy.mf6.ModflowGwfrch(
    gwf,
    stress_period_data=spd,
    pname="RCH"
)
# %% Observation well For now only Head but this need to be updated to include salinity and temp
obs_data = {
    "head_observations.csv": [
        ("OBS_WELL_1", "HEAD", (1, 24, 34)),
        ("OBS_WELL_2", "HEAD", (6, 24, 34)),
        ("OBS_WELL_3", "HEAD", (18, 24, 34)),
    ]
}

obs = flopy.mf6.ModflowUtlobs(
    gwf,
    pname="head_obs",
    filename="head_obs.obs",
    print_input=True,
    continuous=obs_data,
)
#%%
sim.set_sim_path(new_ws)
sim.write_simulation()

#success, buff = sim.run_simulation(
#    silent=False,
#    report=True,
#)
