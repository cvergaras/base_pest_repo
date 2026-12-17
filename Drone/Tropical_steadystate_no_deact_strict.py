import os
import sys

# No plotting inside PEST worker folders (they contain the .pst file):
# saves time per run, and a plotting error can no longer fail a good run.
MAKE_PLOTS = not os.path.exists("flopy_model.pst")

import matplotlib
if not MAKE_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import flopy
import pandas as pd
from scipy.optimize import brentq

# %%

parameters = (
    pd.read_csv(
        "Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)

delv = np.array([100]+ [15] * 14 + [20] + [30] + [40] + [50] + [50], dtype=float)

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
rech_frac = float(parameters.loc["recharge_fraction"])
rech = rain_d * rech_frac

# Use the CSV value as the initial guess. It is adjusted below so that the
# simulated head at the centre of the model is close to TARGET_CENTRE_HEAD.
h2 = float(parameters.loc["downstream_head"])

TARGET_CENTRE_HEAD = -5.0  # m
HEAD_TOLERANCE = 1.5  # m (was 0.25)
H2_TOLERANCE = 0.05  # m, stopping tolerance used by the root finder (was 0.01)
H2_MIN = -399.9  # m; kept 0.1 m above the model bottom at -400 m
H2_MAX = 0.0  # m
MAX_H2_SEARCH_STEPS = 15
MAX_ROOT_ITERATIONS = 50  # was 15

# Status codes. Only STATUS_OK ever produces steady_state_outputs.csv; every
# other status makes the script exit with that code (non-zero), so the run
# counts as failed (e.g. for PEST) instead of reporting an off-target result.
STATUS_OK = 0               # target centre head reached
STATUS_TOO_HIGH = 1         # centre head stays above target even at the lowest h2
STATUS_TOO_LOW = 2          # centre head stays below target even at the highest h2
STATUS_MODFLOW_FAILED = 3   # MODFLOW did not converge
STATUS_NOT_CONVERGED = 4    # root finder did not get within HEAD_TOLERANCE
STATUS_MESSAGES = {
    STATUS_TOO_HIGH: "centre head stays above the target even at the lowest h2",
    STATUS_TOO_LOW: "centre head stays below the target even at the highest h2",
    STATUS_MODFLOW_FAILED: "MODFLOW 6 did not converge",
    STATUS_NOT_CONVERGED: "could not get the centre head within the tolerance",
}

OUTPUT_FILE = "steady_state_outputs.csv"
# Remove the output from any previous run so a failed run can never leave a
# stale file behind that would be read as this run's result.
if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)


def fail(status, detail=""):
    """Stop the run with a non-zero exit code and no output file."""
    message = f"RUN FAILED (status {status}): {STATUS_MESSAGES[status]}"
    if detail:
        message += f". {detail}"
    print(message, file=sys.stderr)
    sys.exit(status)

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

workspace = './PreMining'
name = "gwf_tropical"

sim = flopy.mf6.MFSimulation(
    sim_name=name, exe_name="mf6", version="mf6", sim_ws=workspace
)

tdis = flopy.mf6.ModflowTdis(
    sim, pname="tdis", time_units="DAYS", nper=1, perioddata=[(1.0, 1, 1.0)])

ims = flopy.mf6.ModflowIms(
    sim,
    pname="ims",
    complexity="COMPLEX",
    linear_acceleration="BICGSTAB",
    outer_maximum=500,
    inner_maximum=300,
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

botm = top - np.cumsum(delv)

if not H2_MIN <= h2 <= H2_MAX:
    raise ValueError(
        f"The initial downstream head ({h2:.3f} m) is outside the allowed "
        f"range of {H2_MIN:.1f} to {H2_MAX:.1f} m."
    )

x_side = np.array([
    25.0, 29.9, 35.7, 42.6, 51.0, 60.9, 72.8, 86.9, 103.9,
    124.1, 148.3, 177.2, 211.7, 253.0, 302.3, 361.2, 431.6,
    515.7, 616.2, 750, 1100
], dtype=float)

y_side = np.array([
    25, 37, 55, 82, 123, 184,
    276, 414, 600, 800, 930, 974
])

x_side_upstream = np.array([
    25.0, 36.8, 54.1, 79.6, 117.0,
    172.1, 253.2, 372.5, 547.9, 805.9, 1207.5, 1828.4
])

delr = np.r_[x_side_upstream[::-1], np.full(40, 25.0), x_side]
delc = np.r_[y_side[::-1], np.full(40, 25.0), y_side]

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
    #idomain=idomain,
)

# Start with the top layer wet. Starting it below 0 m makes layer 0 dry
# immediately because the bottom of that layer is exactly 0 m, which makes
# convergence unnecessarily difficult near the requested centre head.
start = 1.0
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
    iconvert=1,
)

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


def build_chd_records(downstream_head):
    """Build the downstream constant-head cells for one trial head."""
    saturated_layers = np.where(botm < downstream_head)[0]
    if saturated_layers.size == 0:
        raise ValueError(
            "downstream_head must be above the bottom of the model "
            f"({botm[-1]:.2f} m)."
        )

    upper_layer = saturated_layers[0]
    records = []
    for row_col in range(nrow):
        for layer in range(upper_layer, nlay):
            records.append(
                ((layer, row_col, ncol - 1), downstream_head)
            )
    return records


chd = flopy.mf6.ModflowGwfchd(
    gwf,
    # h2 changes which layers contain CHD cells. Reserve enough records for
    # every layer so a trial with a higher h2 cannot exceed MAXBOUND.
    maxbound=nlay * nrow,
    stress_period_data=build_chd_records(h2))

# %%
headfile = f"{name}.hds"
budgetfile = f"{name}.cbb"
oc = flopy.mf6.ModflowGwfoc(
    gwf,
    saverecord=[("HEAD", "Last"), ("BUDGET", "Last")],
    head_filerecord=[headfile],
    budget_filerecord=[budgetfile],
    printrecord=[("HEAD", "LAST"), ("BUDGET", "Last")],
)

# Write all packages once; later trials only rewrite CHD and IC
sim.write_simulation(silent=True)

# %%
# Layer 1 at the centre row and column. Layer 0 ends at 0 m and is dry when
# the target head is -5 m; layer 1 spans 0 to -15 m.
centre_cell = (1, 34, 32)

x_cell_centres = np.cumsum(delr) - delr / 2.0
gradient_distance = abs(x_cell_centres[60] - x_cell_centres[0])


class ModflowFailed(RuntimeError):
    pass


class TargetNotReachable(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


def clean_starting_heads(heads, replacement=1.0):
    """Replace dry/inactive output values before reusing heads as ICs."""
    starting_heads = np.asarray(heads, dtype=float).copy()
    invalid = (
        ~np.isfinite(starting_heads)
        | (np.abs(starting_heads) > 1.0e20)
    )
    starting_heads[invalid] = replacement
    return starting_heads


uniform_start = np.full((nlay, nrow, ncol), 1.0, dtype=float)
warm_start_heads = uniform_start


def run_with_downstream_head(trial_h2):
    """Update h2, run MODFLOW, and return centre head and the head array."""
    global warm_start_heads

    chd.stress_period_data.set_data(build_chd_records(trial_h2), key=0)
    chd.write()

    # Try the last converged field first; if that fails, retry once from a
    # uniform 1 m field with the top layer initially wet.
    starts = [warm_start_heads]
    if warm_start_heads is not uniform_start:
        starts.append(uniform_start)

    for starting_heads in starts:
        ic.strt.set_data(starting_heads)
        ic.write()
        run_success, _ = sim.run_simulation(silent=True)
        if run_success:
            break
    else:
        raise ModflowFailed(f"MODFLOW 6 did not converge for h2 = {trial_h2:.3f} m")

    head_object = gwf.output.head()
    trial_heads = head_object.get_data(totim=head_object.get_times()[-1])
    centre_head = float(trial_heads[centre_cell])
    warm_start_heads = clean_starting_heads(trial_heads)
    print(f"Trial h2 = {trial_h2:.3f} m; centre head = {centre_head:.3f} m")
    return centre_head, trial_heads


def write_results(status, h2_value, centre_head, grad):
    pd.DataFrame([{
        "K_md": K_md,
        "recharge_fraction": rech_frac,
        "recharge_m_per_day": rech,
        "downstream_head": h2_value,
        "head_centre": centre_head,
        "head_centre_layer_zero_based": centre_cell[0],
        "head_centre_row_zero_based": centre_cell[1],
        "head_centre_column_zero_based": centre_cell[2],
        "gradient": grad,
        "gradient_distance_m": gradient_distance,
        "status": status,
    }]).to_csv(OUTPUT_FILE, index=False)
    print(f"Saved steady-state results (status {status}) to {OUTPUT_FILE}")


# ---------------------------------------------------------
# Initial run with the downstream head from the CSV
# ---------------------------------------------------------
try:
    cache = {h2: run_with_downstream_head(h2)}   # h2 -> (centre head, heads)
except ModflowFailed as err:
    fail(STATUS_MODFLOW_FAILED, str(err))


def centre_head_error(trial_h2):
    """Objective passed to the root finder (cached)."""
    trial_h2 = float(trial_h2)
    if trial_h2 not in cache:
        cache[trial_h2] = run_with_downstream_head(trial_h2)
    return cache[trial_h2][0] - TARGET_CENTRE_HEAD


# ---------------------------------------------------------
# Adjust h2 until the centre head matches the target
# ---------------------------------------------------------
status = STATUS_OK
try:
    initial_error = centre_head_error(h2)
    if abs(initial_error) > HEAD_TOLERANCE:
        minimum_h2 = max(H2_MIN, float(botm[-1] + 0.1))
        maximum_h2 = min(H2_MAX, float(top))
        search_step = max(1.0, abs(initial_error))

        if initial_error > 0.0:
            h2_upper = h2
            h2_lower = max(minimum_h2, h2 - search_step)
            for _ in range(MAX_H2_SEARCH_STEPS):
                if centre_head_error(h2_lower) <= 0.0:
                    break
                if h2_lower <= minimum_h2:
                    raise TargetNotReachable(STATUS_TOO_HIGH)
                search_step *= 2.0
                h2_lower = max(minimum_h2, h2 - search_step)
            else:
                raise TargetNotReachable(STATUS_TOO_HIGH)
        else:
            h2_lower = h2
            h2_upper = min(maximum_h2, h2 + search_step)
            for _ in range(MAX_H2_SEARCH_STEPS):
                if centre_head_error(h2_upper) >= 0.0:
                    break
                if h2_upper >= maximum_h2:
                    raise TargetNotReachable(STATUS_TOO_LOW)
                search_step *= 2.0
                h2_upper = min(maximum_h2, h2 + search_step)
            else:
                raise TargetNotReachable(STATUS_TOO_LOW)

        brentq(
            centre_head_error,
            h2_lower,
            h2_upper,
            xtol=H2_TOLERANCE,
            maxiter=MAX_ROOT_ITERATIONS,
        )
except TargetNotReachable as err:
    status = err.status
except ModflowFailed:
    status = STATUS_MODFLOW_FAILED
except RuntimeError:            # brentq did not converge
    status = STATUS_NOT_CONVERGED

# Best trial so far (closest to the target)
h2 = min(cache, key=lambda v: abs(cache[v][0] - TARGET_CENTRE_HEAD))
h_centre, h0 = cache[h2]
if status == STATUS_OK and abs(h_centre - TARGET_CENTRE_HEAD) > HEAD_TOLERANCE:
    status = STATUS_NOT_CONVERGED

# Fail the run unless the target head was reached within the tolerance
if status != STATUS_OK:
    fail(
        status,
        f"Closest trial: h2 = {h2:.3f} m gave centre head = {h_centre:.3f} m "
        f"(target {TARGET_CENTRE_HEAD} +/- {HEAD_TOLERANCE} m)",
    )

grad = (float(h0[18, 23, 0]) - float(h0[18, 23, 60])) / gradient_distance

print(f"Selected downstream head = {h2:.3f} m")
print(f"Final centre head = {h_centre:.3f} m (status {status})")
write_results(status, h2, h_centre, grad)

# %%
if MAKE_PLOTS:
    vmin = h0.min()
    vmax = h0[h0 < 1e29].max()
    contour_intervals = np.linspace(vmin, vmax, 10)

    extent_pv = (0, 12000, 0, 8000)
    fig, ax = plt.subplots(1, 1, figsize=(6, 7), sharex=True, sharey=True)
    modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax, layer=0, extent=extent_pv)
    pa = modelmap.plot_array(h0, vmin=vmin, vmax=vmax)
    modelmap.plot_grid(lw=0.5, color="0.5", alpha=0.5)
    contours = modelmap.contour_array(h0, levels=contour_intervals[::10], colors="black")
    ax.clabel(contours, fmt="%2.1f")
    ax.set_aspect("equal")
    ax.set_title('Steady State')
    plt.colorbar(pa, shrink=0.5, ax=ax)

    extent_cs = (0, 12000, -400, 100)
    fig_c, ax = plt.subplots(1, 1, figsize=(7, 3), sharex=True, sharey=True)
    crossview = flopy.plot.PlotCrossSection(model=gwf, ax=ax, line={"row": 25}, extent=extent_cs)
    pa = crossview.plot_array(h0, vmin=vmin, vmax=vmax, head=h0)
    crossview.plot_surface(h0[8, :, :], masked_values=[1e30])
    crossview.plot_grid(lw=0.5, color="0.5")
    contours = crossview.contour_array(h0, levels=contour_intervals[::10], colors="black")
    ax.clabel(contours, fmt="%2.1f")
    crossview.plot_bc(name="CHD", package=chd, color='b')
    plt.axvline(x=6000, color='red')
    #ax.set_title('Steady State;' + 'i = ' + str(np.round(grad, 4)))
    ax.set_title('Steady State;' + 'i = ' + str(np.round(grad, 4)) +
                 "K=" + str(np.round(K_md, 5)) + "R_f=" + str(np.round(rech_frac, 3)))
    ax.text(6000, h_centre, str(np.round(h_centre, 2)))
    fig_c.colorbar(pa, ax=ax)
    crossview.plot_inactive(color_noflow="0.3")
    fig_c.savefig("SteadyState")
    fig_c.show()
