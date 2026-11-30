import matplotlib.pyplot as plt
import numpy as np
import flopy
import flopy.utils.binaryfile as bf
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.optimize import brentq

# %%

parameters = (
    pd.read_csv(
        "Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)

delv = np.array([100]+ [15] * 14 + [20] + [30] + [40] + [50] + [50], dtype=float)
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

# Use the CSV value as the initial guess. It is adjusted below so that the
# simulated head at the centre of the model is close to TARGET_CENTRE_HEAD.
h2 = float(parameters.loc["downstream_head"])

TARGET_CENTRE_HEAD = -5.0  # m
HEAD_TOLERANCE = 0.11  # m
H2_TOLERANCE = 0.01  # m, stopping tolerance used by the root finder
H2_MIN = -399.9  # m; kept 0.1 m above the model bottom at -400 m
H2_MAX = 0.0  # m
MAX_H2_SEARCH_STEPS = 15
MAX_ROOT_ITERATIONS = 15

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

# delv = np.array([15] * 10 + [20] + [25] + [30] + [35] + [40], dtype=float)

botm = top - np.cumsum(delv)

if not H2_MIN <= h2 <= H2_MAX:
    raise ValueError(
        f"The initial downstream head ({h2:.3f} m) is outside the allowed "
        f"range of {H2_MIN:.1f} to {H2_MAX:.1f} m."
    )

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
    #transient={1: True},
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


chd_rec = build_chd_records(h2)

chd = flopy.mf6.ModflowGwfchd(
    gwf,
    # h2 changes which layers contain CHD cells. Reserve enough records for
    # every layer so a trial with a higher h2 cannot exceed MAXBOUND.
    maxbound=nlay * nrow,
    stress_period_data=chd_rec)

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
h0 = gwf.output.head().get_data(totim=t[0])

# Use layer 1 at the original centre row and column. Layer 0 ends at 0 m and is
# dry when the target head is -5 m. Layer 1 spans 0 to -15 m, so it is the
# appropriate layer in which to evaluate the -5 m centre-head target.
centre_cell = (1, 34, 32)


def clean_starting_heads(heads, replacement=1.0):
    """Replace dry/inactive output values before reusing heads as ICs."""
    starting_heads = np.asarray(heads, dtype=float).copy()
    invalid = (
        ~np.isfinite(starting_heads)
        | (np.abs(starting_heads) > 1.0e20)
    )
    starting_heads[invalid] = replacement
    return starting_heads


# Warm-start each trial from the last successful solution. This is more stable
# for this strongly unconfined model than restarting every trial from 1 m.
warm_start_heads = clean_starting_heads(h0)


def run_with_downstream_head(trial_h2):
    """Update h2, run MODFLOW, and return centre head and the head array."""
    global warm_start_heads

    chd_records = build_chd_records(trial_h2)
    chd.stress_period_data.set_data(chd_records, key=0)

    # Try the last converged field first. If that fails, retry once from a
    # uniform 1 m field with the top layer initially wet.
    trial_starting_heads = [
        warm_start_heads,
        np.full((nlay, nrow, ncol), 1.0, dtype=float),
    ]
    failure_messages = []

    for attempt_number, starting_heads in enumerate(
        trial_starting_heads, start=1
    ):
        ic.strt.set_data(starting_heads)
        sim.write_simulation(silent=True)
        run_success, run_buffer = sim.run_simulation(
            silent=True,
            report=True,
        )
        if run_success:
            break

        failure_messages.append(
            f"Attempt {attempt_number}:\n"
            + "\n".join(str(line) for line in (run_buffer or []))
        )
    else:
        message = "\n".join(failure_messages)
        raise RuntimeError(
            "MODFLOW 6 did not terminate normally after two attempts for "
            f"h2 = {trial_h2:.3f} m.\n{message}"
        )

    head_object = gwf.output.head()
    last_time = head_object.get_times()[-1]
    trial_heads = head_object.get_data(totim=last_time)
    centre_head = float(trial_heads[centre_cell])
    warm_start_heads = clean_starting_heads(trial_heads)
    print(
        f"Trial h2 = {trial_h2:.3f} m; "
        f"centre head = {centre_head:.3f} m"
    )
    return centre_head, trial_heads


# The first simulation above used the downstream head from the parameter CSV.
initial_centre_head = float(h0[centre_cell])
print(
    f"Initial h2 = {h2:.3f} m; "
    f"centre head = {initial_centre_head:.3f} m"
)

if abs(initial_centre_head - TARGET_CENTRE_HEAD) > HEAD_TOLERANCE:
    objective_cache = {h2: initial_centre_head - TARGET_CENTRE_HEAD}

    def centre_head_error(trial_h2):
        """Objective passed to the root finder."""
        trial_h2 = float(trial_h2)
        if trial_h2 not in objective_cache:
            trial_centre_head, _ = run_with_downstream_head(trial_h2)
            objective_cache[trial_h2] = (
                trial_centre_head - TARGET_CENTRE_HEAD
            )
        return objective_cache[trial_h2]

    initial_error = initial_centre_head - TARGET_CENTRE_HEAD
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
                raise RuntimeError(
                    "Could not lower the centre head to the target before "
                    "reaching the bottom of the model."
                )
            search_step *= 2.0
            h2_lower = max(minimum_h2, h2 - search_step)
        else:
            raise RuntimeError("Could not bracket a solution for h2.")
    else:
        h2_lower = h2
        h2_upper = min(maximum_h2, h2 + search_step)
        for _ in range(MAX_H2_SEARCH_STEPS):
            if centre_head_error(h2_upper) >= 0.0:
                break
            if h2_upper >= maximum_h2:
                raise RuntimeError(
                    "Could not raise the centre head to the target before "
                    "reaching the top of the model."
                )
            search_step *= 2.0
            h2_upper = min(maximum_h2, h2 + search_step)
        else:
            raise RuntimeError("Could not bracket a solution for h2.")

    h2 = brentq(
        centre_head_error,
        h2_lower,
        h2_upper,
        xtol=H2_TOLERANCE,
        maxiter=MAX_ROOT_ITERATIONS,
    )

    # Run once at the returned solution so the final model files and h0 both
    # correspond exactly to the selected downstream head.
    h_centre, h0 = run_with_downstream_head(h2)
else:
    h_centre = initial_centre_head

if abs(h_centre - TARGET_CENTRE_HEAD) > HEAD_TOLERANCE:
    raise RuntimeError(
        f"Centre head is {h_centre:.3f} m, which is outside the requested "
        f"tolerance of +/-{HEAD_TOLERANCE:.3f} m."
    )

print(f"Selected downstream head = {h2:.3f} m")
print(f"Final centre head = {h_centre:.3f} m")

vmin, vmax = h0.min(), h0.max()
vmax = h0[h0<1e29].max()
# contour_intervals = np.arange(vmin, vmax, 2)
contour_intervals = np.linspace(vmin, vmax, 10)
# %%
extent_pv = (0, 12000, 0, 8000)
# extent_pv = (5000, 6000, 4000, 5000)

fig, ax = plt.subplots(1, 1, figsize=(6, 7), sharex=True, sharey=True)
#####Steady State#####
modelmap = flopy.plot.PlotMapView(model=gwf, ax=ax, layer=0, extent=extent_pv)
pa = modelmap.plot_array(h0, vmin=vmin, vmax=vmax)

linecollection = modelmap.plot_grid(lw=0.5, color="0.5", alpha = 0.5)
contours = modelmap.contour_array(
    h0,
    levels=contour_intervals[::10],
    colors="black",
)
ax.clabel(contours, fmt="%2.1f")
ax.set_aspect("equal")


ax.set_title('Steady State')

cb = plt.colorbar(pa, shrink=0.5, ax=ax)
#fig.show()
# %%
extent_cs = extent_pv = (0, 12000, -400 ,100)
#extent_cs =  (4500, 6500, -200, 5)

fig_c, ax = plt.subplots(1, 1, figsize=(7, 3), sharex = True, sharey=True)

crossview = flopy.plot.PlotCrossSection(
    model=gwf,
    ax=ax,
    line={"row": 25},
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
ax.clabel(contours, fmt="%2.1f")
crossview.plot_bc(name="CHD", package=chd, color='b')

x_cell_centres = np.cumsum(delr) - delr / 2.0
gradient_distance = abs(x_cell_centres[60] - x_cell_centres[0])
grad = (
    float(h0[18, 23, 0]) - float(h0[18, 23, 60])
) / gradient_distance

results = pd.DataFrame(
    [{
        "K_md": K_md,
        "recharge_fraction": rech_frac,
        "recharge_m_per_day": rech,
        "downstream_head": h2,
        "head_centre": h_centre,
        "head_centre_layer_zero_based": centre_cell[0],
        "head_centre_row_zero_based": centre_cell[1],
        "head_centre_column_zero_based": centre_cell[2],
        "gradient": grad,
        "gradient_distance_m": gradient_distance,
    }]
)
results.to_csv("steady_state_outputs.csv", index=False)
print("Saved steady-state results to steady_state_outputs.csv")

plt.axvline(x=6000, color='red')

ax.set_title('Steady State;'+'i = '+str(np.round(grad, 4))+
             "K="+str(np.round(K_md,5))+"R_f="+str(np.round(rech_frac,3)))
ax.text(6000, h_centre, str(np.round(h_centre, 2)))
cb = fig_c.colorbar(pa, ax=ax)
crossview.plot_inactive(color_noflow="0.3")
fig_c.savefig("SteadyState")
fig_c.show()
