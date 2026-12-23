import os
import sys
import warnings
import pandas as pd
import pyemu

warnings.filterwarnings("ignore")

MODEL_D = "Drone"
TEMPLATE_D = "pest_template"
MASTER_D = "pest_sweep"
PAR_FILE = "Parameter_input_impr_more.csv"
MODEL_OUT = "steady_state_outputs.csv"    # written by the model script
OBS_FILE = "ss_obs.csv"                   # same file plus a fixed 'row' column
N_RUNS = 200
N_WORKERS = 200

# Use this exact Python (must have flopy, pyemu, pandas) for every model run
PY = f'"{sys.executable}"' if " " in sys.executable else sys.executable
# ---------------------------------------------------------
# Helper scripts run before/after each model run
# ---------------------------------------------------------
with open(os.path.join(MODEL_D, "clean_outputs.py"), "w") as f:
    f.write(
        "import os\n"
        f"for fn in ['{MODEL_OUT}', '{OBS_FILE}']:\n"
        "    if os.path.exists(fn):\n"
        "        os.remove(fn)\n"
    )

with open(os.path.join(MODEL_D, "add_row_index.py"), "w") as f:
    f.write(
        "import pandas as pd\n"
        f"df = pd.read_csv('{MODEL_OUT}')\n"
        "df.insert(0, 'row', range(len(df)))\n"
        f"df.to_csv('{OBS_FILE}', index=False)\n"
    )

# Example output so PstFrom can build the instruction file
example = os.path.join(MODEL_D, MODEL_OUT)
if not os.path.exists(example):
    raise FileNotFoundError(f"Run the model once in {MODEL_D} to create {MODEL_OUT}")
ss = pd.read_csv(example)
ss.insert(0, "row", range(len(ss)))
ss.to_csv(os.path.join(MODEL_D, OBS_FILE), index=False)

# ---------------------------------------------------------
# Build the PEST interface
# ---------------------------------------------------------
with open(os.path.join(MODEL_D, "run_model.sh"), "w", newline="\n") as f:
    f.write(
        "#!/bin/bash\n"
        "LOG=/scratch3/mos105/pest/run_debug.log\n"
        'echo "$(date) start pwd=$(pwd) host=$(hostname)" >> $LOG\n'
        f"{sys.executable} forward_run.py > forward_run.log 2>&1\n"
        'echo "$(date) exit=$? pwd=$(pwd)" >> $LOG\n'
    )
pf = pyemu.utils.PstFrom(original_d=MODEL_D, new_d=TEMPLATE_D, remove_existing=True)

pf.add_parameters(
    filenames=PAR_FILE,
    par_type="grid",
    index_cols=["name"],
    use_cols=["value"],
    par_name_base=["modelpar"],
    par_style="direct",
    transform="none",
)

pf.mod_sys_cmds.append(f"{PY} clean_outputs.py")
pf.mod_sys_cmds.append(f"{PY} Tropical_steadystate_no_deact_strict.py")
pf.mod_sys_cmds.append(f"{PY} add_row_index.py")   # only reached if the model succeeded
pf.mod_sys_cmds.append(f"{PY} Tropical_Dewatering_new_no_deact_fixed.py")
pf.mod_sys_cmds.append(f"{PY} tropical_dyn_old.py")
pf.mod_sys_cmds.append(f"{PY} postprocessing_woTracer.py")
pf.mod_sys_cmds.append(f"{PY} postprocessing_plots.py")
pf.mod_sys_cmds.append(f"{PY} plot_cross_section_v2.py")


pf.add_observations(
    OBS_FILE,
    index_cols=["row"],
    use_cols=[c for c in ss.columns if c != "row"],
    prefix="ss",
)

pf.add_observations(
    "zone_max_alt.csv",
    prefix="alt"
)

pf.add_observations(
    "zone_wt_drawdown.csv",
    prefix="ddn"
)

#pf.add_observations(
#    "zone_wt_levels.csv",
#    prefix="lev"
#)

pf.add_observations(
    "zone_wt_ratio.csv",
    prefix="rat"
)



pst = pf.build_pst("flopy_model.pst")
pst.model_command = ["bash run_model.sh"]
# ---------------------------------------------------------
# Initial values, bounds and transforms from the CSV
# ---------------------------------------------------------
cfg = pd.read_csv(os.path.join(MODEL_D, PAR_FILE))
cfg.index = cfg["name"].str.lower()

# PstFrom names end in "..._name:<name>"; map them back to the CSV names
short_to_pest = {p.split("_name:")[-1]: p for p in pst.par_names}
pest_names = [short_to_pest[n] for n in cfg.index]   # KeyError if a CSV row is missing

pd_ = pst.parameter_data
for pcol, ccol in [("parval1", "value"), ("parlbnd", "parlbnd"),
                   ("parubnd", "parubnd"), ("partrans", "partrans")]:
    pd_.loc[pest_names, pcol] = cfg[ccol].values

# ---------------------------------------------------------
# Random parameter sets (uniform within CSV bounds;
# partrans = "log" -> uniform in log space, "fixed" -> not varied)
# ---------------------------------------------------------
pe = pyemu.ParameterEnsemble.from_uniform_draw(pst=pst, num_reals=N_RUNS)
pe.index = [f"run_{i:03d}" for i in range(1, N_RUNS + 1)]
pe.add_base()
pe.to_csv(os.path.join(TEMPLATE_D, "sweep_in.csv"))

pest_to_short = {v: k for k, v in short_to_pest.items()}
print(pd.DataFrame({"min": pe.min(), "max": pe.max()}).rename(index=pest_to_short))

# ---------------------------------------------------------
# Sweep options and control file
# ---------------------------------------------------------
pst.pestpp_options["sweep_parameter_csv_file"] = "sweep_in.csv"
pst.pestpp_options["sweep_output_csv_file"] = "sweep_out.csv"
pst.pestpp_options["overdue_resched_fac"] = 2   # restart runs taking > 2x the average
pst.pestpp_options["overdue_giveup_fac"] = 4    # abandon runs taking > 4x the average
pst.write(os.path.join(TEMPLATE_D, "flopy_model.pst"))

print(f"{pst.npar_adj} adjustable parameters, {pst.nobs} observations, "
      f"instruction files: {pst.instruction_files}")

# ---------------------------------------------------------
# Run the sweep
# ---------------------------------------------------------
pyemu.os_utils.start_workers(
    worker_dir=TEMPLATE_D,
    exe_rel_path="pestpp-swp",
    pst_rel_path="flopy_model.pst",
    num_workers=N_WORKERS,
    worker_root=".",
    master_dir=MASTER_D,
    local="127.0.0.1",
    cleanup=False,
    verbose=True,
)

# ---------------------------------------------------------
# Collect successful runs: sampled parameters + model outputs
# ---------------------------------------------------------
out = pd.read_csv(os.path.join(MASTER_D, "sweep_out.csv"))
out.columns = out.columns.str.lower()
ok = out[out["failed_flag"] == 0].copy()

obs_short = pst.observation_data["usecol"].to_dict() \
    if "usecol" in pst.observation_data.columns else {}
ok = ok.rename(columns=obs_short).set_index("input_run_id")

pars = pd.read_csv(os.path.join(TEMPLATE_D, "sweep_in.csv"), index_col=0)
pars.columns = ["par_" + pest_to_short.get(c.lower(), c) for c in pars.columns]
pars.index = pars.index.astype(str).str.lower()
ok.index = ok.index.astype(str).str.lower()

results = pars.join(ok, how="inner")
results.to_csv(os.path.join(MASTER_D, "sweep_results_successful.csv"))
print(f"{len(ok)} successful runs out of {len(out)}")
