import os
import warnings
import numpy as np
import pandas as pd
import pyemu

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

par_config = pd.read_csv(
    os.path.join(
        "ModelSteadyState",
        "Parameter_input_impr_more.csv"
    )
)

# Small helper that marks a run as finished
with open(os.path.join("ModelSteadyState", "write_status.py"), "w") as f:
    f.write(
        'with open("run_status.csv", "w") as f:\n'
        '    f.write("run,done\\n0,1\\n")\n'
    )

# Example output file so PstFrom can build the instruction file
with open(os.path.join("ModelSteadyState", "run_status.csv"), "w") as f:
    f.write("run,done\n0,1\n")


pf = pyemu.utils.PstFrom(
    original_d="ModelSteadyState",
    new_d="pest_template",
    remove_existing=True,
)

pf.add_parameters(
    filenames="Parameter_input_impr_more.csv",
    par_type="grid",
    index_cols=["name"],
    use_cols=["value"],
    par_name_base=["modelpar"],
    par_style="direct",
    transform="none",
)

pf.mod_sys_cmds.append(
    #"python Tropical_Dewatering_largerArea.py"
    "python Tropical_steadystate_new.py"
)

# Only runs if the model script finished without an error
pf.mod_sys_cmds.append(
    "python write_status.py"
)

pf.add_observations(
    "run_status.csv",
    index_cols=["run"],
    use_cols=["done"],
    prefix="status"
)
# pf.add_observations(
#     "simulated_heads.csv",
#     index_cols=["time"],
#     use_cols=[
#         "OBS_WELL_1",
#         "OBS_WELL_2",
#         "OBS_WELL_3"
#     ],
#     prefix="head"
# )

pst = pf.build_pst(
    "flopy_model.pst"
)
# from chatgpt this function
def find_pest_parameter(model_name):

    key = str(model_name).lower()

    # First try the expected PstFrom naming pattern
    matches = [
        p for p in pst.par_names
        if f"name:{key}" in p.lower()
    ]

    # Fallback
    if len(matches) != 1:
        matches = [
            p for p in pst.par_names
            if key in p.lower()
        ]

    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely match parameter "
            f"'{model_name}'. Found: {matches}"
        )

    return matches[0]

par_name_map = {}

for _, row in par_config.iterrows():

    pname = find_pest_parameter(row["name"])

    pst.parameter_data.loc[pname, "parval1"] = row["value"]
    pst.parameter_data.loc[pname, "parlbnd"] = row["parlbnd"]
    pst.parameter_data.loc[pname, "parubnd"] = row["parubnd"]
    pst.parameter_data.loc[pname, "partrans"] = row["partrans"]

#%% Generate exactly 20 scenarios
n_random = 220

pe = pyemu.ParameterEnsemble.from_uniform_draw(
    pst=pst,
    num_reals=n_random
)

# Give the random runs useful names
pe.index = [
    f"run_{i:02d}"
    for i in range(1, n_random + 1)
]


# Add the original parameter set AFTER modifying random runs
pe.add_base()


#%%
print("\nParameter realizations:")
print(pe)

print("\nMinimum sampled values:")
print(pe.min())

print("\nMaximum sampled values:")
print(pe.max())

pe.to_csv(
    os.path.join(
        "pest_template",
        "sweep_in.csv"
    )
)
#%%
pst.pestpp_options[
    "sweep_parameter_csv_file"
] = "sweep_in.csv"

pst.pestpp_options[
    "sweep_output_csv_file"
] = "sweep_out.csv"


pst.write(
    os.path.join(
        "pest_template",
        "flopy_model.pst"
    )
)
check = pyemu.Pst(os.path.join("pest_template", "flopy_model.pst"))
print("nobs:", check.nobs)
print("template files:", check.template_files)
print("instruction files:", check.instruction_files)
print("output files:", check.output_files)
print([f for f in os.listdir("pest_template") if f.endswith((".tpl", ".ins"))])

#%%
pyemu.os_utils.start_workers(
    worker_dir="pest_template",
    exe_rel_path="..//pestpp-swp.exe",
    pst_rel_path="flopy_model.pst",
    num_workers=4,
    worker_root=".",
    master_dir="pest_sweep",
    cleanup=False,
    verbose=True
)
out = pd.read_csv(os.path.join("pest_sweep", "sweep_out.csv"))
print((out["failed_flag"] == 0).sum(), "successful runs out of", len(out))