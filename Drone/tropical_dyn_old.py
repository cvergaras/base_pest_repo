import faulthandler, sys
faulthandler.enable()

import os

# GLM v4 build with NetCDF restart + Path-1 sed_zone_heat (first existing path
# wins: local Mac build, then the devcontainer build). Must be set BEFORE the
# clarena imports below: clarena preloads this libglm ahead of netCDF4/h5py so
# GLM's NETCDF4 restart writes don't fail with "NetCDF: HDF error".
for _glm_lib in (
    "/Users/ver110/Dev/focal_py39/Hackathon/AED_Tools_Private/GLM/",
    "/workspaces/focal_py39/Hackathon/AED_Tools_Private/GLM/",
    "/scratch3/mos105/clarena/clarena/bin/linux/x86_64/GLM"
):
    if os.path.isdir(_glm_lib):
        os.environ['GLM_LIB'] = _glm_lib
        break

from clarena.utils.config import Config
from clarena.core.model import Mf6Model
from clarena.core.species import Species
from clarena.core.glm import GLMModel
from clarena.core.coupling import ClarenaModel
from clarena._pglm import _find_libglm
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import yaml

matplotlib.use("Agg")

print("libglm path:", _find_libglm())

config = Config.from_yaml("config/tropical_dyn.yaml")
# Path-1 lakebed heat conduction: GWE gains the conductive bed flux (ESL) and
# GLM loses the same energy via prescribed per-zone sediment heat. Needs
# use_sediment=True below so the &sediment zones are emitted, and a GLM build
# with sed_zone_heat support (falls back to disabled with a warning otherwise).
config.use_lakebed_conduction = True

os.environ["PATH"] = "/workspaces/focal_py39/2025/clarena/bin:" + os.environ.get("PATH", "")
print(os.environ.get("PATH"))

#with open("config/tropical_dyn.yaml", "r") as f:
#    yaml_config = yaml.safe_load(f)

parameters = (
    pd.read_csv("Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)
#Kw = parameters[yaml_config["glm"]["light"]["Kw"]]
config.glm.light.Kw = float(parameters.loc["K_w"])


species = []

mf6_model = Mf6Model(
    config=config,
    species=species,
    workspace="MF6model/modflow6model",
    scale=1,
    save_frequency=1,
)
print("three")

# GWE initial temperatures from the observed January 2020 profile (NT.csv,
# depths in m below surface, negative downward). Interpolated to the model's
# layer centres; layers deeper than the profile (-100 m) take the deepest
# observed value.
nt = pd.read_csv("NT.csv")
print("two")
top = mf6_model.gwf.dis.top.array[0, 0]
botm = mf6_model.gwf.dis.botm.array[:, 0, 0]
layer_tops = np.concatenate(([top], botm[:-1]))
layer_centers = (layer_tops + botm) / 2.0
ic_temps = np.interp(layer_centers, nt["Depth"].values, nt["Jan-20"].values)
mf6_model.create_ic_package(temperatures=list(ic_temps))
print("one")
# Constant-temperature boundary at the topmost layer, held for the whole
# simulation at the same January 2020 value used for that layer's IC.

mf6_model.create_ctp_package(layers=[0], temperatures=[float(ic_temps[0])])
print("stops?")

# Budget output: keep the lake budget (gwf_tropical.lak.cbb, ~10 KB per step, read
# by postprocessing_plots.py) but not the groundwater cell-by-cell flows
# (gwf_tropical.cbb, ~10 MB per step). MF6 needs oc.save_budget: true in the yaml
# to write either file, so the flows are switched off package by package here.
# Must run before initialize_api(), which rewrites the MF6 input files.
mf6_model.gwf.name_file.save_flows = None
for _pkg in mf6_model.gwf.packagelist:
    for _opt in ("save_flows", "save_specific_discharge", "save_saturation"):
        if hasattr(_pkg, _opt):
            setattr(_pkg, _opt, None)

mf6_model.initialize_api()
print("here")
glm_model = GLMModel.from_modflow(
    mf6_model=mf6_model,
    config=config,
    new_workspace="GLMmodel/GLM_tropical",
    species=[s.name for s in species],
    use_aed=False,
    use_sediment=True,
    use_glm_library=True,
    use_glm_met=False,
    glm_version=4,
)
print("hi")

coupled_model = ClarenaModel(
    mf6_model=mf6_model,
    glm_models=[glm_model],
    average_conc=False,
    coupling_params={
        "coupling_frequency": 1,
        "save_inflow_outflow_archive": "GLMmodel/GLM_tropical/output",
        "write_inflow_csv_to_disk": True,
        "save_inflow_outflow_frequency": 1,
    },
)
print("hello")

coupled_model.run(
    splitting_mode="sequential",
    verbosity="INFO",
    silent_glm=False,
    constant_lake=False,
    glm_only=False,
    show_progress=True,
    finalize=True,
)

print("the_end")