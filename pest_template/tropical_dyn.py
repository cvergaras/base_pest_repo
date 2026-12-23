import os

# GLM v4 build with NetCDF restart + Path-1 sed_zone_heat (SUSE 15.5 build in AED_Moser_Vergara). Must be set BEFORE the
# clarena imports below: clarena preloads this libglm ahead of netCDF4/h5py so
# GLM's NETCDF4 restart writes don't fail with "NetCDF: HDF error".
# An already-set GLM_LIB (e.g. HPC module, or a patched test build) wins.
if not os.environ.get("GLM_LIB"):
    for _glm_lib in (
        "/scratch3/projects/pitlakes/AED_Moser_Vergara/binaries/SUSE/15.5/pglm_latest/",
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
import flopy
import matplotlib

matplotlib.use("Agg")

print("libglm path:", _find_libglm())

config = Config.from_yaml("config/tropical_dyn.yaml")

# Keep the coupled recovery in sync with tropical_pre.py's new_perlen/new_nstp.
# Unset = the production 100 years (36000 d / 1440 steps of 25 d) from the yaml.
_perlen = os.environ.get("RECOVERY_PERLEN")
_nstp = os.environ.get("RECOVERY_NSTP")
if _perlen or _nstp:
    _p = config.mf6.tdis.perioddata[0]
    if _perlen:
        _p.perlen = float(_perlen)
    if _nstp:
        _p.nstp = int(_nstp)
    print(f"recovery period overridden: perlen={_p.perlen} nstp={_p.nstp}")
# Path-1 lakebed heat conduction: GWE gains the conductive bed flux (ESL) and
# GLM loses the same energy via prescribed per-zone sediment heat. Needs
# use_sediment=True below so the &sediment zones are emitted, and a GLM build
# with sed_zone_heat support (falls back to disabled with a warning otherwise).
config.use_lakebed_conduction = True

# GLM parameters for this realisation, read from the parameter CSV that
# pestpp-swp writes into the worker directory (same file tropical_pre.py uses).
parameters = (
    pd.read_csv("Parameter_input_impr_more.csv")
    .set_index("name")["value"]
)
config.glm.light.Kw = float(parameters.loc["K_w"])                      # &light Kw
config.glm.meteorology.wind_factor = float(parameters.loc["windsheltering"])  # &meteorology wind_factor
print(f"GLM parameters from CSV: Kw={config.glm.light.Kw} "
      f"wind_factor={config.glm.meteorology.wind_factor}")

# Coupled recharge must use the SAMPLED recharge_fraction, not the fixed yaml
# value. clarena sets the RCH rate each coupling window as
#     rch_rate = (window-mean met rainfall) * rainfall_recharge_factor
# (core/model.py). With the yaml's fixed 0.25 every realisation recovered under
# an identical 0.296 m/yr, while tropical_pre.py had equilibrated the initial
# condition to rain_d * recharge_fraction -- a median 0.047 m/yr. That made the
# handover discontinuous (x6 at the median, x3320 at the driest, higher in
# 429/500 realisations), so every one of those started filling from step 1
# regardless of its parameters, and recharge_fraction had NO influence on the
# recovery it was sampled to control.
config.mf6.rch.rainfall_recharge_factor = float(parameters.loc["recharge_fraction"])
print(f"coupled rainfall_recharge_factor from CSV: "
      f"{config.mf6.rch.rainfall_recharge_factor}  (was a fixed 0.25)")

os.environ["PATH"] = "/scratch3/projects/pitlakes/AED_Moser_Vergara/binaries/SUSE/15.5/glm_latest:/scratch3/projects/pitlakes/AED_Moser_Vergara/binaries/SUSE/15.5/pglm_latest:" + os.environ.get("PATH", "")
print(os.environ.get("PATH"))

# ---------------------------------------------------------------------------
# Tracer released from the pit-wall sediment zones once they are flooded.
# GLM/AED mechanics (verified standalone): with benthic_mode=2 clarena defines
# one sediment zone per MODFLOW layer the lake touches; AED benthic fluxes act
# only on the wetted part of each zone, so a zone above the lake stage releases
# nothing until the stage reaches it. aed_tracer cannot take per-zone rates,
# so the tracer is carried by aed_silica (SIL_rsi: conservative when no
# reactant variable / phytoplankton is active) with its sediment flux taken per
# zone from the aed_sed_const2d table (Fsed_rsi_variable = 'SDF_Fsed_rsi').
# ---------------------------------------------------------------------------
# TRACER_MODE (env var, default "zones"):
#   "zones"   - aed_silica carrier (SIL_rsi) with per-zone Fsed from aed_sed_const2d
#   "uniform" - plain aed_tracer (TRC_tr1) with ONE Fsed over all wetted bed
#               (aed_tracer takes Fsed in g/m2/s in this build -> converted below)
TRACER_MODE = os.environ.get("TRACER_MODE", "zones")
TRACER_NAME = "SIL_rsi" if TRACER_MODE == "zones" else "TRC_tr1"
TRACER_FSED_WALL = 10.0          # mmol/m2/d released by wall zones (top above the initial lake stage)
TRACER_FSED_SUBMERGED = 0.0      # mmol/m2/d for zones fully below the initial stage (e.g. pit floor)
with open("tracer_name.txt", "w") as _f:   # read by postprocessing.py / lake_obs.py
    _f.write(TRACER_NAME + "\n")

species = [
    Species(
        name=TRACER_NAME,
        initial_concentration=0.0,   # aquifer starts tracer-free
        boundary_concentration=0.0,  # no tracer at CHD / recharge boundaries
    )
]

# ---------------------------------------------------------------------------
# Lake initial stage: continue from the end of the MF6 run in tropical_pre.py.
# clarena otherwise starts BOTH the MF6 LAK 'strt' (Mf6Model) and the GLM lake
# depth (GLMModel.from_modflow) from the fixed yaml value mf6.chd.lake_level
# (-78.71 m, i.e. 11.3 m of water above a -90 m floor whatever the actual pit).
# ---------------------------------------------------------------------------
_tmpl = flopy.mf6.MFSimulation.load(
    sim_ws=config.original_model_path, exe_name="mf6", verbosity_level=0
)
_gwf = _tmpl.get_model("gwf_tropical")
_lak = _gwf.get_package("lak")
stage_mf6 = float(_lak.packagedata.array["strt"][0])  # last stage of the mining/recovery run
_top, _botm = _gwf.dis.top.array, _gwf.dis.botm.array
_cd = _lak.connectiondata.array
# pit floor = top of the cells below the lake (vertical LAK connections)
pit_floor = min(
    float((_top if l == 0 else _botm[l - 1])[i, j])
    for (l, i, j), t in zip(_cd["cellid"], _cd["claktype"])
    if str(t).lower() == "vertical"
)
# clarena builds the GLM morphometry in 1 m steps down from the grid top, so
# its lake bottom is the pit floor rounded to that grid.
lake_bottom = float(_top[0, 0] - np.floor((_top[0, 0] - pit_floor) / 1.0) * 1.0)
MIN_LAKE_DEPTH = 1.0  # m; GLM cannot start from an empty lake (min_layer_thick = 0.5 m)
lake_depth0 = stage_mf6 - lake_bottom
if lake_depth0 < MIN_LAKE_DEPTH:
    print(f"WARNING: MF6 lake stage {stage_mf6:.2f} m is only {lake_depth0:.2f} m above "
          f"the pit floor {lake_bottom:.2f} m (dry pit); starting GLM with {MIN_LAKE_DEPTH} m")
    lake_depth0 = MIN_LAKE_DEPTH
config.lake_level = lake_bottom + lake_depth0  # drives MF6 LAK strt AND GLM lake_depth

# Sediment zones as clarena derives them: one per MODFLOW layer the lake
# touches, boundaries = layer tops above the pit floor (height above bottom).
_lay_floor = max(int(l) for (l, i, j), t in zip(_cd["cellid"], _cd["claktype"]) if str(t).lower() == "vertical") - 1
_zone_tops = []
for _k in range(_lay_floor, -1, -1):
    _ztop = float(_top[0, 0] if _k == 0 else _botm[_k - 1, 0, 0])
    _zone_tops.append(round(_ztop - lake_bottom, 6))
_zone_tops = sorted(set(z for z in _zone_tops if z > 0))
_fsed = [TRACER_FSED_WALL if zt > lake_depth0 else TRACER_FSED_SUBMERGED for zt in _zone_tops]
_aed_dir = os.path.join("GLMmodel", "GLM_tropical", "AED")
os.makedirs(_aed_dir, exist_ok=True)
if TRACER_MODE == "uniform":
    with open(os.path.join(_aed_dir, "aed.nml"), "w") as _f:
        _f.write(f"""&aed_models
   models = 'aed_tracer'
/
&aed_tracer
   num_tracers = 1
   decay = 0.0
   Fsed = {TRACER_FSED_WALL / 86400.0:.6e}
   settling = 0
   resuspension = 0
/
""")
else:
  with open(os.path.join(_aed_dir, "aed.nml"), "w") as _f:
    _f.write(f"""&aed_models
   models = 'aed_sedflux', 'aed_silica'
/
&aed_sedflux
   sedflux_model = 'Constant2D'
/
&aed_sed_const2d
   n_zones = {len(_zone_tops)}
   active_zones = {', '.join(str(i + 1) for i in range(len(_zone_tops)))}
   Fsed_rsi = {', '.join(f'{v:g}' for v in _fsed)}
/
&aed_silica
   rsi_initial = 0.0
   Fsed_rsi = 0.0
   Ksed_rsi = 30.0
   theta_sed_rsi = 1.0
   silica_reactant_variable = ''
   Fsed_rsi_variable = 'SDF_Fsed_rsi'
/
""")
print(f"AED tracer mode={TRACER_MODE} name={TRACER_NAME}; zones (height above pit floor): tops={_zone_tops} "
      f"Fsed per zone={_fsed if TRACER_MODE == 'zones' else 'uniform ' + str(TRACER_FSED_WALL)} mmol/m2/d "
      f"(initial lake depth {lake_depth0:.2f} m)")
# lake starts tracer-free (2 profile points x 1 species)
config.initial_species_concentrations = [0.0, 0.0]
config.glm.init_profiles.wq_init_vals = [0.0, 0.0]
print(f"Lake initial stage from MF6: {stage_mf6:.2f} m (pit floor {lake_bottom:.2f} m) "
      f"-> coupled run starts at {config.lake_level:.2f} m, depth {lake_depth0:.2f} m")

mf6_model = Mf6Model(
    config=config,
    species=species,
    workspace="MF6model/modflow6model",
    scale=1,
    save_frequency=1,
)

# GWE initial temperatures from the observed January 2020 profile (NT.csv,
# depths in m below surface, negative downward). Interpolated to the model's
# layer centres; layers deeper than the profile (-100 m) take the deepest
# observed value.
nt = pd.read_csv("NT.csv")
top = mf6_model.gwf.dis.top.array[0, 0]
botm = mf6_model.gwf.dis.botm.array[:, 0, 0]
layer_tops = np.concatenate(([top], botm[:-1]))
layer_centers = (layer_tops + botm) / 2.0
ic_temps = np.interp(layer_centers, nt["Depth"].values, nt["Jan-20"].values)
mf6_model.create_ic_package(temperatures=list(ic_temps))

# Constant-temperature boundary at the topmost layer, held for the whole
# simulation at the same January 2020 value used for that layer's IC.
mf6_model.create_ctp_package(layers=[0], temperatures=[float(ic_temps[0])])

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

# GLM initial profile: uniform, equal to the groundwater background.
#   salinity    = background_salt_concentration (yaml, also the MF6 IC/boundary)
#   temperature = top-layer initial groundwater temperature (NT.csv profile,
#                 also the constant-temperature boundary above); use
#                 config.initial_temperature instead for the yaml GWE value.
LAKE_INIT_SALT = float(config.background_salt_concentration)
LAKE_INIT_TEMP = float(ic_temps[0])
_h_top = max(lake_depth0 - 0.05, 0.5)  # keep the top profile point just below lake_depth
# clarena keeps the yaml block nested (config.glm.init_profiles) and mirrors it
# to flat legacy attributes; set both so the nml is written from these values.
config.glm.init_profiles.the_heights = [0.0, _h_top]
config.glm.init_profiles.the_depths = [0.0, _h_top]
config.glm.init_profiles.the_temps = [LAKE_INIT_TEMP, LAKE_INIT_TEMP]
config.glm.init_profiles.the_sals = [LAKE_INIT_SALT, LAKE_INIT_SALT]
config.initial_heights = [0.0, _h_top]
config.initial_depths = [0.0, _h_top]
config.initial_temperatures = [LAKE_INIT_TEMP, LAKE_INIT_TEMP]
config.initial_salinities = [LAKE_INIT_SALT, LAKE_INIT_SALT]
print(f"GLM initial profile: depth {lake_depth0:.2f} m, T={LAKE_INIT_TEMP:.2f} C, "
      f"S={LAKE_INIT_SALT} (uniform, background)")

# Binary mode: GLM_BINARY overrides clarena's bundled bin/<os>/<arch>/glm+ lookup
# (from_modflow does not take a binary path; the lookup is a module-level helper).
if os.environ.get("GLM_MODE", "library") == "binary" and os.environ.get("GLM_BINARY"):
    import clarena.core.glm as _clarena_glm
    _clarena_glm.get_glm_binary = lambda _p=os.path.abspath(os.environ["GLM_BINARY"]): _p
    print(f"GLM binary override: {os.environ['GLM_BINARY']}")

glm_model = GLMModel.from_modflow(
    mf6_model=mf6_model,
    config=config,
    new_workspace="GLMmodel/GLM_tropical",
    species=[s.name for s in species],
    use_aed=True,
    use_sediment=True,
    # GLM_MODE=binary runs the glm+ executable as a subprocess per coupling step
    # (no in-process re-initialisation, so no library patch needed); default =
    # in-process library mode (needs the patched libglm.so for AED runs).
    use_glm_library=(os.environ.get("GLM_MODE", "library") != "binary"),
    use_glm_met=False,
    glm_version=4,
)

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



coupled_model.run(
    splitting_mode="sequential",
    verbosity="INFO",
    silent_glm=False,
    constant_lake=False,
    glm_only=False,
    show_progress=True,
    finalize=True,
)

# Completion marker for run.sh: a Fortran STOP inside libglm/libaed ends this
# process with exit code 0, which set -e cannot detect.
with open("coupled_done.flag", "w") as _f:
    _f.write("ok\n")
print("COUPLED RUN COMPLETE")
