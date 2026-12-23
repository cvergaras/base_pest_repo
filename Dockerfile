# syntax=docker/dockerfile:1.7
#
# Runtime image for the PEST++ / MODFLOW 6 / GLM (clarena) pit-lake workflow.
#
# Contains: Python 3.11, flopy, pyemu, netCDF4, scipy, pandas, matplotlib,
# pyyaml, modflowapi, clarena (+ glm-py), MODFLOW 6 (mf6 + libmf6.so),
# PEST++ (pestpp-swp, pestpp-ies, ...), and GLM v4 (glm + libglm.so) compiled
# from AED_Tools_Private_2026 (NetCDF restart + sed_zone_heat).
#
# clarena and the AED/GLM sources are sibling repositories, passed in as named
# build contexts (needs BuildKit / Docker 23+):
#
#   docker build -t pitlakes \
#     --build-context clarena=../clarena \
#     --build-context aed=../AED_Tools_Private_2026 .
#
# or simply:  docker compose build
#
# The repo is NOT copied into the image; mount it at /work at run time.

ARG PYTHON_VERSION=3.11
ARG DEBIAN_RELEASE=trixie

###############################################################################
# Stage 1: compile GLM (executable + libglm.so) against the system NetCDF
###############################################################################
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS glm-build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran make git \
        libnetcdf-dev libhdf5-dev libgd-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=aed . /src/aed
WORKDIR /src/aed

# The source tree may hold objects/libraries from a macOS or Windows build:
# remove them so everything is rebuilt for Linux.
RUN for d in GLM libutil libplot libaed-*; do \
        [ -d "$d" ] || continue; \
        find "$d" -type f \( -name '*.o' -o -name '*.mod' -o -name '*.a' \
             -o -name '*.so' -o -name '*.dylib' -o -name '*.dll' \) -delete; \
    done \
    && rm -f GLM/glm GLM/glm+ \
    && chmod +x build_glm.sh GLM/vers.sh

# --with-lib     : also build libglm.so (used by clarena in-process, "pglm")
# --no-gui       : no X11 / plotting window
# --dont-package : stop after compiling (no .deb packaging)
RUN sh ./build_glm.sh --with-lib --no-gui --dont-package \
    && mkdir -p /opt/glm \
    && cp GLM/glm GLM/libglm.so /opt/glm/ \
    && cp -r GLM/pglm /opt/glm/ \
    && ! ldd /opt/glm/libglm.so /opt/glm/glm | grep 'not found'

###############################################################################
# Stage 2: runtime
###############################################################################
FROM python:${PYTHON_VERSION}-slim-${DEBIAN_RELEASE} AS runtime

ARG MF6_VERSION=6.6.0
ARG PESTPP_VERSION=

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# Runtime libraries for GLM / MODFLOW / PEST++, plus the -dev packages needed
# to build netCDF4 from source (see below).
RUN apt-get update && apt-get install -y --no-install-recommends \
        gfortran gcc g++ git curl ca-certificates unzip pkg-config \
        libgfortran5 libgomp1 \
        libnetcdf-dev netcdf-bin libhdf5-dev libgd3 \
    && rm -rf /var/lib/apt/lists/*

# netCDF4 is built from source against the system libnetcdf/libhdf5 that GLM
# also links to. The PyPI wheel bundles its own HDF5; two HDF5 copies in one
# process is what gives "NetCDF: HDF error" on GLM restart writes.
RUN pip install --upgrade pip setuptools wheel \
    && pip install --no-binary netCDF4 "netCDF4>=1.6" \
    && pip install \
        "numpy" "pandas" "scipy" "matplotlib" "pyyaml" "seaborn" \
        "flopy" "pyemu" "modflowapi" "gsw" "imageio" "distro"

# clarena (pulls glm-py from github.com/cvergaras/glm-py)
COPY --from=clarena . /src/clarena
RUN pip install /src/clarena && rm -rf /src/clarena

# MODFLOW 6 (same release as clarena's bundled libmf6.so) and PEST++.
# libmf6.so is also placed where clarena looks first (clarena/bin/linux/).
RUN get-modflow --repo modflow6 --release-id ${MF6_VERSION} \
        --subset mf6,libmf6.so,zbud6 /usr/local/bin \
    && if [ -n "${PESTPP_VERSION}" ]; then \
           get-pestpp --release-id ${PESTPP_VERSION} /usr/local/bin; \
       else \
           get-pestpp /usr/local/bin; \
       fi \
    && CLARENA_BIN="$(python -c 'import clarena, pathlib; print(pathlib.Path(clarena.__file__).parent / "bin" / "linux")')" \
    && mkdir -p "$CLARENA_BIN" \
    && ln -sf /usr/local/bin/libmf6.so "$CLARENA_BIN/libmf6.so" \
    && ln -sf /usr/local/bin/mf6 "$CLARENA_BIN/mf6"

# GLM from stage 1
COPY --from=glm-build /opt/glm /opt/glm
ENV GLM_LIB=/opt/glm \
    PATH=/opt/glm:${PATH} \
    LD_LIBRARY_PATH=/opt/glm:/usr/local/bin

# Compatibility with paths hard-coded for the cluster:
#   forward_run.py / run_model.sh call /home/mos105/envs/pitlakes/bin/python
#   run_model.sh logs to /scratch3/mos105/pest/run_debug.log
RUN mkdir -p /home/mos105/envs/pitlakes/bin /scratch3/mos105/pest \
    && ln -s "$(command -v python)" /home/mos105/envs/pitlakes/bin/python

# Smoke test: every library imports, every executable resolves, and clarena
# finds both libmf6 and libglm.
RUN python - <<'EOF'
import flopy, pyemu, netCDF4, scipy, pandas, numpy, matplotlib, yaml, modflowapi
from clarena.utils.binaries import get_libmf6_path
from clarena._pglm import _find_libglm
import ctypes, shutil
print("flopy", flopy.__version__, "| pyemu", pyemu.__version__,
      "| netCDF4", netCDF4.__version__, "(libnetcdf", netCDF4.__netcdf4libversion__, ")")
print("libmf6:", get_libmf6_path())
print("libglm:", _find_libglm()); ctypes.CDLL(_find_libglm())
for exe in ("mf6", "glm", "pestpp-swp", "pestpp-ies", "pestpp-glm"):
    assert shutil.which(exe), f"{exe} not on PATH"
    print(exe, "->", shutil.which(exe))
EOF
RUN mf6 -v

WORKDIR /work
CMD ["bash"]
