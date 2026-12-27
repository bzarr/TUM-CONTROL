# TUM-CONTROL: nominal and stochastic NMPC (acados + HPIPM) in closed loop with a separate
# vehicle model. CPU only, headless.
#
#   docker build -t tum-control:demo .
#   docker run --rm tum-control:demo                     # demo: IROS static SNMPC + ACC replays
#   docker run --rm tum-control:demo python docker/run_case.py --controller snmpc \
#          --track modena --disturbance table2 --correct-assumption --seed 3 --out /tmp/out/case.npz
#   docker run --rm -v "$PWD/out:/out" -e OUT_DIR=/out tum-control:demo bash docker/run_all.sh   # all runs
#
# acados v0.4.3 is the release current at the last upstream commit (January 2025, "compatibility
# to new acados version"). BLASFEO_TARGET=GENERIC gives a slower image for CPUs without AVX2.
FROM python:3.9-slim-bookworm

ARG JOBS=2
ARG ACADOS_VERSION=v0.4.3
ARG TERA_VERSION=v0.0.34
ARG BLASFEO_TARGET=X64_INTEL_HASWELL
ARG HPIPM_TARGET=AVX

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates cmake curl g++ gcc git make \
    && rm -rf /var/lib/apt/lists/*

ENV ACADOS_SOURCE_DIR=/opt/acados
RUN git clone --depth 1 --branch ${ACADOS_VERSION} https://github.com/acados/acados.git /opt/acados \
    && cd /opt/acados \
    && git submodule update --init --depth 1 external/blasfeo external/hpipm \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBLASFEO_TARGET=${BLASFEO_TARGET} \
         -DHPIPM_TARGET=${HPIPM_TARGET} -DACADOS_WITH_QPOASES=OFF -DACADOS_EXAMPLES=OFF \
         -DACADOS_INSTALL_DIR=/opt/acados \
    && cmake --build build --target install -j "${JOBS}" \
    && rm -rf build .git \
    && mkdir -p bin \
    && curl -fsSL -o bin/t_renderer \
         "https://github.com/acados/tera_renderer/releases/download/${TERA_VERSION}/t_renderer-${TERA_VERSION}-linux" \
    && chmod 755 bin/t_renderer

# Versions of requirements.txt without the Qt packages (no display). torch is imported by the
# controllers but missing in requirements.txt; the CPU build is enough.
RUN pip install --no-cache-dir "setuptools<70" wheel \
    && pip install --no-cache-dir casadi==3.5.5 chaospy==4.3.13 Cython==0.29.35 future-fstrings==1.2.0 \
         imageio==2.25.1 matplotlib==3.5.3 numpoly==1.2.8 numpy==1.24.2 pandas==1.5.3 Pillow==9.5.0 \
         PyYAML==6.0.1 scipy==1.11.1 seaborn==0.12.2 \
         typing_extensions==4.12.2 filelock==3.16.1 sympy==1.13.3 networkx==3.2.1 jinja2==3.1.4 fsspec==2024.10.0 \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.1.2 \
    && pip install --no-cache-dir --no-build-isolation -e /opt/acados/interfaces/acados_template

ENV LD_LIBRARY_PATH=/opt/acados/lib \
    TUM_CONTROL_DIR=/opt/tum-control \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

COPY . /opt/tum-control
WORKDIR /opt/tum-control

RUN useradd --create-home demo
USER demo
CMD ["bash", "docker/run_demo.sh"]
