# Local testing image for the Vis Arena agent template.
#
# Base image is Microsoft's official Playwright/Python image, pinned to the
# SAME version as requirements.txt (playwright==1.60.0). It ships a working
# Chromium for linux/arm64 built on Ubuntu Noble — needed because Playwright's
# own browser installer refuses to run on bare Ubuntu 26.04 arm64 hosts.
FROM mcr.microsoft.com/playwright/python:v1.60.0-noble

# uv is required at runtime: the vis-arena CLI shells out to
# `uv run --with-requirements requirements.txt ./agent.py ...` so your
# project's requirements.txt is installed fresh (mounted at /workspace, not
# baked in) every time you edit it — no image rebuild needed for dep changes.
RUN pip install --no-cache-dir --break-system-packages uv
ENV PATH="/root/.local/bin:${PATH}"

# Install the vis-arena CLI itself. A plain `pip install git+https://...`
# would recursively clone ALL submodules of the monorepo, including a private
# one (evaluation-server-frontend) that needs SSH creds we don't have — so
# clone shallow/non-recursive ourselves and install just the SDK subfolder.
RUN git clone --quiet --no-recurse-submodules --depth 1 \
      https://github.com/visxgenai/vis-arena.git /opt/vis-arena-src \
    && pip install --no-cache-dir --break-system-packages /opt/vis-arena-src/packages/arena-sdk \
    && rm -rf /opt/vis-arena-src

WORKDIR /workspace

ENTRYPOINT ["vis-arena"]
CMD ["local", "run", ".", "--dataset", "ieee-vis-publications"]
