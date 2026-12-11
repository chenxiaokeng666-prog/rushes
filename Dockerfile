# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Rushes, CPU only: the CLI with ffmpeg and the asr, align, cut and audio extras, as a non-root user.
#
#   docker build -t rushes .
#   docker run --rm -v "$PWD/my-take:/work/my-take" -v rushes-cache:/cache rushes run my-take --profile talking-head
#
# /work is the working directory (mount your takes under it); /cache holds downloaded models (`rushes models fetch`)
# and the range cache, so mount a named volume there to keep them between runs. The image runs as uid 1000; if your
# files belong to another user, add --user "$(id -u):$(id -g)".
# Python dependencies come from uv.lock with hashes, so an image build resolves exactly what CI tested.
# Base images are pinned by digest; bump the tag and the digest together.

ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG NODE_IMAGE=node:22.24.0-trixie-slim@sha256:8aab0e10f343ab58893adc2250a47ec2bd1d3bf0d255e2d971a3045abbaea4e1
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490

FROM ${UV_IMAGE} AS uv
FROM --platform=$BUILDPLATFORM ${UV_IMAGE} AS uv-build

# --- the web UI (rushes serve), built once on the build platform: its output is plain static files --------------------
FROM --platform=$BUILDPLATFORM ${NODE_IMAGE} AS ui
WORKDIR /src/ui
ENV DO_NOT_TRACK=1 npm_config_fund=false npm_config_audit=false npm_config_update_notifier=false
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --ignore-scripts
COPY ui/ ./
RUN npm run build

# --- the wheel (pure Python) and a hash-pinned requirements file from uv.lock, both built on the build platform ----------
FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS build
COPY --from=uv-build /uv /usr/local/bin/uv
ARG EXTRAS="asr,align,cut,audio"
ENV UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY . .
COPY --from=ui /src/ui/dist ui/dist
# hadolint ignore=SC2086
RUN set -eu; extras=""; IFS=,; for e in $EXTRAS; do extras="$extras --extra $e"; done; unset IFS; \
    RUSHES_UI_PREBUILT=1 uv build --wheel -o /dist --build-constraint scripts/build-constraints.txt --require-hashes; \
    uv export --frozen --no-dev --no-emit-project --format requirements.txt $extras -o /dist/requirements.txt

# --- runtime ---------------------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime
# Debian's FFmpeg (libx264, libass, ...) with the base image's security updates; packages are not version-pinned.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core fontconfig \
 && rm -rf /var/lib/apt/lists/*
ENV VIRTUAL_ENV=/opt/rushes UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=build,source=/dist,target=/dist \
    uv venv --python /usr/local/bin/python3 /opt/rushes \
 && uv pip install --require-hashes -r /dist/requirements.txt \
 && uv pip install --no-deps /dist/rushes-*.whl
RUN groupadd --gid 1000 rushes \
 && useradd --uid 1000 --gid 1000 --home-dir /var/lib/rushes --create-home --shell /usr/sbin/nologin rushes \
 && mkdir -p /work /cache \
 && chown rushes:rushes /work /cache \
 && chmod 1777 /work /cache /var/lib/rushes
ENV PATH=/opt/rushes/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    RUSHES_CACHE=/cache \
    HF_HOME=/cache/huggingface
USER 1000:1000
WORKDIR /work
ENTRYPOINT ["rushes"]
CMD ["--help"]
