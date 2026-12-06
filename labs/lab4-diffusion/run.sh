#!/bin/sh
# Host entry point: build once and run the full CPU pipeline in Docker.
set -eu
docker compose build
exec docker compose run --rm all "$@"
