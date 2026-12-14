#!/bin/sh
# Build an offline install bundle on a connected machine.
#
#   deploy/bundle/build_bundle.sh [--out DIR] [--models MANIFEST] [--profiles "s3 observability"]
#                                 [--no-build] [--no-node] [--version TAG]
#
# Produces <out>/adbi-platform-<version>.tar (+ .sha256) holding:
#   images/*.tar + images/images.tsv   every image the compose files run
#   models/* + models.manifest.json    weights listed in --models
#   repo/                              compose files, .env examples, configs, infra, deploy
#   manifest.json                      sha256 + size of every payload file
#
# Built images keep the exact names compose gives them, so the offline host
# runs `docker compose up` without building. Needs docker, python3, git.
# Full guide: docs/platform/install.md (Offline install).

set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd)

OUT_DIR="$REPO_DIR/dist"
MODELS=""
PROFILES=""
BUILD=1
NODE=1
VERSION=$(git -C "$REPO_DIR" describe --tags --always --dirty 2>/dev/null || date -u +%Y%m%d%H%M)

die() { printf 'build_bundle: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

while [ "$#" -gt 0 ]; do
	case "$1" in
	--out) OUT_DIR=$2; shift 2 ;;
	--models) MODELS=$2; shift 2 ;;
	--profiles) PROFILES=$2; shift 2 ;;
	--no-build) BUILD=0; shift ;;
	--no-node) NODE=0; shift ;;
	--version) VERSION=$2; shift 2 ;;
	-h | --help) sed -n '2,16p' "$0"; exit 0 ;;
	*) die "unknown option: $1" ;;
	esac
done

command -v docker >/dev/null 2>&1 || die "docker not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
[ -z "$MODELS" ] || [ -f "$MODELS" ] || die "--models $MODELS not found"

cd "$REPO_DIR"

# The compose files refuse to render without their required values and both
# read env_file: .env. Placeholders here only satisfy interpolation for
# `config`/`build`/`pull`; nothing runs.
CREATED_ENV=0
if [ ! -f .env ]; then
	cp .env.example .env
	CREATED_ENV=1
fi
cleanup() {
	[ "$CREATED_ENV" -eq 0 ] || rm -f "$REPO_DIR/.env"
}
trap cleanup EXIT INT TERM

POSTGRES_PASSWORD=${POSTGRES_PASSWORD:-bundle-placeholder}
INNGEST_EVENT_KEY=${INNGEST_EVENT_KEY:-00}
INNGEST_SIGNING_KEY=${INNGEST_SIGNING_KEY:-00}
DOCIE_DB_HOST=${DOCIE_DB_HOST:-192.0.2.1}
DOCIE_SERVING_ADVERTISE_HOST=${DOCIE_SERVING_ADVERTISE_HOST:-192.0.2.2}
DOCIE_SERVING_PUBLISH_IP=${DOCIE_SERVING_PUBLISH_IP:-192.0.2.2}
export POSTGRES_PASSWORD INNGEST_EVENT_KEY INNGEST_SIGNING_KEY \
	DOCIE_DB_HOST DOCIE_SERVING_ADVERTISE_HOST DOCIE_SERVING_PUBLISH_IP

PROFILE_ARGS=""
for _profile in $PROFILES; do
	PROFILE_ARGS="$PROFILE_ARGS --profile $_profile"
done

central() {
	# shellcheck disable=SC2086 # PROFILE_ARGS is a word list by design
	docker compose -f docker-compose.yml $PROFILE_ARGS "$@"
}
node() {
	docker compose -f docker-compose.serving-node.yml "$@"
}

if [ "$BUILD" -eq 1 ]; then
	say "Building images"
	central build
	[ "$NODE" -eq 0 ] || node build
fi
say "Pulling upstream images"
central pull --ignore-buildable --quiet

IMAGES=$( {
	central config --images
	[ "$NODE" -eq 0 ] || node config --images
} | sort -u)
[ -n "$IMAGES" ] || die "no images listed by docker compose config --images"

STAGE="$OUT_DIR/adbi-platform-$VERSION"
[ ! -e "$STAGE" ] || die "$STAGE already exists; remove it or pass --version"
mkdir -p "$STAGE/images" "$STAGE/models" "$STAGE/repo"
: >"$STAGE/images/images.tsv"

say "Saving images to $STAGE/images"
for _ref in $IMAGES; do
	_id=$(docker image inspect --format '{{.Id}}' "$_ref" 2>/dev/null) ||
		die "image $_ref is not present locally (build or pull it first)"
	_file="images/$(printf '%s' "$_ref" | tr '/:@' '___').tar"
	docker save -o "$STAGE/$_file" "$_ref"
	printf '%s\t%s\t%s\n' "$_ref" "$_id" "$_file" >>"$STAGE/images/images.tsv"
	say "  $_ref -> $_file"
done

if [ -n "$MODELS" ]; then
	say "Staging models from $MODELS"
	python3 "$SCRIPT_DIR/verify_bundle.py" stage-models "$MODELS" "$STAGE"
fi

say "Copying deployment files"
git -C "$REPO_DIR" archive --format=tar HEAD -- \
	docker-compose.yml docker-compose.serving-node.yml \
	.env.example .env.serving-node.example \
	configs infra deploy scripts/healthcheck.py |
	tar -xf - -C "$STAGE/repo"

python3 "$SCRIPT_DIR/verify_bundle.py" seal "$STAGE"
python3 "$SCRIPT_DIR/verify_bundle.py" verify "$STAGE"

ARCHIVE="$OUT_DIR/adbi-platform-$VERSION.tar"
tar -cf "$ARCHIVE" -C "$OUT_DIR" "adbi-platform-$VERSION"
(cd "$OUT_DIR" && sha256sum "adbi-platform-$VERSION.tar" >"adbi-platform-$VERSION.tar.sha256")
say ""
say "Bundle: $ARCHIVE"
say "Ship it with its .sha256 and run deploy/bundle/load_bundle.sh on the target."
