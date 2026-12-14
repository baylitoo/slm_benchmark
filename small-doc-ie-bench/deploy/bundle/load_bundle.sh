#!/bin/sh
# Load an offline bundle on a host without registry access.
#
#   deploy/bundle/load_bundle.sh BUNDLE_DIR                 verify + docker load
#   deploy/bundle/load_bundle.sh --register-models BUNDLE_DIR -- <compose -f args>
#
# The first form verifies every file against manifest.json, loads each image
# and checks the loaded image id matches the one recorded at build time.
# Then run deploy/install.sh from BUNDLE_DIR/repo and start the stack with
# `--no-build --pull never`.
#
# --register-models copies each weight from models.manifest.json into the
# running `serving` container of the given compose project and registers it
# with `docie-serving store add-gguf` under its catalog name.

set -eu

REGISTER=0
if [ "${1:-}" = "--register-models" ]; then
	REGISTER=1
	shift
fi
[ "$#" -ge 1 ] || { sed -n '2,14p' "$0"; exit 2; }
BUNDLE=$(CDPATH='' cd -- "$1" && pwd)
shift
if [ "${1:-}" = "--" ]; then
	shift
fi

die() { printf 'load_bundle: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

command -v python3 >/dev/null 2>&1 || die "python3 not found"
VERIFY="$BUNDLE/repo/deploy/bundle/verify_bundle.py"
[ -f "$VERIFY" ] || VERIFY="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)/verify_bundle.py"

if [ "$REGISTER" -eq 1 ]; then
	[ "$#" -gt 0 ] || die "--register-models needs the compose -f arguments after --"
	[ -f "$BUNDLE/models.manifest.json" ] || die "no models.manifest.json in $BUNDLE"
	python3 - "$BUNDLE/models.manifest.json" <<'EOF' |
import json, sys
for m in json.load(open(sys.argv[1]))["models"]:
    print("\t".join([m["name"], m["family"], m["file"], m.get("mmproj", "")]))
EOF
	while IFS="$(printf '\t')" read -r _name _family _file _mmproj; do
		_target="/tmp/docie-bundle-$(basename "$_file")"
		docker compose "$@" cp "$BUNDLE/$_file" "serving:$_target" </dev/null
		if [ -n "$_mmproj" ]; then
			_proj="/tmp/docie-bundle-$(basename "$_mmproj")"
			docker compose "$@" cp "$BUNDLE/$_mmproj" "serving:$_proj" </dev/null
			docker compose "$@" exec -T serving docie-serving store add-gguf "$_target" \
				--name "$_name" --family "$_family" --mmproj "$_proj" </dev/null
		else
			docker compose "$@" exec -T serving docie-serving store add-gguf "$_target" \
				--name "$_name" --family "$_family" </dev/null
		fi
		say "registered $_name ($_family)"
	done
	exit 0
fi

command -v docker >/dev/null 2>&1 || die "docker not found"
say "Verifying $BUNDLE"
python3 "$VERIFY" verify "$BUNDLE" || die "bundle failed verification; do not load it"

TAB=$(printf '\t')
while IFS="$TAB" read -r _ref _id _file; do
	[ -n "$_ref" ] || continue
	say "Loading $_ref"
	docker load -i "$BUNDLE/$_file" >/dev/null </dev/null
	_loaded=$(docker image inspect --format '{{.Id}}' "$_ref" 2>/dev/null || true)
	[ "$_loaded" = "$_id" ] || die "$_ref loaded as '$_loaded', bundle recorded '$_id'"
done <"$BUNDLE/images/images.tsv"

say ""
say "Images loaded. Next:"
say "  cd $BUNDLE/repo && deploy/install.sh --role central   (or --role node ...)"
say "  docker compose -f <base> -f <override> up -d --no-build --pull never"
[ ! -f "$BUNDLE/models.manifest.json" ] ||
	say "  $0 --register-models $BUNDLE -- -f <base> -f <override>"
