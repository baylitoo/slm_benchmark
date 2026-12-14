#!/bin/sh
# ADBI AI Platform installer: central control plane or serving node, on Linux.
#
#   deploy/install.sh                                   # interactive
#   deploy/install.sh --role central --yes              # unattended central
#   deploy/install.sh --role node --yes \
#       --from-central ./central.env --central-ip 10.8.0.1 --node-ip 10.8.0.7
#
# Checks prerequisites, creates or completes .env (secrets are generated once
# and never overwritten), writes the role's compose override, prints next
# steps. Safe to re-run. Starts nothing: `docker compose up` stays yours.
# Full guide: docs/platform/install.md

set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd)

ROLE=""
ASSUME_YES=0
DRY_RUN=0
SKIP_CHECKS=0
INSECURE_DEV=0
ENV_FILE="$REPO_DIR/.env"
ANSWERS=""
FROM_CENTRAL=""
CENTRAL_IP=""
NODE_IP=""
NODE_ID=""
FLEET_IP=""
MEM_LIMIT=""
DB_PORT="5432"
INNGEST_PORT="8288"
CONNECT_PORT="8289"
SETS_FILE=$(mktemp)
KEY_FILE=$(mktemp)
trap 'rm -f "$SETS_FILE" "$KEY_FILE"' EXIT INT TERM

MIN_DOCKER="24.0.0"
MIN_COMPOSE="2.20.0"

FAILURES=0
WARNINGS=0

say() { printf '%s\n' "$*"; }
ok() { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; WARNINGS=$((WARNINGS + 1)); }
fail() { printf '  [FAIL] %s\n' "$*"; FAILURES=$((FAILURES + 1)); }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

usage() {
	cat <<'EOF'
Usage: deploy/install.sh [options]

  --role central|node     what this machine runs (asked when omitted)
  --yes                   non-interactive: never prompt, fail on missing input
  --dry-run               check and show the plan; write nothing
  --env-file PATH         the .env to create or complete (default: <repo>/.env)
  --answers PATH          KEY=VALUE file applied to the .env (overrides prompts)
  --set KEY=VALUE         one value to apply (repeatable)
  --skip-checks           record prerequisite failures as warnings
  --insecure-dev          central: leave API authentication OFF (local trials only)

central:
  --fleet-ip IP           this host's private (WireGuard) address; publishes
                          Postgres and Inngest on it for serving nodes.
                          Omit for a single-machine install.

node:
  --from-central PATH     a copy of the central .env (shared secrets come from it)
  --central-ip IP         the central host's WireGuard address
  --node-ip IP            this node's WireGuard address
  --node-id NAME          unique node id (recommended under a PaaS)
  --mem-limit SIZE        container RAM ceiling, e.g. 12g
  --db-port N             central Postgres port (default 5432)
  --inngest-port N        central Inngest HTTP port (default 8288)
  --connect-port N        central Inngest Connect port (default 8289)
EOF
}

add_set() {
	case "$1" in
	*=*) printf '%s\n' "$1" >>"$SETS_FILE" ;;
	*) die "--set expects KEY=VALUE, got '$1'" ;;
	esac
}

need_arg() {
	[ "$#" -ge 2 ] || die "$1 needs a value"
}

while [ "$#" -gt 0 ]; do
	case "$1" in
	--role) need_arg "$@"; ROLE=$2; shift 2 ;;
	--yes | -y) ASSUME_YES=1; shift ;;
	--dry-run) DRY_RUN=1; shift ;;
	--skip-checks) SKIP_CHECKS=1; shift ;;
	--insecure-dev) INSECURE_DEV=1; shift ;;
	--env-file) need_arg "$@"; ENV_FILE=$2; shift 2 ;;
	--answers) need_arg "$@"; ANSWERS=$2; shift 2 ;;
	--set) need_arg "$@"; add_set "$2"; shift 2 ;;
	--from-central) need_arg "$@"; FROM_CENTRAL=$2; shift 2 ;;
	--central-ip) need_arg "$@"; CENTRAL_IP=$2; shift 2 ;;
	--node-ip) need_arg "$@"; NODE_IP=$2; shift 2 ;;
	--node-id) need_arg "$@"; NODE_ID=$2; shift 2 ;;
	--fleet-ip) need_arg "$@"; FLEET_IP=$2; shift 2 ;;
	--mem-limit) need_arg "$@"; MEM_LIMIT=$2; shift 2 ;;
	--db-port) need_arg "$@"; DB_PORT=$2; shift 2 ;;
	--inngest-port) need_arg "$@"; INNGEST_PORT=$2; shift 2 ;;
	--connect-port) need_arg "$@"; CONNECT_PORT=$2; shift 2 ;;
	-h | --help) usage; exit 0 ;;
	*) usage >&2; die "unknown option: $1" ;;
	esac
done

interactive() {
	[ "$ASSUME_YES" -eq 0 ] && [ -t 0 ]
}

# ask VAR "question" "default"
ask() {
	_var=$1
	_question=$2
	_default=${3:-}
	eval "_current=\${$_var}"
	if [ -n "$_current" ]; then
		return 0
	fi
	if interactive; then
		if [ -n "$_default" ]; then
			printf '%s [%s]: ' "$_question" "$_default"
		else
			printf '%s: ' "$_question"
		fi
		IFS= read -r _answer || _answer=""
		[ -n "$_answer" ] || _answer=$_default
	else
		_answer=$_default
	fi
	eval "$_var=\$_answer"
}

# version_ge 2.24.1 2.20.0 -> true
version_ge() {
	_a=$1
	_b=$2
	for _i in 1 2 3; do
		_x=$(printf '%s' "$_a" | cut -d. -f"$_i" | tr -cd '0-9')
		_y=$(printf '%s' "$_b" | cut -d. -f"$_i" | tr -cd '0-9')
		_x=${_x:-0}
		_y=${_y:-0}
		[ "$_x" -gt "$_y" ] && return 0
		[ "$_x" -lt "$_y" ] && return 1
	done
	return 0
}

# env_value KEY -> its value in an existing $ENV_FILE (quotes stripped), else empty
env_value() {
	[ -f "$ENV_FILE" ] || return 0
	sed -n "s/^$1=//p" "$ENV_FILE" | tail -n 1 | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'\$/\1/"
}

is_ipv4() {
	printf '%s' "$1" | grep -Eq '^([0-9]{1,3}\.){3}[0-9]{1,3}$'
}

tcp_probe() {
	_host=$1
	_port=$2
	if command -v nc >/dev/null 2>&1; then
		nc -z -w 3 "$_host" "$_port" >/dev/null 2>&1
	elif command -v python3 >/dev/null 2>&1; then
		python3 -c 'import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 3).close()' \
			"$_host" "$_port" >/dev/null 2>&1
	else
		return 2
	fi
}

# ---------------------------------------------------------------- role
if [ -z "$ROLE" ]; then
	if interactive; then
		ask ROLE "Role for this machine (central / node)" "central"
	else
		die "--role central|node is required with --yes or without a terminal"
	fi
fi
case "$ROLE" in
central | node) ;;
*) die "role must be 'central' or 'node', got '$ROLE'" ;;
esac

if [ "$ROLE" = "central" ]; then
	MIN_RAM_GB=8
	REC_RAM_GB=16
	MIN_DISK_GB=40
else
	MIN_RAM_GB=4
	REC_RAM_GB=8
	MIN_DISK_GB=20
fi

say "ADBI AI Platform installer -- role: $ROLE$( [ "$DRY_RUN" -eq 1 ] && printf ' (dry run)')"
say "Repository: $REPO_DIR"
say ""

# ---------------------------------------------------------------- checks
say "Prerequisites"

check_fail() {
	if [ "$SKIP_CHECKS" -eq 1 ]; then warn "$* (ignored: --skip-checks)"; else fail "$*"; fi
}

if [ "$(uname -s)" = "Linux" ]; then
	ok "Linux $(uname -r)"
else
	check_fail "this installer targets Linux; found $(uname -s)"
fi

if command -v docker >/dev/null 2>&1; then
	DOCKER_VERSION=$(docker version --format '{{.Server.Version}}' 2>/dev/null || true)
	if [ -z "$DOCKER_VERSION" ]; then
		check_fail "docker is installed but the daemon is not reachable (is it running, is this user in the docker group?)"
	elif version_ge "$DOCKER_VERSION" "$MIN_DOCKER"; then
		ok "Docker Engine $DOCKER_VERSION"
	else
		check_fail "Docker Engine $DOCKER_VERSION is older than $MIN_DOCKER"
	fi
	COMPOSE_VERSION=$(docker compose version --short 2>/dev/null | sed 's/^v//' || true)
	if [ -z "$COMPOSE_VERSION" ]; then
		check_fail "the Docker Compose v2 plugin is missing ('docker compose', not 'docker-compose')"
	elif version_ge "$COMPOSE_VERSION" "$MIN_COMPOSE"; then
		ok "Docker Compose $COMPOSE_VERSION"
	else
		check_fail "Docker Compose $COMPOSE_VERSION is older than $MIN_COMPOSE"
	fi
else
	check_fail "docker not found: install Docker Engine >= $MIN_DOCKER with the compose plugin"
fi

ARCH=$(uname -m)
case "$ARCH" in
x86_64 | amd64)
	if [ -r /proc/cpuinfo ] && grep -qw avx2 /proc/cpuinfo; then
		ok "CPU supports AVX2"
	else
		check_fail "CPU lacks AVX2: the bundled llama-server is built with AVX2 and would stop with an illegal instruction"
	fi
	;;
*)
	warn "CPU architecture $ARCH: AVX2 check skipped; the published images target x86_64"
	;;
esac

if [ -r /proc/meminfo ]; then
	MEM_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
	MEM_GB=$(((MEM_KB + 524288) / 1048576))
	if [ "$MEM_GB" -lt "$MIN_RAM_GB" ]; then
		check_fail "${MEM_GB} GiB RAM; a $ROLE needs at least ${MIN_RAM_GB} GiB"
	elif [ "$MEM_GB" -lt "$REC_RAM_GB" ]; then
		warn "${MEM_GB} GiB RAM; ${REC_RAM_GB} GiB or more recommended for a $ROLE"
	else
		ok "${MEM_GB} GiB RAM"
	fi
else
	warn "cannot read /proc/meminfo; RAM not checked"
fi

disk_free_gb() {
	df -Pk "$1" 2>/dev/null | awk 'NR == 2 {print int($4 / 1024 / 1024)}'
}
DOCKER_ROOT=""
if command -v docker >/dev/null 2>&1; then
	DOCKER_ROOT=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)
fi
for _path in "$REPO_DIR" ${DOCKER_ROOT:+"$DOCKER_ROOT"}; do
	_free=$(disk_free_gb "$_path")
	if [ -z "$_free" ]; then
		warn "cannot read free space for $_path"
	elif [ "$_free" -lt "$MIN_DISK_GB" ]; then
		check_fail "${_free} GiB free on $_path; at least ${MIN_DISK_GB} GiB needed (images + model weights)"
	else
		ok "${_free} GiB free on $_path"
	fi
done

if command -v python3 >/dev/null 2>&1; then
	ok "python3 $(python3 -c 'import platform; print(platform.python_version())')"
	HAVE_PYTHON=1
else
	HAVE_PYTHON=0
	if [ "$ROLE" = "node" ]; then
		check_fail "python3 not found: a node .env is merged from the central one by deploy/lib/envgen.py"
	else
		warn "python3 not found: falling back to the minimal shell .env generator"
	fi
fi

for _file in .env.example docker-compose.yml docker-compose.serving-node.yml; do
	[ -f "$REPO_DIR/$_file" ] || check_fail "$_file missing from $REPO_DIR (run from a full checkout or bundle)"
done

# ---------------------------------------------------------------- answers
say ""
say "Configuration"

if [ "$ROLE" = "central" ]; then
	ask FLEET_IP "Private (WireGuard) IP for serving nodes to reach Postgres/Inngest, empty for one machine" ""
	if [ -n "$FLEET_IP" ]; then
		is_ipv4 "$FLEET_IP" || die "--fleet-ip '$FLEET_IP' is not an IPv4 address"
		[ "$FLEET_IP" != "0.0.0.0" ] || die "--fleet-ip must be one private address, never 0.0.0.0"
		add_set "POSTGRES_BIND_HOST=$FLEET_IP"
		add_set "INNGEST_BIND_HOST=$FLEET_IP"
		ok "Postgres and Inngest will publish on $FLEET_IP (recreates those containers on an existing stack)"
	else
		ok "single machine: Postgres and Inngest stay on loopback"
	fi
else
	ask FROM_CENTRAL "Path to a copy of the central .env" ""
	if [ ! -f "$ENV_FILE" ] && [ -z "$FROM_CENTRAL" ]; then
		die "a new node needs --from-central: POSTGRES_PASSWORD and the Inngest keys must equal the central's"
	fi
	[ -z "$FROM_CENTRAL" ] || [ -f "$FROM_CENTRAL" ] || die "--from-central $FROM_CENTRAL not found"
	ask CENTRAL_IP "Central host WireGuard IP" ""
	ask NODE_IP "This node's WireGuard IP" ""
	# A rerun keeps the node's identity and RAM ceiling unless overridden.
	_node_id=$(env_value DOCIE_SERVING_NODE_ID)
	[ -n "$_node_id" ] || _node_id=$(hostname 2>/dev/null | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9-')
	_mem_limit=$(env_value DOCIE_SERVING_MEM_LIMIT)
	ask NODE_ID "Node id (unique in the fleet)" "$_node_id"
	ask MEM_LIMIT "Container RAM ceiling (DOCIE_SERVING_MEM_LIMIT)" "${_mem_limit:-8g}"
	[ -n "$CENTRAL_IP" ] || die "--central-ip is required for a node"
	[ -n "$NODE_IP" ] || die "--node-ip is required for a node"
	is_ipv4 "$CENTRAL_IP" || die "--central-ip '$CENTRAL_IP' is not an IPv4 address"
	is_ipv4 "$NODE_IP" || die "--node-ip '$NODE_IP' is not an IPv4 address"
	case "$NODE_IP" in
	0.0.0.0 | 127.*) die "--node-ip must be this node's private address, not $NODE_IP" ;;
	esac
	add_set "DOCIE_DB_HOST=$CENTRAL_IP"
	add_set "DOCIE_DB_PORT=$DB_PORT"
	add_set "DOCIE_SERVING_ADVERTISE_HOST=$NODE_IP"
	add_set "DOCIE_SERVING_PUBLISH_IP=$NODE_IP"
	add_set "INNGEST_BASE_URL=http://$CENTRAL_IP:$INNGEST_PORT"
	add_set "INNGEST_CONNECT_GATEWAY_URL=ws://$CENTRAL_IP:$CONNECT_PORT/v0/connect"
	add_set "INNGEST_DEV=0"
	[ -z "$NODE_ID" ] || add_set "DOCIE_SERVING_NODE_ID=$NODE_ID"
	[ -z "$MEM_LIMIT" ] || add_set "DOCIE_SERVING_MEM_LIMIT=$MEM_LIMIT"

	if command -v ip >/dev/null 2>&1; then
		if ip -4 -o addr show 2>/dev/null | grep -q " $NODE_IP/"; then
			ok "$NODE_IP is assigned on this host"
		else
			warn "$NODE_IP is not assigned to any interface here: is the WireGuard tunnel up? (sudo wg-quick up <profile>)"
		fi
	fi
	if command -v wg >/dev/null 2>&1; then
		ok "wireguard-tools present"
	else
		warn "wireguard-tools not installed; the node reaches central over the WireGuard tunnel"
	fi
	for _port in "$DB_PORT" "$INNGEST_PORT" "$CONNECT_PORT"; do
		if tcp_probe "$CENTRAL_IP" "$_port"; then
			ok "central $CENTRAL_IP:$_port reachable"
		else
			_rc=$?
			if [ "$_rc" -eq 2 ]; then
				warn "no nc or python3: central $CENTRAL_IP:$_port not probed"
			else
				warn "central $CENTRAL_IP:$_port unreachable: check the tunnel and the central POSTGRES_BIND_HOST / INNGEST_BIND_HOST"
			fi
		fi
	done
fi

if [ "$FAILURES" -gt 0 ]; then
	say ""
	die "$FAILURES prerequisite check(s) failed; fix them or re-run with --skip-checks"
fi

# ---------------------------------------------------------------- .env
say ""
say "Environment file: $ENV_FILE"

run_envgen() {
	set -- --role "$ROLE" --example "$REPO_DIR/.env.example" --env "$ENV_FILE"
	if [ "$ROLE" = "node" ]; then
		set -- "$@" --node-example "$REPO_DIR/.env.serving-node.example"
		[ -z "$FROM_CENTRAL" ] || set -- "$@" --from-central "$FROM_CENTRAL"
	fi
	[ -z "$ANSWERS" ] || set -- "$@" --answers "$ANSWERS"
	while IFS= read -r _pair; do
		[ -n "$_pair" ] && set -- "$@" --set "$_pair"
	done <"$SETS_FILE"
	[ "$DRY_RUN" -eq 0 ] || set -- "$@" --dry-run
	if [ "$ROLE" = "central" ]; then
		if [ "$INSECURE_DEV" -eq 1 ]; then
			set -- "$@" --insecure-dev
		else
			set -- "$@" --key-out "$KEY_FILE"
		fi
	fi
	python3 "$SCRIPT_DIR/lib/envgen.py" "$@"
}

gen_secret() {
	if command -v openssl >/dev/null 2>&1; then
		openssl rand -hex 32
	else
		od -An -N32 -tx1 /dev/urandom | tr -d ' \n'
	fi
}

# Central-only fallback without python3: fill empty secrets, apply --set.
shell_envgen() {
	if [ "$DRY_RUN" -eq 1 ]; then
		say "  dry run: would create/complete $ENV_FILE without python3 (secrets + --set only)"
		return 0
	fi
	[ -f "$ENV_FILE" ] || { cp "$REPO_DIR/.env.example" "$ENV_FILE"; chmod 600 "$ENV_FILE"; }
	for _key in POSTGRES_PASSWORD INNGEST_EVENT_KEY INNGEST_SIGNING_KEY API_KEY_ENCRYPTION_KEY STUDIO_SESSION_SECRET; do
		if grep -q "^$_key=..*" "$ENV_FILE"; then
			say "  kept      $_key"
		elif grep -q "^$_key=\$" "$ENV_FILE"; then
			_tmp=$(mktemp)
			sed "s/^$_key=\$/$_key=$(gen_secret)/" "$ENV_FILE" >"$_tmp" && cat "$_tmp" >"$ENV_FILE"
			rm -f "$_tmp"
			say "  generated $_key"
		else
			printf '%s=%s\n' "$_key" "$(gen_secret)" >>"$ENV_FILE"
			say "  generated $_key"
		fi
	done
	if [ "$INSECURE_DEV" -eq 1 ]; then
		printf 'AUTH_REQUIRED=false\n' >>"$SETS_FILE"
	else
		printf 'AUTH_REQUIRED=true\n' >>"$SETS_FILE"
		if ! grep -q '^API_KEYS=..*' "$ENV_FILE"; then
			_opkey=$(gen_secret)
			printf 'API_KEYS=%s:operator\n' "$_opkey" >>"$SETS_FILE"
			printf '%s\n' "$_opkey" >"$KEY_FILE"
			say "  generated API_KEYS"
		else
			say "  kept      API_KEYS"
		fi
	fi
	while IFS= read -r _pair; do
		[ -n "$_pair" ] || continue
		_key=${_pair%%=*}
		_tmp=$(mktemp)
		grep -v "^$_key=" "$ENV_FILE" >"$_tmp" || true
		printf '%s\n' "$_pair" >>"$_tmp"
		cat "$_tmp" >"$ENV_FILE"
		rm -f "$_tmp"
		case "$_key" in API_KEYS) ;; *) say "  set       $_key" ;; esac
	done <"$SETS_FILE"
}

if [ "$HAVE_PYTHON" -eq 1 ]; then
	run_envgen || die "could not complete $ENV_FILE (see the envgen message above)"
else
	shell_envgen
fi

# ---------------------------------------------------------------- override
if [ "$ROLE" = "central" ]; then
	BASE_COMPOSE="docker-compose.yml"
	OVERRIDE="docker-compose.central.override.yml"
	TEMPLATE="$SCRIPT_DIR/templates/central.override.yml"
else
	BASE_COMPOSE="docker-compose.serving-node.yml"
	OVERRIDE="docker-compose.serving-node.override.yml"
	TEMPLATE="$SCRIPT_DIR/templates/node.override.yml"
fi

say ""
if [ -f "$REPO_DIR/$OVERRIDE" ]; then
	ok "$OVERRIDE exists, left as is (compare with $TEMPLATE after an upgrade)"
elif [ "$DRY_RUN" -eq 1 ]; then
	ok "would write $OVERRIDE from $TEMPLATE"
else
	cp "$TEMPLATE" "$REPO_DIR/$OVERRIDE"
	ok "wrote $OVERRIDE"
fi

# ---------------------------------------------------------------- next steps
COMPOSE="docker compose -f $BASE_COMPOSE -f $OVERRIDE"
say ""
say "Next steps (run from $REPO_DIR):"
if [ "$ROLE" = "central" ]; then
	cat <<EOF
  1. Review $ENV_FILE (secrets were generated where empty; keep a copy off this host).
  2. Build and start:       $COMPOSE up -d --build
  3. Check health:          $COMPOSE ps
  4. Open the Studio:       http://<this host>:\${STUDIO_PORT:-3000}
EOF
	if [ -n "$FLEET_IP" ]; then
		cat <<EOF
  5. For each serving node, copy $ENV_FILE to it securely and run there:
       deploy/install.sh --role node --from-central ./central.env --central-ip $FLEET_IP --node-ip <node WireGuard IP>
EOF
	fi
else
	cat <<EOF
  1. Pre-flight the node:   $COMPOSE run --rm serving docie-serving doctor --probe-ports
  2. Start it:              $COMPOSE up -d
  3. Confirm a fresh heartbeat for ${NODE_ID:-this node} on the Studio Fleet page.
  4. Delete the copied central .env from this host once the node is healthy.
EOF
fi
if [ "$WARNINGS" -gt 0 ]; then
	say ""
	say "$WARNINGS warning(s) above; see docs/platform/install.md (Troubleshooting)"
fi

if [ "$ROLE" = "central" ] && [ "$INSECURE_DEV" -eq 1 ]; then
	cat <<'EOF'

!!! INSECURE DEV MODE: AUTH_REQUIRED=false. Anyone who can reach the API can
!!! deploy models, read runs and issue keys. Never expose this host. Re-run
!!! without --insecure-dev to turn authentication on.
EOF
elif [ -s "$KEY_FILE" ]; then
	cat <<EOF

Operator API key (shown ONCE -- store it now in your password manager):

    $(cat "$KEY_FILE")

Paste it in the Studio's key dialog and send it as X-API-Key. It is saved in
API_KEYS in $ENV_FILE and is never rotated by a re-run.
EOF
fi
