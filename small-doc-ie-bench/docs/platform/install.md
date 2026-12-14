# Install

The platform installs as two roles on Linux hosts:

| Role | Runs | Compose file |
|---|---|---|
| **central** | the control plane: `api`, `web`, Inngest `worker`, Postgres, Redis, Inngest, plus one `serving` container | `docker-compose.yml` |
| **node** | one `serving` container that adds model capacity, reached over WireGuard | `docker-compose.serving-node.yml` |

Start with one central host. Add nodes when one machine no longer holds the
models you need; {doc}`../operations/fleet-cookbook` explains when a second
machine helps and when it does not.

Everything below lives in `deploy/`:

| Path | |
|---|---|
| `deploy/install.sh` | prerequisite checks, `.env` generation, compose override, next steps |
| `deploy/lib/envgen.py` | the `.env` generator `install.sh` calls; usable on its own |
| `deploy/templates/*.override.yml` | per-role production overrides (restart policy, log rotation, stop grace period) |
| `deploy/coolify/` | environment and application templates for Coolify |
| `deploy/bundle/` | offline bundle build, verification and loading |

```{toctree}
:maxdepth: 1

install/upgrade
install/backup-restore
install/uninstall
install/troubleshooting
```

## Requirements

| | Central | Node |
|---|---|---|
| OS | Linux, x86_64 | Linux, x86_64 |
| CPU | AVX2 (the bundled `llama-server` is built with it) | AVX2 |
| RAM | 8 GiB minimum, 16 GiB recommended | 4 GiB minimum, 8 GiB recommended |
| Free disk | 40 GiB (images, Postgres, model weights) | 20 GiB |
| Docker | Engine 24.0+, Compose plugin 2.20+ | same |
| Other | `python3` (stdlib only), `openssl` | `python3`, `wireguard-tools` |

`install.sh` checks each of these and stops on a failure. `--skip-checks` turns
failures into warnings, for a host you know is fine in a way the check cannot
see.

## Install the central host

From a checkout (or an unpacked offline bundle's `repo/` directory):

```bash
deploy/install.sh --role central
```

Interactive by default: it asks only what it cannot infer. Unattended:

```bash
deploy/install.sh --role central --yes                      # one machine
deploy/install.sh --role central --yes --fleet-ip 10.8.0.1  # will host serving nodes
```

What it does, in order:

1. **Checks prerequisites** (table above). Nothing is written if one fails.
2. **Creates or completes `.env`** from `.env.example`. Every key the example
   declares is present afterwards; existing values and comments are kept. These
   secrets are generated once, as 64 hex characters, **only when empty**:

   | Variable | Used for |
   |---|---|
   | `POSTGRES_PASSWORD` | both databases; shared with every node |
   | `INNGEST_EVENT_KEY`, `INNGEST_SIGNING_KEY` | the self-hosted Inngest server; shared with every node |
   | `API_KEY_ENCRYPTION_KEY` | encrypts Studio-issued API keys at rest |
   | `STUDIO_SESSION_SECRET` | signs Studio session tokens |
   | `API_KEYS` | the operator key, as `<key>:operator` |

   The install is **secure by default**: `AUTH_REQUIRED=true`, and the
   operator key is printed once, at the very end, with a note to store it
   now. Every other output masks it. Send it as `X-API-Key`, or paste it in
   the Studio's key dialog; Studio-issued keys for applications are created
   from there ({doc}`../operations/security`).

   Re-running never rotates a secret or the operator key. The file is written atomically with mode
   `600`, and output masks secret values.
3. **With `--fleet-ip`**, sets `POSTGRES_BIND_HOST` and `INNGEST_BIND_HOST` to
   that private address so nodes can reach Postgres and Inngest. Never
   `0.0.0.0`: Postgres answers to real credentials and the Inngest dashboard has
   no authentication. On an existing stack this recreates both containers.
4. **Writes `docker-compose.central.override.yml`** from
   `deploy/templates/central.override.yml`, unless it already exists. It is
   not auto-loaded; pass it with `-f`.
5. **Prints the next steps**:

```bash
docker compose -f docker-compose.yml -f docker-compose.central.override.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.central.override.yml ps
```

The Studio answers on port 3000, the API on 8080. Keep a copy of `.env` off the
host: it holds the only copy of `API_KEY_ENCRYPTION_KEY`, and every node is
generated from it.


## Add a serving node

On the node, with the WireGuard tunnel to the central host up (the profile
comes from the hub administrator; see *Add a serving node with WireGuard and
Coolify* in {doc}`../operations/fleet-runbook`), copy the central `.env` over a
secure channel and run:

```bash
deploy/install.sh --role node --yes \
  --from-central ./central.env \
  --central-ip 10.8.0.1 --node-ip 10.8.0.7 \
  --node-id rocky-llm --mem-limit 12g
```

| Option | Becomes |
|---|---|
| `--from-central` | the base of the node `.env`: `POSTGRES_PASSWORD`, both Inngest keys, `AUTH_REQUIRED` and `API_KEYS` come from it, unchanged. A node never generates them, and refuses to write a `.env` without them. |
| `--central-ip` | `DOCIE_DB_HOST`, `INNGEST_BASE_URL`, `INNGEST_CONNECT_GATEWAY_URL` |
| `--node-ip` | `DOCIE_SERVING_ADVERTISE_HOST` and `DOCIE_SERVING_PUBLISH_IP` |
| `--node-id` | `DOCIE_SERVING_NODE_ID` (defaults to the hostname). Must be unique in the fleet. |
| `--mem-limit` | `DOCIE_SERVING_MEM_LIMIT` |
| `--db-port`, `--inngest-port`, `--connect-port` | non-default central ports |

The node `.env` is the central one with the delta from
`.env.serving-node.example` applied on top, so the port window becomes
`8088-8107` and the endpoints point at the central host. The installer also
checks that `--node-ip` is assigned on this host and that the three central
ports answer; both are warnings, because the tunnel may come up later.

Then pre-flight and start it:

```bash
docker compose -f docker-compose.serving-node.yml -f docker-compose.serving-node.override.yml \
  run --rm serving docie-serving doctor --probe-ports
docker compose -f docker-compose.serving-node.yml -f docker-compose.serving-node.override.yml up -d
```

The node appears on the Studio **Fleet** page within one reconcile interval.
Delete the copied `central.env` once it does.

## Answers files and re-runs

Every prompt has an option, and any `.env` value can be set directly:

```bash
deploy/install.sh --role central --yes --set STUDIO_PORT=3100 --answers ./site.env
```

`--answers` takes a file of `KEY=VALUE` lines; `--set` wins over it. Both
override existing values, which is how you change a setting through the
installer. A secret you pass is used as given; only an empty one is
generated.

For a local trial on a machine nobody else can reach, `--insecure-dev` keeps
`AUTH_REQUIRED=false` and generates no operator key; the installer ends with
a warning saying so. Re-run without it to turn authentication on, which also
generates the key if `API_KEYS` is still empty.

`--dry-run` runs every check and prints the plan (secrets masked) without
writing anything. Run it before re-running on a live host.

Without `python3`, the central role falls back to a minimal shell generator
that fills the five secrets and the operator key and applies `--set`; the node role requires
`python3`.

## Coolify

Coolify deploys from the Git repository with the Docker Compose build pack,
one application per host, the same way the fleet runbook describes. The
templates in `deploy/coolify/` fill in that shape; they do not replace the
repository's compose files.

| File | |
|---|---|
| `central.application.json` | application settings for the central host: base directory `/small-doc-ie-bench`, compose file `/docker-compose.yml`, domains for `web` and `api` |
| `node.application.json` | the same for one serving node: compose file `/docker-compose.serving-node.yml`, no domains |
| `central.env` | the central environment, with empty secrets for `envgen` to fill |
| `node.env` | the per-node delta |

The JSON files are request bodies for Coolify's
`POST /api/v1/applications/private-deploy-key` (use `private-github-app` with a
`github_app_uuid` instead if the repository is connected through a GitHub App).
Replace the uppercase placeholders. The same values map one-to-one onto the
UI's *New resource → Docker Compose* form if you prefer clicking.

Generate the environments on your workstation, never on a node:

```bash
python3 deploy/lib/envgen.py --role central \
  --example deploy/coolify/central.env --env central.coolify.env \
  --set POSTGRES_BIND_HOST=10.8.0.1 --set INNGEST_BIND_HOST=10.8.0.1

python3 deploy/lib/envgen.py --role node \
  --example deploy/coolify/node.env --node-example deploy/coolify/node.env \
  --env node-gpu1.coolify.env --from-central central.coolify.env \
  --set DOCIE_SERVING_NODE_ID=gpu1 \
  --set DOCIE_SERVING_ADVERTISE_HOST=10.8.0.7 --set DOCIE_SERVING_PUBLISH_IP=10.8.0.7 \
  --set DOCIE_DB_HOST=10.8.0.1 \
  --set INNGEST_BASE_URL=http://10.8.0.1:8288 \
  --set INNGEST_CONNECT_GATEWAY_URL=ws://10.8.0.1:8289/v0/connect
```

The central run prints the operator key once (`AUTH_REQUIRED=true` is set in
the file); store it before closing the terminal. Paste each file into its
application's *Environment Variables* (Developer view). `envgen` refuses a node file with empty shared secrets or with the
central's node id. Coolify owns the state volumes, so set
`DOCIE_SERVING_NODE_ID` explicitly on every application, central included: a
generated id does not survive a replaced volume. Coolify can also regenerate
empty Compose-managed fields; check that none of the required values is blank
before the first deploy.

## Offline install

For hosts without registry or Internet access, build a bundle on a connected
machine with the same architecture:

```bash
deploy/bundle/build_bundle.sh --models ./models.manifest.json --version 2026.12
```

It builds the stack images, pulls the upstream ones, and writes
`dist/adbi-platform-2026.12.tar` with a `.sha256` beside it, containing:

| Path | |
|---|---|
| `images/*.tar`, `images/images.tsv` | one `docker save` archive per image from both compose files, with the image id recorded at build time |
| `models/`, `models.manifest.json` | the weights listed in `--models` |
| `repo/` | compose files, `.env` examples, `configs/`, `infra/`, `deploy/` |
| `manifest.json` | sha256 and size of every file above |

Built images keep the names compose gives them (`small-doc-ie-bench-api`,
`docie-serving:local`, …), so the offline host starts without building.
`--profiles "s3 observability"` adds the images of those compose profiles;
`--no-node` leaves out the serving-node image.

The models manifest lists what to ship and the catalog name each model is
registered under. Its schema is `deploy/bundle/models.manifest.schema.json`;
`deploy/bundle/models.manifest.example.json` is a starting point:

```json
{
  "schema_version": 1,
  "models": [
    {
      "name": "lfm2.5-350m",
      "family": "openai_chat",
      "file": "models/lfm2.5-350m-Q4_K_M.gguf",
      "source": "/srv/models/lfm2.5-350m-Q4_K_M.gguf"
    }
  ]
}
```

`source` is read on the build machine only and dropped from the bundled copy;
the sealed copy carries `sha256` and `size_bytes`. Use the same `name` the rest
of the fleet uses — two names for the same weights are two models to routing.

On the target host:

```bash
sha256sum -c adbi-platform-2026.12.tar.sha256
tar -xf adbi-platform-2026.12.tar
adbi-platform-2026.12/repo/deploy/bundle/load_bundle.sh adbi-platform-2026.12
```

`load_bundle.sh` verifies every file against `manifest.json` and refuses to
load a bundle with a missing, extra, resized or corrupted file; it then
`docker load`s each image and checks the loaded id matches the recorded one.
To check a bundle without loading it:

```bash
python3 adbi-platform-2026.12/repo/deploy/bundle/verify_bundle.py verify adbi-platform-2026.12
```

Install from `repo/` as above, start with `--no-build --pull never`, then
register the bundled models into the running `serving` container:

```bash
cd adbi-platform-2026.12/repo
deploy/install.sh --role central --yes
docker compose -f docker-compose.yml -f docker-compose.central.override.yml up -d --no-build --pull never
deploy/bundle/load_bundle.sh --register-models .. -- \
  -f docker-compose.yml -f docker-compose.central.override.yml
```

Registration runs `docie-serving store add-gguf` per model, the same command
the fleet runbook uses for a node-local model.
