# Upgrade

Upgrade the **central host first, then the nodes one at a time**. The central
API and worker are what every node talks to, and the database schema is
created or extended by the central services at startup (there is no separate
migration step). Nodes therefore follow the central host, never lead it, and
the rollout should be short: mixed versions are a transition, not a
configuration.

## What stays up

| Step | Interruption |
|---|---|
| Central `api`, `worker`, `web`, `inngest` recreated | a few seconds of API restart; queued Inngest jobs resume |
| A drained node recreated | none for models with a replica on another node |
| A node recreated without draining | its models are unloaded and unavailable until reloaded |
| Central `serving` recreated | the same as a node: drain it first if it holds models |

Recreating a `serving` container kills every `llama-server` it started. Model
availability survives an upgrade only for models with a replica on another
node at that moment, so for a model that must stay up, deploy a second replica
before you start.

## 1. Before anything

```bash
deploy/install.sh --role central --dry-run      # prerequisites still hold
```

Take a backup ({doc}`backup-restore`), then read the release notes for new
`.env` keys. Re-running the installer after updating the checkout adds any new
key from `.env.example` without touching existing values or secrets.

## 2. Central

```bash
git fetch --tags && git checkout <release>        # or unpack the new bundle
deploy/install.sh --role central --yes            # adds new .env keys, keeps secrets
export DOCIE_API_URL=http://localhost:8080 DOCIE_API_KEY=<operator key>
docie-serving fleet drain central --wait --timeout 900   # only if central serving holds models
docker compose -f docker-compose.yml -f docker-compose.central.override.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.central.override.yml ps
docie-serving fleet resume central
```

`docie-serving` runs wherever the package is installed; inside the stack use
`docker compose ... exec api docie-serving fleet ...`. Replace `central` with
the central host's node id as shown on the Fleet page. For an offline bundle,
run `load_bundle.sh` first and add `--no-build --pull never` to `up`.

Wait for every service to be `healthy` and for both apps, `docie-studio` and
`docie-serving`, to show under *Apps* in the Inngest dashboard before touching
a node.

## 3. Each node, one at a time

```bash
docie-serving fleet drain <node-id> --wait --timeout 900   # from the central side
```

On the node:

```bash
git fetch --tags && git checkout <release>
deploy/install.sh --role node --yes --central-ip <central> --node-ip <node>
docker compose -f docker-compose.serving-node.yml -f docker-compose.serving-node.override.yml \
  run --rm serving docie-serving doctor --probe-ports
docker compose -f docker-compose.serving-node.yml -f docker-compose.serving-node.override.yml up -d --build
```

The node `.env` already exists, so the installer only fills new keys; it does
not need `--from-central` again. Then, from the central side:

```bash
docie-serving fleet resume <node-id>
docie-serving fleet status
```

Resume **after** the new container is up and healthy: resume puts the node
back in the routing rotation. Non-zero from `drain` means do not replace the
container yet; see *Take a node out* in {doc}`../../operations/fleet-runbook`
for what each refusal means.

Keep `LLAMA_REF` identical across the fleet. A node built from a different
engine commit answers differently for the same model and nothing reports it.

## With Coolify

Same order: redeploy the central application, wait for it to be healthy, then
each node application in turn, draining each first. Coolify's pre-deployment
command can run the drain so a redeploy that would cut the last replica stops
instead; see *Unattended, from a deployment hook* in the fleet runbook.

## Rolling back

Check out the previous release and repeat the same order. If the release
notes say the upgrade changed stored data, restore the pre-upgrade backup
({doc}`backup-restore`) instead of only rolling the containers back.
