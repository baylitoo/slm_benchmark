# Backup and restore

## What to back up

| What | Where | Rebuildable? |
|---|---|---|
| Application database `docie` | central Postgres | **no**: catalog, deployments, API keys, runs, reviews, schemas, workflows |
| Inngest database `inngest` | central Postgres | partly: in-flight and scheduled jobs, run history |
| `.env` | central host, each node | **no**: `API_KEY_ENCRYPTION_KEY` exists nowhere else |
| `artifact-store` volume | central | **no**: Studio run artifacts and stored documents |
| `configs/`, `data/`, `annotations/`, `runs/` | central repository directory | `configs/models.yaml` is edited by the Studio; the rest is your data |
| `serving-state` volume | central and each node | the `node_id` file is identity; weights under `models/` can be re-seeded |
| Model weights | `serving-state/models`, or `DOCIE_MODEL_STORE_DIR` | yes, from their source or the shared model repository |
| Shared model repository | RustFS bucket (`DOCIE_MODEL_STORE_S3_BUCKET`), when configured | yes, from the sources |
| `redis-data`, `ocr-cache`, `hf-cache` | central | yes; skip them |

Store `.env` separately from the database dumps. A dump plus
`API_KEY_ENCRYPTION_KEY` reveals every Studio-issued key.

## Back up the central host

From the repository directory, with the stack running:

```bash
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
DEST=/var/backups/adbi/$STAMP
COMPOSE="docker compose -f docker-compose.yml -f docker-compose.central.override.yml"
mkdir -p "$DEST" && chmod 700 "$DEST"

# Both databases, custom format (consistent snapshot, parallel restore).
$COMPOSE exec -T postgres pg_dump -U docie -d docie -Fc >"$DEST/docie.dump"
$COMPOSE exec -T postgres pg_dump -U docie -d inngest -Fc >"$DEST/inngest.dump"

# Named volumes. The central project is named small-doc-ie-bench.
for vol in artifact-store serving-state; do
  docker run --rm -v "small-doc-ie-bench_${vol}:/v:ro" -v "$DEST:/b" postgres:16-alpine \
    tar -czf "/b/${vol}.tgz" -C /v .
done

# Repository-side state.
tar -czf "$DEST/repo-state.tgz" configs data annotations runs \
  docker-compose.central.override.yml
cp .env "$DEST/env.secret" && chmod 600 "$DEST/env.secret"
sha256sum "$DEST"/* >"$DEST/SHA256SUMS"
```

`postgres:16-alpine` is used only because it is already on the host; any image
with `tar` works. The `serving-state` archive includes model weights by
default; exclude them with `--exclude ./models` if they are large and can be
re-seeded.

Copy `$DEST` off the host, and `env.secret` to a different place than the
dumps.

## Back up a node

A node holds no database. Its `.env` and `node_id` are what matter; weights
re-seed.

```bash
VOL=$(docker volume ls -q --filter label=com.docker.compose.volume=serving-state)
docker run --rm -v "$VOL:/v:ro" -v "$PWD:/b" docie-serving:local \
  tar -czf /b/serving-state.tgz --exclude ./models -C /v .
cp .env node.env.secret && chmod 600 node.env.secret
```

Use the node's own image (`DOCIE_SERVING_IMAGE` if set). If the node's `.env`
sets `DOCIE_SERVING_NODE_ID`, the identity is
configuration and the volume needs no backup at all.

## Shared model repository

When `DOCIE_MODEL_STORE_S3_BUCKET` points at RustFS, mirror the bucket with
any S3 client, for example:

```bash
aws --endpoint-url "$DOCIE_MODEL_STORE_S3_ENDPOINT_URL" \
  s3 sync "s3://$DOCIE_MODEL_STORE_S3_BUCKET/$DOCIE_MODEL_STORE_S3_PREFIX" ./model-repo/
```

## Restore the central host

Restore onto the **same release** the backup was taken from, then upgrade.

```bash
SRC=/var/backups/adbi/<stamp>
COMPOSE="docker compose -f docker-compose.yml -f docker-compose.central.override.yml"
(cd "$SRC" && sha256sum -c SHA256SUMS)

cp "$SRC/env.secret" .env && chmod 600 .env
tar -xzf "$SRC/repo-state.tgz"

# Databases only, so nothing writes while they are replaced.
$COMPOSE up -d postgres
$COMPOSE stop api worker serving web inngest
$COMPOSE exec -T postgres pg_restore -U docie -d docie --clean --if-exists --no-owner <"$SRC/docie.dump"
$COMPOSE exec -T postgres pg_restore -U docie -d inngest --clean --if-exists --no-owner <"$SRC/inngest.dump"

for vol in artifact-store serving-state; do
  docker volume create "small-doc-ie-bench_${vol}" >/dev/null
  docker run --rm -v "small-doc-ie-bench_${vol}:/v" -v "$SRC:/b:ro" postgres:16-alpine \
    sh -c "rm -rf /v/* /v/.[!.]* 2>/dev/null; tar -xzf /b/${vol}.tgz -C /v"
done

$COMPOSE up -d
```

On a fresh host, run `deploy/install.sh --role central --yes` after restoring
`.env`: it keeps every restored secret and only adds keys a newer
`.env.example` declares. The restored `POSTGRES_PASSWORD` must be the one the
dump's server used, because a new Postgres volume is initialised with it.

## Restore a node

Restore `.env`, restore `serving-state` the same way into the node's volume,
start the node, and run the doctor. Without a backup, a node with
`DOCIE_SERVING_NODE_ID` set simply rejoins and reconverges its deployments from
the catalog; weights it lacks are listed by the doctor's *blob store* check and
re-seeded.

## Check a backup

A backup is only known to work once restored. Restore the latest one into a
scratch host periodically, start the stack, and confirm the Studio lists the
expected deployments and API keys.
