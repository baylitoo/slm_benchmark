# Uninstall

Take a backup first ({doc}`backup-restore`) unless the data is disposable.

## Remove a serving node

Remove nodes before the central host, so no placement row is left pointing at
a machine that is gone.

1. Move its models elsewhere and drain it; see *Remove a node permanently* in
   {doc}`../../operations/fleet-runbook`.
2. On the node:

   ```bash
   docker compose -f docker-compose.serving-node.yml -f docker-compose.serving-node.override.yml down
   ```

   Add `-v` to delete its `serving-state`, `ocr-cache` and `hf-cache` volumes,
   including its `node_id` and model weights.
3. Delete its deployments from the Studio so no placement row refers to it.
   Its `serving_node` row stays as a tombstone.
4. Remove the files the installer wrote: `.env` (mode 600, holds the shared
   secrets) and `docker-compose.serving-node.override.yml`.
5. Optionally take the node off the private network:
   `sudo systemctl disable --now wg-quick@<profile>`, and ask the hub
   administrator to remove its peer.

## Remove the central host

```bash
docker compose -f docker-compose.yml -f docker-compose.central.override.yml --profile '*' down
```

This stops and removes every container, including the optional profiles, and
keeps the named volumes: a later `up` finds the data where it was. To delete
the data as well:

```bash
docker compose -f docker-compose.yml -f docker-compose.central.override.yml --profile '*' down -v
```

`-v` deletes `postgres-data`, `artifact-store`, `serving-state` and the caches.
The repository directory still holds `configs/`, `data/`, `runs/`,
`annotations/`, `.env` and `docker-compose.central.override.yml`; delete them
by hand, and shred `.env` if the host is being decommissioned.

To reclaim the images as well:

```bash
docker image rm small-doc-ie-bench-api small-doc-ie-bench-worker small-doc-ie-bench-serving \
  small-doc-ie-bench-web small-doc-ie-bench-bench 2>/dev/null
docker image prune
```

## Coolify

Delete the node applications first, then the central one. Coolify asks whether
to delete the volumes too; keep them unless you intend to lose the data.
Remove the servers from Coolify once nothing is deployed to them.
