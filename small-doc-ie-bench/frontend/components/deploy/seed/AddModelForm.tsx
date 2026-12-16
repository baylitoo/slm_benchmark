"use client";

import { useState } from "react";
import { getFleet, type ModelFamily } from "@/lib/api";
import { cn } from "@/lib/cn";
import { usePolling } from "@/lib/usePolling";
import { Field, Select } from "../../ui";
import { HfSearchSeed } from "./HfSearchSeed";
import { HfSeedForm } from "./HfSeedForm";
import { HfCollectionSeed } from "./HfCollectionSeed";
import { EncoderSeedForm } from "./EncoderSeedForm";
import { SeedForm } from "./OllamaSeedForm";
import { SeedTargetContext } from "./SeedTarget";

// ---------------------------------------------------------------------------
// Add model — Hugging Face direct (preferred), a whole HF collection, or the
// legacy local-Ollama seed. One slide-over, three modes.
// ---------------------------------------------------------------------------

type SeedMode = "search" | "hf" | "collection" | "encoder" | "ollama";

export function AddModelForm({
  families,
  existingStoreNames,
  onSeeded,
}: {
  families: ModelFamily[] | null;
  existingStoreNames: string[];
  onSeeded: () => void;
}) {
  const [mode, setMode] = useState<SeedMode>("search");
  const [nodeId, setNodeId] = useState("");
  // Each node keeps its own model files: on a fleet, a seed is aimed at one.
  const fleet = usePolling(getFleet, 30_000);
  const nodes = (fleet.data?.nodes ?? []).map((n) => n.node_id);
  // On a chosen node, only the names that node already holds are duplicates.
  const knownNames = nodeId
    ? (fleet.data?.nodes.find((n) => n.node_id === nodeId)?.store_models ?? [])
    : existingStoreNames;
  return (
    <SeedTargetContext.Provider value={nodeId}>
    <div className="space-y-4">
      {nodes.length > 1 && (
        <Field
          label="Download onto"
          htmlFor="seed-target-node"
          hint={
            nodeId
              ? `${nodeId} downloads the model itself, then it can be deployed there.`
              : "Whichever node picks the download up. Choose a node to put the model on it."
          }
        >
          <Select
            id="seed-target-node"
            value={nodeId}
            onChange={(e) => setNodeId(e.target.value)}
          >
            <option value="">Any node</option>
            {nodes.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </Select>
        </Field>
      )}
      <div className="inline-flex rounded-lg border border-border bg-muted p-0.5 text-sm">
        {(
          [
            ["search", "Search"],
            ["hf", "By repo"],
            ["collection", "Collection"],
            ["encoder", "Encoder"],
            ["ollama", "Local Ollama"],
          ] as [SeedMode, string][]
        ).map(([m, label]) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={cn(
              "rounded-md px-3 py-1.5 transition",
              mode === m
                ? "bg-card text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {label}
          </button>
        ))}
      </div>
      {/* All modes stay mounted so an in-flight download's ResultPanel survives
          switching modes (same rationale as the slide-over itself). */}
      <div hidden={mode !== "search"}>
        <HfSearchSeed
          families={families}
          existingStoreNames={knownNames}
          onSeeded={onSeeded}
        />
      </div>
      <div hidden={mode !== "hf"}>
        <HfSeedForm
          families={families}
          existingStoreNames={knownNames}
          onSeeded={onSeeded}
        />
      </div>
      <div hidden={mode !== "collection"}>
        <HfCollectionSeed
          families={families}
          existingStoreNames={knownNames}
          onSeeded={onSeeded}
        />
      </div>
      <div hidden={mode !== "encoder"}>
        <EncoderSeedForm
          families={families}
          existingStoreNames={knownNames}
          onSeeded={onSeeded}
        />
      </div>
      <div hidden={mode !== "ollama"}>
        <SeedForm
          families={families}
          existingStoreNames={knownNames}
          onSeeded={onSeeded}
        />
      </div>
    </div>
    </SeedTargetContext.Provider>
  );
}
