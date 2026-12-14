"use client";

import { useMemo } from "react";
import {
  deploymentModelType,
  embeddingDeploymentNames,
  getDeployments,
  getFamilies,
  getStore,
  modelPickerOptions,
  rerankerDeploymentNames,
  selectableDeployments,
  withoutDecisionModels,
  type DeploymentRecord,
  type ModelFamily,
  type ModelPickerOption,
  type StoreEntry,
} from "@/lib/api";
import { useAsync } from "@/lib/useAsync";

export interface SearchModelOptions {
  chat: ModelPickerOption[];
  embedding: ModelPickerOption[];
  reranker: ModelPickerOption[];
}

/** Split deployments by what they can do; replicas are typed by their catalog group. */
export function searchModelOptions(
  deployments: DeploymentRecord[] | null | undefined,
  store: StoreEntry[] | null | undefined,
  families: ModelFamily[] | null | undefined,
): SearchModelOptions {
  const embeddingNames = embeddingDeploymentNames(store, families);
  const rerankerNames = rerankerDeploymentNames(store, families);
  const usable = withoutDecisionModels(selectableDeployments(deployments ?? []), store);
  const typeOf = (d: DeploymentRecord) =>
    deploymentModelType(
      { ...d, spec: { ...d.spec, name: d.replica_group || d.spec?.name } } as DeploymentRecord,
      embeddingNames,
      rerankerNames,
    );
  const ofType = (type: string) => modelPickerOptions(usable.filter((d) => typeOf(d) === type));
  return { chat: ofType("chat"), embedding: ofType("embedding"), reranker: ofType("reranker") };
}

/** Deployments usable by Search & Ask, split by what they can do. */
export function useModelOptions(): SearchModelOptions {
  const deployments = useAsync("deployments", getDeployments);
  const store = useAsync("store", getStore);
  const families = useAsync("families", getFamilies);
  return useMemo(
    () => searchModelOptions(deployments.data, store.data, families.data),
    [deployments.data, store.data, families.data],
  );
}
