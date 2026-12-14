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
  type ModelPickerOption,
} from "@/lib/api";
import { useAsync } from "@/lib/useAsync";

export interface SearchModelOptions {
  chat: ModelPickerOption[];
  embedding: ModelPickerOption[];
  reranker: ModelPickerOption[];
}

/** Deployments usable by Search & Ask, split by what they can do. */
export function useModelOptions(): SearchModelOptions {
  const deployments = useAsync("deployments", getDeployments);
  const store = useAsync("store", getStore);
  const families = useAsync("families", getFamilies);
  return useMemo(() => {
    const embeddingNames = embeddingDeploymentNames(store.data, families.data);
    const rerankerNames = rerankerDeploymentNames(store.data, families.data);
    const usable = withoutDecisionModels(selectableDeployments(deployments.data ?? []), store.data);
    const ofType = (type: string) =>
      modelPickerOptions(
        usable.filter((d) => deploymentModelType(d, embeddingNames, rerankerNames) === type),
      );
    return { chat: ofType("chat"), embedding: ofType("embedding"), reranker: ofType("reranker") };
  }, [deployments.data, store.data, families.data]);
}
