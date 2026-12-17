"use client";

import { useMemo, useState } from "react";
import { FileText, GitCompare, Languages } from "lucide-react";
import { Segmented } from "@/components/ui";
import { PageHeader } from "@/components/patterns/PageHeader";
import {
  deploymentModelType,
  getDeployments,
  getStore,
  modelPickerOptions,
  selectableDeployments,
  withoutNonChatModels,
  type DeploymentRecord,
} from "@/lib/api";
import { useAsync } from "@/lib/useAsync";
import { usePolling } from "@/lib/usePolling";
import { cn } from "@/lib/cn";
import { ComparePanel } from "./transform/ComparePanel";
import { SummarizePanel } from "./transform/SummarizePanel";
import { TranslatePanel } from "./transform/TranslatePanel";

type Tab = "summarize" | "translate" | "compare";

const TABS = [
  { value: "summarize" as const, label: "Summarize", icon: FileText },
  { value: "translate" as const, label: "Translate", icon: Languages },
  { value: "compare" as const, label: "Compare", icon: GitCompare },
];

export function Transform({ active }: { active: boolean }) {
  const [tab, setTab] = useState<Tab>("summarize");
  const deployments = usePolling<DeploymentRecord[]>(getDeployments, 15000, active);
  const store = useAsync("store", getStore);
  const options = useMemo(
    () =>
      modelPickerOptions(
        withoutNonChatModels(selectableDeployments(deployments.data ?? []), store.data).filter(
          (r) => deploymentModelType(r) === "chat",
        ),
      ),
    [deployments.data, store.data],
  );
  return (
    <div>
      <PageHeader
        title="Summarize, translate, compare"
        subtitle="Summaries, translations and version diffs of your documents, on your own models."
        actions={<Segmented value={tab} onChange={setTab} options={TABS} />}
      />
      <div className={cn(tab !== "summarize" && "hidden")}>
        <SummarizePanel options={options} />
      </div>
      <div className={cn(tab !== "translate" && "hidden")}>
        <TranslatePanel options={options} />
      </div>
      <div className={cn(tab !== "compare" && "hidden")}>
        <ComparePanel options={options} />
      </div>
    </div>
  );
}
