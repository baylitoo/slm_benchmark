import { Badge, type BadgeTone } from "../../ui";
import { cn } from "@/lib/cn";

const TONES: Record<string, BadgeTone> = {
  GET: "info",
  POST: "ok",
  PUT: "warn",
  PATCH: "warn",
  DELETE: "err",
};

export function MethodBadge({ method, className }: { method: string; className?: string }) {
  return (
    <Badge
      tone={TONES[method] ?? "neutral"}
      className={cn("w-[3.75rem] shrink-0 justify-center px-1.5 font-mono text-[10px] tracking-wide", className)}
    >
      {method}
    </Badge>
  );
}
