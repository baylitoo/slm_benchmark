"use client";

import { cn } from "@/lib/cn";
import type { NavItem as NavItemData } from "./nav";
import { useI18n } from "@/lib/i18n";

/** One navigation row in the dark rail: icon + label, a left marker when active. */
export function NavItem({
  item,
  active,
  collapsed,
  onClick,
}: {
  item: NavItemData;
  active: boolean;
  collapsed: boolean;
  onClick: () => void;
}) {
  const { t } = useI18n();
  const Icon = item.icon;
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      title={collapsed ? t(item.label) : undefined}
      className={cn(
        "relative flex w-full items-center gap-2.5 rounded px-2.5 py-1.5 text-[13px] transition-colors",
        collapsed && "justify-center px-0",
        active
          ? "bg-sidebar-active font-medium text-white"
          : "text-sidebar-foreground/80 hover:bg-sidebar-active/60 hover:text-white",
      )}
    >
      {active && (
        <span aria-hidden className="absolute inset-y-1 left-0 w-0.5 rounded-full bg-accent-foreground" />
      )}
      <Icon className={cn("h-4 w-4 shrink-0", active ? "text-white" : "text-sidebar-muted")} />
      {!collapsed && <span className="min-w-0 truncate">{t(item.label)}</span>}
    </button>
  );
}
