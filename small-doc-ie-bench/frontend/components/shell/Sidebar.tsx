"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronsLeft, X } from "lucide-react";
import { BrandLogo } from "../BrandLogo";
import { API_BASE } from "@/lib/env";
import type { Health } from "@/lib/useBackendHealth";
import { cn } from "@/lib/cn";
import { StatusDot } from "../ui";
import { NavItem } from "./NavItem";
import { groupsForProduct, type NavItem as NavItemData, type SectionId } from "./nav";
import { BRAND } from "@/lib/brand";
import { productById, type ProductId } from "@/lib/products";
import { useI18n } from "@/lib/i18n";

const HEALTH_META: Record<Health, { tone: "ok" | "warn" | "err"; label: string }> = {
  checking: { tone: "warn", label: "Connecting" },
  online: { tone: "ok", label: "Backend online" },
  offline: { tone: "err", label: "Backend offline" },
};

/** Is this grouped nav item the active one (matches section + optional view)? */
function isItemActive(item: NavItemData, active: SectionId, view: string): boolean {
  if (item.id !== active) return false;
  if (item.view == null) return true;
  return item.view === view;
}

/**
 * Persistent left sidebar (LiteLLM style): logo + version pill, grouped nav
 * under gray uppercase headers, active indigo pill, collapse rail, and a
 * hairline backend-health footer. Presentation only — clicks route through
 * `onNavigate`, which is the existing `setActive`.
 */
export function Sidebar({
  active,
  product,
  view,
  onNavigate,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  health,
}: {
  active: SectionId;
  product: ProductId;
  view: string;
  onNavigate: (id: SectionId, view?: string) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  health: Health;
}) {
  const { t } = useI18n();
  // Which groups are expanded (presentation only). All open by default.
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({});
  const isOpen = (heading: string) => openGroups[heading] !== false;
  const toggleGroup = (heading: string) =>
    setOpenGroups((g) => ({ ...g, [heading]: !isOpen(heading) }));

  const meta = HEALTH_META[health];

  // Below lg the sidebar is an off-canvas drawer (fixed + -translate-x-full when
  // closed). Off-screen but still in the DOM, its nav links stay tabbable and
  // SR-reachable — so make it inert/aria-hidden ONLY while mobile AND closed.
  // Desktop (lg:static) must never be inert.
  const asideRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const el = asideRef.current;
    if (!el) return;
    const mq = window.matchMedia("(max-width: 1023.98px)");
    const apply = () => {
      const offscreen = mq.matches && !mobileOpen;
      el.inert = offscreen;
      el.setAttribute("aria-hidden", offscreen ? "true" : "false");
    };
    apply();
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [mobileOpen]);

  return (
    <aside
      ref={asideRef}
      className={cn(
        "fixed inset-y-0 left-0 z-40 flex flex-col bg-sidebar text-sidebar-foreground transition-all lg:static lg:translate-x-0",
        collapsed ? "w-12" : "w-56",
        mobileOpen ? "translate-x-0" : "-translate-x-full",
      )}
    >
      {/* Header: ADBI wordmark + product name */}
      <div className="flex h-12 items-center gap-2 border-b border-sidebar-border px-3">
        {collapsed ? (
          <BrandLogo variant="mark" size="md" className="mx-auto" />
        ) : (
          <BrandLogo size="sm" showProduct tone="inverse" />
        )}
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label={t("Close navigation")}
          className="ml-auto rounded p-1 text-sidebar-muted hover:bg-sidebar-active hover:text-white lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {!collapsed && (
        <p className="border-b border-sidebar-border px-4 py-2.5 text-[13px] font-semibold text-white">
          {t(productById(product).name)}
        </p>
      )}

      {/* Grouped nav */}
      <nav className="scroll-thin flex-1 space-y-1 overflow-y-auto px-2 py-2" aria-label={t("Primary")}>
        {groupsForProduct(product).map((group) => {
          const open = isOpen(group.heading);
          return (
            <div key={group.heading} className="pb-1">
              {!collapsed && (
                <button
                  type="button"
                  onClick={() => toggleGroup(group.heading)}
                  className="flex w-full items-center justify-between px-2.5 pb-1 pt-3 text-[10.5px] font-semibold uppercase tracking-[0.08em] text-sidebar-muted hover:text-sidebar-foreground"
                >
                  {t(group.heading)}
                  <ChevronDown
                    className={cn(
                      "h-3 w-3 transition-transform",
                      open ? "" : "-rotate-90",
                    )}
                  />
                </button>
              )}
              {(collapsed || open) && (
                <div className="space-y-0.5">
                  {group.items.map((item) => (
                    <NavItem
                      key={`${item.id}:${item.view ?? ""}`}
                      item={item}
                      active={isItemActive(item, active, view)}
                      collapsed={collapsed}
                      onClick={() => {
                        onNavigate(item.id, item.view);
                        onCloseMobile();
                      }}
                    />
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </nav>

      {/* Collapse toggle (desktop) */}
      <button
        type="button"
        onClick={onToggleCollapse}
        aria-label={t(collapsed ? "Expand sidebar" : "Collapse sidebar")}
        className="hidden items-center gap-2 border-t border-sidebar-border px-3 py-2 text-xs text-sidebar-muted hover:bg-sidebar-active hover:text-white lg:flex"
      >
        <ChevronsLeft className={cn("h-4 w-4 transition-transform", collapsed && "rotate-180")} />
        {!collapsed && <span>{t("Collapse")}</span>}
      </button>

      {/* Backend health footer */}
      <div className="border-t border-sidebar-border px-3 py-2.5">
        <div className={cn("flex items-center gap-2", collapsed && "justify-center")}>
          <StatusDot tone={meta.tone} pulse={health !== "offline"} />
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-xs font-medium text-sidebar-foreground">{t(meta.label)}</p>
              <p className="truncate font-mono text-[10.5px] text-sidebar-muted" title={API_BASE}>
                {API_BASE.replace(/^https?:\/\//, "")}
              </p>
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
