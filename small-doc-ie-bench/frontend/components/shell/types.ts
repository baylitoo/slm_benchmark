import type { SectionId } from "./nav";

/** AppShell's navigate callback, shared by every section component. */
export type OnNavigate = (id: SectionId, view?: string, query?: Record<string, string>) => void;
