"use client";

import { createContext, useContext } from "react";

/** The node a seed downloads onto; "" = whichever node picks it up. */
export const SeedTargetContext = createContext("");

/** Spread into a seed request: `{ node_id }` when a node is chosen. */
export function useSeedTarget(): { node_id?: string } {
  const nodeId = useContext(SeedTargetContext);
  return nodeId ? { node_id: nodeId } : {};
}
