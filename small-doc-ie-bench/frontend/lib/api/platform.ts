// The platform product manifest (src/docie_bench/platform/products.py).

import { request } from "./core";

export interface PlatformProduct {
  id: string;
  name: string;
  tagline: string;
  api_prefix: string;
}

export async function listPlatformProducts(): Promise<PlatformProduct[]> {
  return request("/v1/platform/products");
}
