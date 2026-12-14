import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
// Every icon import resolves to the product's own icon family (lib/icons).
const icons = path.join(here, "lib/icons/index.tsx");

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  reactStrictMode: true,
  webpack(config) {
    config.resolve.alias["lucide-react$"] = icons;
    return config;
  },
  turbopack: {
    resolveAlias: { "lucide-react": "./lib/icons/index.tsx" },
  },
};

export default nextConfig;
