import type { Metadata } from "next";
import { BRAND } from "@/lib/brand";
import { Landing } from "@/components/site/Landing";

export const metadata: Metadata = {
  title: { absolute: `${BRAND.platform}: production AI on your own servers` },
  description:
    "Inference, document intelligence, AI security and workflows on small models you host yourself, behind one OpenAI-compatible API.",
};

export default function PlatformLandingPage() {
  return <Landing />;
}
