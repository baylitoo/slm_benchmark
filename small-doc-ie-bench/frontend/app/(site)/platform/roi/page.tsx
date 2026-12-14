import type { Metadata } from "next";
import { RoiPage } from "@/components/site/RoiPage";

export const metadata: Metadata = {
  title: "ROI calculator",
  description: "Compare a frontier API bill with a self-hosted small-model fleet for your document volume.",
};

export default function PlatformRoiPage() {
  return <RoiPage />;
}
