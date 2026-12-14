import { NotFoundContent } from "@/components/NotFoundContent";

import { BRAND } from "@/lib/brand";

export const metadata = { title: `Not found · ${BRAND.platform}` };

export default function NotFound() {
  return <NotFoundContent />;
}
