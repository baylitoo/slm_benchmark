import { describe, expect, it, vi } from "vitest";

import { SAMPLES, fetchSampleFile, getSample, groundTruthUrl, sampleUrl, samplesFor } from "./samples";

describe("samples manifest", () => {
  it("indexes samples by product use", () => {
    expect(samplesFor("split").map((s) => s.id)).toEqual(["bundle-5-documents"]);
    expect(samplesFor("compare").map((s) => s.id)).toEqual(["contract-v1", "contract-v2"]);
    expect(samplesFor("pii").length).toBeGreaterThanOrEqual(5);
    expect(new Set(SAMPLES.map((s) => s.id)).size).toBe(SAMPLES.length);
  });

  it("builds public URLs and fetches a sample as a File", async () => {
    const invoice = getSample("invoice-fr-classic")!;
    expect(sampleUrl(invoice)).toBe("/samples/invoice-fr-classic.pdf");
    expect(groundTruthUrl(invoice)).toBe("/samples/invoice-fr-classic.gt.json");
    const fetchMock = vi.fn().mockResolvedValue(new Response(new Blob(["%PDF-1.4"]), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const file = await fetchSampleFile(invoice);
    expect(fetchMock).toHaveBeenCalledWith("/samples/invoice-fr-classic.pdf");
    expect(file.name).toBe("invoice-fr-classic.pdf");
    expect(file.type).toBe("application/pdf");
    vi.unstubAllGlobals();
  });
});
