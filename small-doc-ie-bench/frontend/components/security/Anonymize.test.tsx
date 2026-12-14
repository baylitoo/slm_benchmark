import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SWRConfig } from "swr";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Anonymize, afterRanges } from "@/components/security/Anonymize";
import * as api from "@/lib/api/security_anonymize";

vi.mock("@/lib/api/security_anonymize", () => ({
  getAnonymizeOptions: vi.fn(),
  anonymize: vi.fn(),
  deanonymize: vi.fn(),
}));

const SOURCE = "Mail jane.doe@acme.fr or 06 12 34 56 78";

describe("Anonymize", () => {
  beforeEach(() => {
    vi.mocked(api.getAnonymizeOptions).mockResolvedValue({
      entity_types: ["EMAIL", "PHONE"],
      operators: ["placeholder", "mask", "redact", "hash", "pseudonymize"],
      reversible_operators: ["placeholder", "hash", "pseudonymize"],
      reversible_available: true,
      hash_salt_configured: true,
      min_ttl_seconds: 30,
      max_ttl_seconds: 86400,
    });
    vi.mocked(api.anonymize).mockResolvedValue({
      text: "Mail [EMAIL_1] or ** ** ** ** 78",
      items: [
        { type: "EMAIL", start: 5, end: 21, operator: "placeholder", replacement: "[EMAIL_1]", reversible: true },
        { type: "PHONE", start: 25, end: 39, operator: "mask", replacement: "** ** ** ** 78", reversible: false },
      ],
      vault_token: "vlt_abc",
      expires_at: 1_900_000_000,
    });
    vi.mocked(api.deanonymize).mockResolvedValue({ text: "Write to jane.doe@acme.fr", restored: 1 });
  });

  it("maps replacements onto the anonymized text", () => {
    const ranges = afterRanges([
      { type: "EMAIL", start: 5, end: 21, operator: "placeholder", replacement: "[EMAIL_1]", reversible: true },
      { type: "PHONE", start: 25, end: 39, operator: "redact", replacement: "", reversible: false },
    ]);
    expect(ranges.map((r) => [r.start, r.end])).toEqual([[5, 14], [18, 18]]);
  });

  it("anonymizes with per-type operators, highlights, then restores a model answer", async () => {
    const user = userEvent.setup();
    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <Anonymize active />
      </SWRConfig>,
    );
    const input = screen.getByLabelText("Text to anonymize");
    fireEvent.change(input, { target: { value: SOURCE } });
    await waitFor(() => expect(screen.getByLabelText("Operator for PHONE")).toBeTruthy());
    await user.selectOptions(screen.getByLabelText("Operator for PHONE"), "mask");
    await user.click(screen.getByRole("button", { name: /Anonymize text/ }));

    await waitFor(() => expect(api.anonymize).toHaveBeenCalled());
    const body = vi.mocked(api.anonymize).mock.calls[0][0];
    expect(body.operators?.PHONE).toEqual({ op: "mask", keep_last: 4 });
    expect(body.reversible).toBe(true);
    const marks = await screen.findAllByTestId("replacement");
    expect(marks.map((m) => m.textContent)).toEqual(["[EMAIL_1]", "** ** ** ** 78"]);

    fireEvent.change(screen.getByLabelText("Model answer"), { target: { value: "Write to [EMAIL_1]" } });
    await user.click(screen.getByRole("button", { name: /Restore/ }));
    await waitFor(() => expect(api.deanonymize).toHaveBeenCalledWith("Write to [EMAIL_1]", "vlt_abc"));
    expect(screen.getByTestId("restored-text").textContent).toBe("Write to jane.doe@acme.fr");
  });

  it("clears the previous vault token when a run returns none", async () => {
    const user = userEvent.setup();
    render(
      <SWRConfig value={{ provider: () => new Map() }}>
        <Anonymize active />
      </SWRConfig>,
    );
    fireEvent.change(screen.getByLabelText("Text to anonymize"), { target: { value: SOURCE } });
    await user.click(screen.getByRole("button", { name: /Anonymize text/ }));
    const token = screen.getByLabelText("Vault token") as HTMLInputElement;
    await waitFor(() => expect(token.value).toBe("vlt_abc"));

    vi.mocked(api.anonymize).mockResolvedValueOnce({ text: "Mail [EMAIL_1]", items: [], vault_token: null, expires_at: null });
    await user.click(screen.getByRole("button", { name: /Anonymize text/ }));
    await waitFor(() => expect(token.value).toBe(""));
  });
});
