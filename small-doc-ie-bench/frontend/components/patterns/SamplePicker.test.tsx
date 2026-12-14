import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { samplesFor } from "@/lib/samples";
import { readSampleText, SamplePicker } from "./SamplePicker";

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(async (url: string) => ({
    ok: true,
    status: 200,
    blob: async () => new Blob([`bytes of ${url}`], { type: "application/pdf" }),
  }));
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => vi.unstubAllGlobals());

function titles(): string[] {
  return screen.getAllByRole("menuitem").map((item) => item.textContent ?? "");
}

describe("SamplePicker", () => {
  it("lists the samples tagged for the page's use", async () => {
    const user = userEvent.setup();
    render(<SamplePicker use="tables" onSelect={vi.fn()} />);
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));

    const expected = samplesFor("tables").map((s) => s.title);
    expect(expected).toHaveLength(5);
    expect(titles()).toHaveLength(5);
    for (const title of expected) {
      expect(screen.getByRole("menuitem", { name: new RegExp(title.replace(/[()]/g, "\\$&")) })).toBeInTheDocument();
    }
    expect(screen.queryByRole("menuitem", { name: /Curriculum vitae/ })).not.toBeInTheDocument();
  });

  it("narrows a use with the page's filter and renders nothing when no sample fits", async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <SamplePicker use="redact" filter={(s) => s.kind === "pdf"} onSelect={vi.fn()} />,
    );
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));
    expect(titles().every((title) => title.includes("PDF"))).toBe(true);
    expect(titles()).toHaveLength(samplesFor("redact").filter((s) => s.kind === "pdf").length);

    rerender(<SamplePicker use="redact" filter={() => false} onSelect={vi.fn()} />);
    expect(screen.queryByRole("button", { name: /Try a sample/ })).not.toBeInTheDocument();
  });

  it("fetches the chosen sample and hands the page a File", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(<SamplePicker use="split" onSelect={onSelect} />);
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));
    await user.click(screen.getByRole("menuitem", { name: /Liasse de 5 documents/ }));

    await waitFor(() => expect(onSelect).toHaveBeenCalledTimes(1));
    expect(fetchMock).toHaveBeenCalledWith("/samples/bundle-5-documents.pdf");
    const [file, sample] = onSelect.mock.calls[0];
    expect(file).toBeInstanceOf(File);
    expect(file.name).toBe("bundle-5-documents.pdf");
    expect(file.type).toBe("application/pdf");
    expect(sample.id).toBe("bundle-5-documents");
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });

  it("offers a page's built-in sample as a text File without a request", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();
    render(
      <SamplePicker
        filter={() => false}
        builtIn={[{ id: "note", title: "Meeting note", text: "Call Jane on Monday." }]}
        onSelect={onSelect}
      />,
    );
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));
    await user.click(screen.getByRole("menuitem", { name: /Meeting note/ }));

    await waitFor(() => expect(onSelect).toHaveBeenCalledTimes(1));
    expect(fetchMock).not.toHaveBeenCalled();
    const [file, sample] = onSelect.mock.calls[0];
    expect(await readSampleText(file)).toBe("Call Jane on Monday.");
    expect(sample).toBeUndefined();
  });

  it("reports a sample that cannot be fetched", async () => {
    const user = userEvent.setup();
    fetchMock.mockResolvedValue({ ok: false, status: 404 });
    const onSelect = vi.fn();
    render(<SamplePicker use="split" onSelect={onSelect} />);
    await user.click(screen.getByRole("button", { name: /Try a sample/ }));
    await user.click(screen.getByRole("menuitem", { name: /Liasse/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/unavailable \(404\)/);
    expect(onSelect).not.toHaveBeenCalled();
  });
});
