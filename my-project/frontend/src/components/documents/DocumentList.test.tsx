import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { DocumentList } from "./DocumentList";
import type { DocumentRecord } from "../../services/documents";

function makeDocument(
  overrides: Partial<DocumentRecord> = {},
): DocumentRecord {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    filename: "quarterly-report.pdf",
    content_hash: "hash-1",
    status: "APPROVED",
    mime_type: "application/pdf",
    file_size_bytes: 2048,
    uploaded_at: "2026-04-03T10:15:00Z",
    processed_at: "2026-04-03T10:17:00Z",
    error_message: null,
    ...overrides,
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("DocumentList", () => {
  it("shows an empty state when there are no documents", () => {
    render(<DocumentList documents={[]} />);

    expect(screen.getByText("No documents yet")).toBeInTheDocument();
    expect(screen.getByText("0 documents")).toBeInTheDocument();
  });

  it("renders filename, status, upload date, file size, and document id", () => {
    const { container } = render(
      <DocumentList documents={[makeDocument()]} total={1} />,
    );

    expect(screen.getByText("quarterly-report.pdf")).toBeInTheDocument();
    expect(screen.getByText("Approved")).toBeInTheDocument();
    expect(screen.getByText(/application\/pdf · 2\.0 KB/)).toBeInTheDocument();
    expect(
      screen.getByText("11111111-1111-1111-1111-111111111111"),
    ).toBeInTheDocument();
    expect(screen.getByText("1 document")).toBeInTheDocument();
    expect(container.querySelector("time")).toHaveAttribute(
      "datetime",
      "2026-04-03T10:15:00Z",
    );
  });

  it("renders every lifecycle status and failure guidance", () => {
    const documents = [
      makeDocument({ id: "id-uploaded", status: "UPLOADED", filename: "a.pdf" }),
      makeDocument({ id: "id-processing", status: "PROCESSING", filename: "b.pdf" }),
      makeDocument({ id: "id-failed", status: "FAILED", filename: "c.pdf", error_message: "PDF is corrupt" }),
    ];

    render(<DocumentList documents={documents} total={3} />);

    const rowFor = (filename: string) => {
      const row = screen.getByText(filename).closest("tr");
      if (!row) {
        throw new Error(`Row for ${filename} not found`);
      }
      return within(row);
    };

    expect(rowFor("a.pdf").getByText("Uploaded")).toBeInTheDocument();
    expect(rowFor("b.pdf").getByText("Processing")).toBeInTheDocument();
    expect(rowFor("c.pdf").getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText("PDF is corrupt")).toBeInTheDocument();
  });

  it("invokes delete for the selected document", () => {
    const onDelete = vi.fn();
    const document = makeDocument();

    render(<DocumentList documents={[document]} onDelete={onDelete} />);
    fireEvent.click(
      screen.getByRole("button", { name: "Delete quarterly-report.pdf" }),
    );

    expect(onDelete).toHaveBeenCalledWith(document.id);
  });

  it("disables the delete button while a document is being removed", () => {
    const onDelete = vi.fn();
    const document = makeDocument();

    render(
      <DocumentList
        documents={[document]}
        deletingId={document.id}
        onDelete={onDelete}
      />,
    );

    expect(screen.getByRole("button", { name: "Delete quarterly-report.pdf" }))
      .toBeDisabled();
    expect(screen.getByText("Deleting…")).toBeInTheDocument();
  });

  it("renders a loading state for the first fetch", () => {
    render(<DocumentList documents={[]} isLoading />);

    expect(screen.getByRole("status")).toHaveTextContent("Loading documents…");
  });
});
