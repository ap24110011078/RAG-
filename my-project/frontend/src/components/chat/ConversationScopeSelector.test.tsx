import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ConversationScopeSelector } from "./ConversationScopeSelector";
import type { DocumentRecord } from "../../services/documents";

function makeDocument(overrides: Partial<DocumentRecord> = {}): DocumentRecord {
  return {
    id: "doc-1",
    filename: "annual-report.pdf",
    content_hash: "hash-1",
    status: "APPROVED",
    mime_type: "application/pdf",
    file_size_bytes: 1024,
    uploaded_at: "2026-05-01T08:00:00Z",
    processed_at: "2026-05-01T08:01:00Z",
    error_message: null,
    ...overrides,
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ConversationScopeSelector", () => {
  it("shows the no-scope state and lists user documents", () => {
    render(
      <ConversationScopeSelector
        documents={[makeDocument(), makeDocument({ id: "doc-2", filename: "budget.pdf" })]}
        selectedIds={[]}
        onChange={vi.fn()}
      />,
    );

    expect(screen.getByText("Searching all your documents.")).toBeInTheDocument();
    expect(screen.getByLabelText("Add document to scope")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "annual-report.pdf" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "budget.pdf" })).toBeInTheDocument();
  });

  it("adds a selected document", () => {
    const onChange = vi.fn();
    render(
      <ConversationScopeSelector
        documents={[makeDocument(), makeDocument({ id: "doc-2", filename: "budget.pdf" })]}
        selectedIds={[]}
        onChange={onChange}
      />,
    );

    fireEvent.change(screen.getByLabelText("Add document to scope"), {
      target: { value: "doc-2" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));

    expect(onChange).toHaveBeenCalledWith(["doc-2"]);
  });

  it("removes a selected document and can clear scope", () => {
    const onChange = vi.fn();
    render(
      <ConversationScopeSelector
        documents={[makeDocument(), makeDocument({ id: "doc-2", filename: "budget.pdf" })]}
        selectedIds={["doc-1", "doc-2"]}
        onChange={onChange}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Remove annual-report.pdf from scope" }));
    expect(onChange).toHaveBeenCalledWith(["doc-2"]);

    fireEvent.click(screen.getByRole("button", { name: "Use all documents" }));
    expect(onChange).toHaveBeenCalledWith([]);
  });

  it("renders missing scoped documents cleanly", () => {
    render(
      <ConversationScopeSelector
        documents={[makeDocument()]}
        selectedIds={["missing-doc"]}
        onChange={vi.fn()}
      />,
    );

    expect(screen.getByText("Unavailable document (removed)")).toBeInTheDocument();
  });

  it("shows loading and error states", () => {
    render(
      <ConversationScopeSelector
        documents={[]}
        selectedIds={[]}
        isLoading
        error="Could not load your documents for scope selection."
        onChange={vi.fn()}
      />,
    );

    expect(screen.getByRole("option", { name: "Loading documents..." })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(
      "Could not load your documents for scope selection.",
    );
  });
});
