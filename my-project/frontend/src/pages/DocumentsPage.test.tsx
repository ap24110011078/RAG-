import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { DocumentsPage } from "./DocumentsPage";
import {
  deleteDocument,
  listDocuments,
  type DocumentListResponse,
  type DocumentRecord,
} from "../services/documents";

vi.mock("../services/documents", () => ({
  listDocuments: vi.fn(),
  deleteDocument: vi.fn(),
  getDocumentStatus: vi.fn(),
  uploadDocument: vi.fn(),
}));

const mockedList = vi.mocked(listDocuments);
const mockedDelete = vi.mocked(deleteDocument);

function makeDocument(
  overrides: Partial<DocumentRecord> = {},
): DocumentRecord {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    filename: "annual-report.pdf",
    content_hash: "hash-1",
    status: "APPROVED",
    mime_type: "application/pdf",
    file_size_bytes: 4096,
    uploaded_at: "2026-05-01T09:00:00Z",
    processed_at: "2026-05-01T09:02:00Z",
    error_message: null,
    ...overrides,
  };
}

function makeList(
  documents: DocumentRecord[],
  overrides: Partial<DocumentListResponse> = {},
): DocumentListResponse {
  return {
    items: documents,
    total: documents.length,
    page: 1,
    page_size: 20,
    ...overrides,
  };
}

beforeEach(() => {
  mockedList.mockReset();
  mockedDelete.mockReset();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("DocumentsPage", () => {
  it("loads and displays the user's documents", async () => {
    mockedList.mockResolvedValue(makeList([makeDocument()]));

    render(<DocumentsPage />);

    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    expect(screen.getByText("Approved")).toBeInTheDocument();
    expect(screen.getByText("1 document")).toBeInTheDocument();
    expect(mockedList).toHaveBeenCalledWith(1, 20);
    expect(
      screen.getByRole("heading", { name: "Upload a document" }),
    ).toBeInTheDocument();
  });

  it("shows an empty state when the user has no documents", async () => {
    mockedList.mockResolvedValue(makeList([]));

    render(<DocumentsPage />);

    expect(await screen.findByText("No documents yet")).toBeInTheDocument();
  });

  it("reports load failures and retries on demand", async () => {
    mockedList
      .mockRejectedValueOnce(new Error("Document service unavailable"))
      .mockResolvedValueOnce(makeList([makeDocument()]));

    render(<DocumentsPage />);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Document service unavailable",
    );

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("deletes a document after confirmation and refreshes the list", async () => {
    const document = makeDocument();
    mockedList
      .mockResolvedValueOnce(makeList([document]))
      .mockResolvedValueOnce(makeList([]));
    mockedDelete.mockResolvedValue(undefined);

    render(<DocumentsPage />);

    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Delete annual-report.pdf" }),
    );
    expect(mockedDelete).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Delete document" }));

    await waitFor(() =>
      expect(mockedDelete).toHaveBeenCalledWith(document.id),
    );
    expect(await screen.findByText("No documents yet")).toBeInTheDocument();
    expect(mockedList).toHaveBeenCalledTimes(2);
  });

  it("reports deletion failures without removing the row", async () => {
    mockedList.mockResolvedValue(makeList([makeDocument()]));
    mockedDelete.mockRejectedValue(new Error("Delete failed"));

    render(<DocumentsPage />);

    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Delete annual-report.pdf" }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Delete document" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Delete failed");
    expect(screen.getByText("annual-report.pdf")).toBeInTheDocument();
  });

  it("does not submit duplicate deletes while a delete request is in flight", async () => {
    const document = makeDocument();
    let resolveDelete: (() => void) | undefined;
    mockedList
      .mockResolvedValueOnce(makeList([document]))
      .mockResolvedValueOnce(makeList([]));
    mockedDelete.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveDelete = resolve;
        }),
    );

    render(<DocumentsPage />);

    expect(await screen.findByText("annual-report.pdf")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete annual-report.pdf" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete document" }));

    await waitFor(() => expect(mockedDelete).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Delete annual-report.pdf" })).toBeDisabled();

    resolveDelete?.();
    expect(await screen.findByText("No documents yet")).toBeInTheDocument();
  });

  it("moves to the previous page when the last document on a later page is deleted", async () => {
    const pageTwoDoc = makeDocument({ id: "doc-2", filename: "second.pdf" });
    const pageOneDoc = makeDocument({ id: "doc-1", filename: "first.pdf" });
    mockedList
      .mockResolvedValueOnce(makeList([makeDocument({ id: "doc-x", filename: "filler.pdf" })], { total: 21, page: 1 }))
      .mockResolvedValueOnce(makeList([pageTwoDoc], { total: 21, page: 2, page_size: 20 }))
      .mockResolvedValueOnce(makeList([pageOneDoc], { total: 20, page: 1, page_size: 20 }));
    mockedDelete.mockResolvedValue(undefined);

    render(<DocumentsPage />);
    expect(await screen.findByText("filler.pdf")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("second.pdf")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Delete second.pdf" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete document" }));

    await waitFor(() => expect(mockedDelete).toHaveBeenCalledWith("doc-2"));
    expect(await screen.findByText("first.pdf")).toBeInTheDocument();
    expect(mockedList).toHaveBeenNthCalledWith(3, 1, 20);
  });

  it("paginates when more than one page of documents exists", async () => {
    const firstPage = [makeDocument({ id: "a", filename: "first.pdf" })];
    const secondPage = [makeDocument({ id: "b", filename: "second.pdf" })];
    mockedList
      .mockResolvedValueOnce(makeList(firstPage, { total: 21 }))
      .mockResolvedValueOnce(
        makeList(secondPage, { total: 21, page: 2 }),
      );

    render(<DocumentsPage />);

    expect(await screen.findByText("first.pdf")).toBeInTheDocument();
    expect(screen.getByText("Page 1 of 2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Next" }));

    expect(await screen.findByText("second.pdf")).toBeInTheDocument();
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
    expect(mockedList).toHaveBeenLastCalledWith(2, 20);
  });
});
