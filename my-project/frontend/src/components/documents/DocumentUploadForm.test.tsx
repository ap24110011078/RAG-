import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { DocumentUploadForm } from "./DocumentUploadForm";
import type { DocumentUploadResponse } from "../../services/documents";

function makeResponse(
  overrides: Partial<DocumentUploadResponse> = {},
): DocumentUploadResponse {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    filename: "report.pdf",
    content_hash: "abc123",
    status: "UPLOADED",
    mime_type: "application/pdf",
    file_size_bytes: 1024,
    uploaded_at: "2026-01-01T00:00:00Z",
    processed_at: null,
    error_message: null,
    is_duplicate: false,
    task_id: "task-1",
    ...overrides,
  };
}

function pdfFile(name = "report.pdf") {
  return new File(["%PDF-1.4 test"], name, { type: "application/pdf" });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("DocumentUploadForm", () => {
  it("renders the PDF picker and upload action", () => {
    render(<DocumentUploadForm upload={vi.fn()} />);

    expect(screen.getByLabelText("PDF file")).toHaveAttribute(
      "accept",
      ".pdf,application/pdf",
    );
    expect(
      screen.getByRole("button", { name: "Upload document" }),
    ).toBeEnabled();
  });

  it("rejects non-PDF files before calling the API", async () => {
    const upload = vi.fn();
    render(<DocumentUploadForm upload={upload} />);

    fireEvent.change(screen.getByLabelText("PDF file"), {
      target: {
        files: [new File(["plain"], "notes.txt", { type: "text/plain" })],
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Upload document" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Only PDF files are supported/,
    );
    expect(upload).not.toHaveBeenCalled();
  });

  it("requires a file before uploading", async () => {
    const upload = vi.fn();
    render(<DocumentUploadForm upload={upload} />);

    fireEvent.click(screen.getByRole("button", { name: "Upload document" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Select a PDF file to upload.",
    );
    expect(upload).not.toHaveBeenCalled();
  });

  it("uploads a valid PDF and reports success", async () => {
    const upload = vi.fn().mockResolvedValue(makeResponse());
    const onUploaded = vi.fn();
    render(<DocumentUploadForm upload={upload} onUploaded={onUploaded} />);

    fireEvent.change(screen.getByLabelText("PDF file"), {
      target: { files: [pdfFile("annual-report.pdf")] },
    });
    expect(screen.getByTestId("selected-file")).toHaveTextContent(
      "annual-report.pdf",
    );

    fireEvent.click(screen.getByRole("button", { name: "Upload document" }));

    await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));
    expect((upload.mock.calls[0][0] as File).name).toBe("annual-report.pdf");
    expect(await screen.findByRole("status")).toHaveTextContent(
      /uploaded\. Processing will begin shortly/,
    );
    expect(onUploaded).toHaveBeenCalledWith(
      expect.objectContaining({ filename: "report.pdf", status: "UPLOADED" }),
    );
    expect(
      screen.getByRole("button", { name: "Upload document" }),
    ).toBeEnabled();
  });

  it("explains duplicate uploads without re-enqueueing work", async () => {
    const upload = vi
      .fn()
      .mockResolvedValue(makeResponse({ is_duplicate: true, task_id: null }));
    render(<DocumentUploadForm upload={upload} />);

    fireEvent.change(screen.getByLabelText("PDF file"), {
      target: { files: [pdfFile()] },
    });
    fireEvent.click(screen.getByRole("button", { name: "Upload document" }));

    expect(await screen.findByRole("status")).toHaveTextContent(
      /already in your library/,
    );
  });

  it("surfaces API failures and allows another attempt", async () => {
    const upload = vi.fn().mockRejectedValue(new Error("Upload service offline"));
    render(<DocumentUploadForm upload={upload} />);

    fireEvent.change(screen.getByLabelText("PDF file"), {
      target: { files: [pdfFile()] },
    });
    fireEvent.click(screen.getByRole("button", { name: "Upload document" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Upload service offline",
    );
    expect(
      screen.getByRole("button", { name: "Upload document" }),
    ).toBeEnabled();
  });
});
