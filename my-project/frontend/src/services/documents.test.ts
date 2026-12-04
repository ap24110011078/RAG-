import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ACCESS_TOKEN_STORAGE_KEY,
  DocumentApiError,
  deleteDocument,
  getDocumentStatus,
  listDocuments,
  uploadDocument,
} from "./documents";

const API_BASE = "http://localhost:8000/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  window.localStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe("documents API client", () => {
  it("uploads multipart form data with the bearer token", async () => {
    window.localStorage.setItem(ACCESS_TOKEN_STORAGE_KEY, "token-123");
    fetchMock.mockResolvedValue(
      jsonResponse({ id: "doc-1", filename: "report.pdf", is_duplicate: false }),
    );
    const file = new File(["%PDF"], "report.pdf", {
      type: "application/pdf",
    });

    const result = await uploadDocument(file);

    expect(result.id).toBe("doc-1");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE}/documents/upload`);
    expect(init?.method).toBe("POST");
    expect(init?.body).toBeInstanceOf(FormData);
    const uploaded = (init?.body as FormData).get("file") as File;
    expect(uploaded.name).toBe("report.pdf");
    const headers = new Headers(init?.headers);
    expect(headers.get("Authorization")).toBe("Bearer token-123");
    expect(headers.get("Content-Type")).toBeNull();
  });

  it("lists documents with validated pagination parameters", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ items: [], total: 0, page: 2, page_size: 10 }),
    );

    const result = await listDocuments(2, 10);

    expect(result.page).toBe(2);
    expect(fetchMock.mock.calls[0][0]).toBe(
      `${API_BASE}/documents?page=2&page_size=10`,
    );
  });

  it("fetches processing status for a document", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({
        id: "doc-1",
        status: "PROCESSING",
        error_message: null,
        processed_at: null,
      }),
    );

    await expect(getDocumentStatus("doc-1")).resolves.toMatchObject({
      status: "PROCESSING",
    });
    expect(fetchMock.mock.calls[0][0]).toBe(
      `${API_BASE}/documents/doc-1/status`,
    );
  });

  it("resolves delete on a 204 response", async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));

    await expect(deleteDocument("doc-1")).resolves.toBeUndefined();
    expect(fetchMock.mock.calls[0][1]?.method).toBe("DELETE");
  });

  it("raises a typed error with the backend detail message", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ detail: "Only PDF files are supported." }, 400),
    );

    const request = uploadDocument(new File(["x"], "a.pdf"));

    await expect(request).rejects.toBeInstanceOf(DocumentApiError);
    await expect(request).rejects.toMatchObject({ status: 400 });
    await expect(request).rejects.toThrow("Only PDF files are supported.");
  });

  it("explains session expiry for unauthenticated requests", async () => {
    fetchMock.mockResolvedValue(new Response(null, { status: 401 }));

    await expect(listDocuments()).rejects.toThrow(/session has expired/i);
  });

  it("wraps network failures in a DocumentApiError", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));

    await expect(listDocuments()).rejects.toBeInstanceOf(DocumentApiError);
    await expect(listDocuments()).rejects.toThrow(/Could not reach/);
  });
});
