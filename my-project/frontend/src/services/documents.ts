/**
 * Document API client for the document management screen.
 *
 * Mirrors the FastAPI contracts in `backend/app/api/documents.py`:
 *   POST   /documents/upload
 *   GET    /documents
 *   GET    /documents/{id}/status
 *   DELETE /documents/{id}
 *
 * Authentication reuses the access token persisted by the auth layer. Until
 * the sign-in screen is implemented the key is read defensively so the UI
 * degrades to a clear error instead of crashing.
 */
import { API_BASE_URL } from "./api";

export type DocumentStatus = "UPLOADED" | "PROCESSING" | "APPROVED" | "FAILED";

export interface DocumentRecord {
  id: string;
  filename: string;
  content_hash: string;
  status: DocumentStatus;
  mime_type: string;
  file_size_bytes: number | null;
  uploaded_at: string;
  processed_at: string | null;
  error_message: string | null;
}

export interface DocumentUploadResponse extends DocumentRecord {
  is_duplicate: boolean;
  task_id: string | null;
}

export interface DocumentListResponse {
  items: DocumentRecord[];
  total: number;
  page: number;
  page_size: number;
}

export interface DocumentStatusResponse {
  id: string;
  status: DocumentStatus;
  error_message: string | null;
  processed_at: string | null;
}

export const ACCESS_TOKEN_STORAGE_KEY = "access_token";

export class DocumentApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "DocumentApiError";
    this.status = status;
    this.detail = detail;
  }
}

function getAccessToken(): string | null {
  try {
    return window.localStorage.getItem(ACCESS_TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

function extractErrorMessage(status: number, body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") {
        return first.msg;
      }
    }
  }
  if (status === 401) {
    return "Your session has expired. Sign in again to manage documents.";
  }
  if (status === 403) {
    return "You do not have permission to access this document.";
  }
  if (status === 404) {
    return "The document could not be found.";
  }
  if (status === 413) {
    return "The file is too large. Upload a PDF smaller than 50 MB.";
  }
  return `Request failed with status ${status}.`;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const token = getAccessToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const isFormData = options.body instanceof FormData;
  if (options.body && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  } catch (error) {
    throw new DocumentApiError(
      0,
      "Could not reach the document service. Check your connection and try again.",
      error,
    );
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    throw new DocumentApiError(
      response.status,
      extractErrorMessage(response.status, body),
      body,
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

/** Upload one PDF. The browser sets the multipart boundary automatically. */
export async function uploadDocument(
  file: File,
): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return request<DocumentUploadResponse>("/documents/upload", {
    method: "POST",
    body: formData,
  });
}

/** List the current user's active documents, newest first. */
export async function listDocuments(
  page = 1,
  pageSize = 20,
): Promise<DocumentListResponse> {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  return request<DocumentListResponse>(`/documents?${params.toString()}`);
}

/** Poll the processing status of one document. */
export async function getDocumentStatus(
  documentId: string,
): Promise<DocumentStatusResponse> {
  return request<DocumentStatusResponse>(
    `/documents/${encodeURIComponent(documentId)}/status`,
  );
}

/** Soft-delete a document; it disappears from listings immediately. */
export async function deleteDocument(documentId: string): Promise<void> {
  return request<void>(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}
