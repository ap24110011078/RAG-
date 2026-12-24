import { useState } from "react";
import type { DocumentRecord, DocumentStatus } from "../../services/documents";

const STATUS_STYLES: Record<DocumentStatus, string> = {
  UPLOADED: "border-slate-200 bg-slate-100 text-slate-700",
  PROCESSING: "border-amber-200 bg-amber-100 text-amber-800",
  APPROVED: "border-green-200 bg-green-100 text-green-800",
  FAILED: "border-red-200 bg-red-100 text-red-800",
};

const STATUS_LABELS: Record<DocumentStatus, string> = {
  UPLOADED: "Uploaded",
  PROCESSING: "Processing",
  APPROVED: "Approved",
  FAILED: "Failed",
};

export interface DocumentListProps {
  documents: DocumentRecord[];
  total?: number;
  isLoading?: boolean;
  deletingId?: string | null;
  onDelete?: (documentId: string) => void;
  onRefresh?: () => void;
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function formatFileSize(bytes: number | null): string | null {
  if (bytes === null || !Number.isFinite(bytes) || bytes <= 0) {
    return null;
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function StatusBadge({ status }: { status: DocumentStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${STATUS_STYLES[status]}`}
    >
      {STATUS_LABELS[status]}
    </span>
  );
}

export function DocumentList({
  documents,
  total,
  isLoading = false,
  deletingId = null,
  onDelete,
  onRefresh,
}: DocumentListProps) {
  const count = total ?? documents.length;
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);
  const pendingDocument = pendingDeleteId
    ? documents.find((document) => document.id === pendingDeleteId) ?? null
    : null;
  const isDeletingPending =
    pendingDeleteId !== null && deletingId === pendingDeleteId;

  const handleRequestDelete = (documentId: string) => {
    if (deletingId) {
      return;
    }
    setPendingDeleteId(documentId);
  };

  const handleCancelDelete = () => {
    if (isDeletingPending) {
      return;
    }
    setPendingDeleteId(null);
  };

  const handleConfirmDelete = () => {
    if (!pendingDocument || !onDelete || isDeletingPending || deletingId) {
      return;
    }
    const id = pendingDocument.id;
    setPendingDeleteId(null);
    onDelete(id);
  };

  return (
    <section
      aria-labelledby="documents-heading"
      className="rounded-lg border border-gray-200 bg-white shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-200 px-6 py-4">
        <div>
          <h2 id="documents-heading" className="text-lg font-semibold text-gray-900">
            Your documents
          </h2>
          <p className="mt-0.5 text-sm text-gray-500">
            {count === 1 ? "1 document" : `${count} documents`}
          </p>
        </div>
        {onRefresh ? (
          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoading}
            className="rounded-md border border-gray-300 bg-white px-3 py-1.5 text-sm font-medium text-gray-700 shadow-sm transition-colors hover:bg-gray-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isLoading ? "Refreshing…" : "Refresh"}
          </button>
        ) : null}
      </div>

      {isLoading && documents.length === 0 ? (
        <p className="px-6 py-10 text-center text-sm text-gray-500" role="status">
          Loading documents…
        </p>
      ) : documents.length === 0 ? (
        <div className="px-6 py-10 text-center">
          <p className="text-sm font-medium text-gray-700">No documents yet</p>
          <p className="mt-1 text-sm text-gray-500">
            Upload a PDF above to start building your knowledge base.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-gray-200">
            <thead className="bg-gray-50">
              <tr>
                <th
                  scope="col"
                  className="px-6 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500"
                >
                  Document
                </th>
                <th
                  scope="col"
                  className="px-6 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500"
                >
                  Status
                </th>
                <th
                  scope="col"
                  className="px-6 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500"
                >
                  Uploaded
                </th>
                <th
                  scope="col"
                  className="px-6 py-3 text-left text-xs font-semibold uppercase tracking-wide text-gray-500"
                >
                  Document ID
                </th>
                {onDelete ? (
                  <th scope="col" className="px-6 py-3 text-right text-xs font-semibold uppercase tracking-wide text-gray-500">
                    Actions
                  </th>
                ) : null}
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-200">
              {documents.map((document) => {
                const fileSize = formatFileSize(document.file_size_bytes);
                const isDeleting = deletingId === document.id;
                const isConfirming = pendingDeleteId === document.id;
                return (
                  <tr key={document.id} className="hover:bg-gray-50">
                    <td className="px-6 py-4 align-top">
                      <p className="text-sm font-medium text-gray-900">
                        {document.filename}
                      </p>
                      <p className="mt-0.5 text-xs text-gray-500">
                        {[document.mime_type, fileSize]
                          .filter(Boolean)
                          .join(" · ")}
                      </p>
                      {document.status === "FAILED" && document.error_message ? (
                        <p className="mt-1 max-w-md text-xs text-red-700">
                          {document.error_message}
                        </p>
                      ) : null}
                    </td>
                    <td className="px-6 py-4 align-top">
                      <StatusBadge status={document.status} />
                    </td>
                    <td className="whitespace-nowrap px-6 py-4 align-top text-sm text-gray-600">
                      <time dateTime={document.uploaded_at}>
                        {formatDate(document.uploaded_at)}
                      </time>
                    </td>
                    <td className="px-6 py-4 align-top">
                      <code
                        className="text-xs text-gray-500"
                        title={document.id}
                      >
                        {document.id}
                      </code>
                    </td>
                    {onDelete ? (
                      <td className="px-6 py-4 text-right align-top">
                        <button
                          type="button"
                          onClick={() => handleRequestDelete(document.id)}
                          disabled={isDeleting || deletingId !== null}
                          aria-label={`Delete ${document.filename}`}
                          aria-haspopup="dialog"
                          aria-expanded={isConfirming}
                          className="rounded-md border border-red-200 bg-white px-3 py-1.5 text-sm font-medium text-red-700 shadow-sm transition-colors hover:bg-red-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:cursor-not-allowed disabled:opacity-60"
                        >
                          {isDeleting ? "Deleting…" : "Delete"}
                        </button>
                      </td>
                    ) : null}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {pendingDocument && onDelete ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 px-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-document-title"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              handleCancelDelete();
            }
          }}
        >
          <div className="w-full max-w-md rounded-lg bg-white p-6 shadow-xl">
            <h3 id="delete-document-title" className="text-lg font-semibold text-gray-900">
              Delete document?
            </h3>
            <p className="mt-2 text-sm text-gray-600">
              This will remove <span className="font-medium text-gray-900">{pendingDocument.filename}</span> from
              your documents. This action cannot be undone.
            </p>
            <div className="mt-6 flex justify-end gap-3">
              <button
                type="button"
                onClick={handleCancelDelete}
                disabled={isDeletingPending}
                className="rounded-md border border-gray-300 bg-white px-4 py-2 text-sm font-medium text-gray-700 shadow-sm transition-colors hover:bg-gray-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                disabled={isDeletingPending}
                className="rounded-md border border-red-300 bg-red-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-red-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isDeletingPending ? "Deleting…" : "Delete document"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}
