import { useCallback, useEffect, useState } from "react";
import { DocumentList } from "../components/documents/DocumentList";
import { DocumentUploadForm } from "../components/documents/DocumentUploadForm";
import {
  deleteDocument,
  listDocuments,
  type DocumentRecord,
} from "../services/documents";

const PAGE_SIZE = 20;
const POLL_INTERVAL_MS = 5000;
const PENDING_STATUSES = new Set(["UPLOADED", "PROCESSING"]);

export function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  const load = useCallback(
    async (targetPage: number, options: { background?: boolean } = {}) => {
      if (!options.background) {
        setIsLoading(true);
      }
      try {
        const result = await listDocuments(targetPage, PAGE_SIZE);
        setDocuments(result.items);
        setTotal(result.total);
        setPage(result.page);
        setError(null);
        setLastUpdated(new Date());
      } catch (loadError) {
        setError(
          loadError instanceof Error
            ? loadError.message
            : "Could not load your documents.",
        );
      } finally {
        if (!options.background) {
          setIsLoading(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    void load(1);
  }, [load]);

  const hasPendingDocuments = documents.some((document) =>
    PENDING_STATUSES.has(document.status),
  );

  // Poll while documents are being ingested so the status column stays live.
  useEffect(() => {
    if (!hasPendingDocuments) {
      return;
    }
    const timer = window.setInterval(() => {
      void load(page, { background: true });
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [hasPendingDocuments, page, load]);

  const handleUploaded = () => {
    void load(1);
  };

  const handleDelete = async (documentId: string) => {
    if (deletingId) {
      return;
    }
    setDeletingId(documentId);
    setError(null);
    try {
      await deleteDocument(documentId);
      const targetPage = documents.length === 1 && page > 1 ? page - 1 : page;
      await load(targetPage);
    } catch (deleteError) {
      setError(
        deleteError instanceof Error
          ? deleteError.message
          : "Could not delete the document.",
      );
    } finally {
      setDeletingId(null);
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Documents</h1>
          <p className="mt-1 text-sm text-gray-600">
            Upload PDFs, track ingestion status, and manage what the assistant
            can search.
          </p>
        </div>
        {lastUpdated ? (
          <p className="text-xs text-gray-500" aria-live="polite">
            Last updated {lastUpdated.toLocaleTimeString()}
          </p>
        ) : null}
      </header>

      {error ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={() => void load(page)}
            className="rounded-md border border-red-300 bg-white px-3 py-1.5 text-sm font-medium text-red-700 transition-colors hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
          >
            Retry
          </button>
        </div>
      ) : null}

      <DocumentUploadForm onUploaded={handleUploaded} />

      <DocumentList
        documents={documents}
        total={total}
        isLoading={isLoading}
        deletingId={deletingId}
        onDelete={(documentId) => void handleDelete(documentId)}
        onRefresh={() => void load(page)}
      />

      {totalPages > 1 ? (
        <nav
          aria-label="Document pagination"
          className="flex items-center justify-between rounded-lg border border-gray-200 bg-white px-4 py-3 text-sm text-gray-600 shadow-sm"
        >
          <span>
            Page {page} of {totalPages}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => void load(page - 1)}
              disabled={page <= 1 || isLoading}
              className="rounded-md border border-gray-300 bg-white px-3 py-1.5 font-medium text-gray-700 shadow-sm transition-colors hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Previous
            </button>
            <button
              type="button"
              onClick={() => void load(page + 1)}
              disabled={page >= totalPages || isLoading}
              className="rounded-md border border-gray-300 bg-white px-3 py-1.5 font-medium text-gray-700 shadow-sm transition-colors hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              Next
            </button>
          </div>
        </nav>
      ) : null}
    </div>
  );
}
