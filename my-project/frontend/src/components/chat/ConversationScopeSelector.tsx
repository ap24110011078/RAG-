import { useMemo, useState } from "react";
import type { DocumentRecord } from "../../services/documents";

export interface ConversationScopeSelectorProps {
  documents: DocumentRecord[];
  selectedIds: string[];
  isLoading?: boolean;
  isSaving?: boolean;
  error?: string | null;
  disabled?: boolean;
  onChange: (documentIds: string[]) => void | Promise<void>;
}

function labelForDocument(document: DocumentRecord): string {
  const name = document.filename?.trim() || "Untitled document";
  return name;
}

export function ConversationScopeSelector({
  documents,
  selectedIds,
  isLoading = false,
  isSaving = false,
  error = null,
  disabled = false,
  onChange,
}: ConversationScopeSelectorProps) {
  const [draftId, setDraftId] = useState("");

  const documentsById = useMemo(() => {
    return new Map(documents.map((document) => [document.id, document]));
  }, [documents]);

  const availableDocuments = useMemo(() => {
    const selected = new Set(selectedIds);
    return documents.filter((document) => !selected.has(document.id));
  }, [documents, selectedIds]);

  const selectedEntries = useMemo(() => {
    return selectedIds.map((id) => {
      const document = documentsById.get(id);
      return {
        id,
        label: document ? labelForDocument(document) : "Unavailable document",
        missing: !document,
        status: document?.status ?? null,
      };
    });
  }, [documentsById, selectedIds]);

  const handleAdd = () => {
    const id = draftId.trim();
    if (!id || selectedIds.includes(id)) {
      return;
    }
    setDraftId("");
    void onChange([...selectedIds, id]);
  };

  const handleRemove = (id: string) => {
    void onChange(selectedIds.filter((value) => value !== id));
  };

  const handleClear = () => {
    setDraftId("");
    void onChange([]);
  };

  const controlsDisabled = disabled || isSaving;

  return (
    <section
      aria-labelledby="conversation-scope-heading"
      className="border-b border-gray-200 bg-gray-50 px-5 py-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3
            id="conversation-scope-heading"
            className="text-sm font-semibold text-gray-900"
          >
            Document scope
          </h3>
          <p className="mt-0.5 text-xs text-gray-600">
            {selectedIds.length === 0
              ? "Searching all your documents."
              : `Searching ${selectedIds.length} selected document${selectedIds.length === 1 ? "" : "s"}.`}
            {isSaving ? " Saving scope..." : ""}
          </p>
        </div>
        {selectedIds.length > 0 ? (
          <button
            type="button"
            onClick={handleClear}
            disabled={controlsDisabled}
            className="rounded-md border border-gray-300 bg-white px-2.5 py-1 text-xs font-medium text-gray-700 hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-60"
          >
            Use all documents
          </button>
        ) : null}
      </div>

      {error ? (
        <p role="alert" className="mt-2 text-xs text-red-700">
          {error}
        </p>
      ) : null}

      {selectedEntries.length > 0 ? (
        <ul className="mt-3 flex flex-wrap gap-2" aria-label="Selected documents">
          {selectedEntries.map((entry) => (
            <li
              key={entry.id}
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs ${
                entry.missing
                  ? "border-amber-200 bg-amber-50 text-amber-800"
                  : "border-indigo-200 bg-indigo-50 text-indigo-800"
              }`}
            >
              <span className="max-w-[16rem] truncate">
                {entry.label}
                {entry.missing ? " (removed)" : ""}
                {!entry.missing && entry.status && entry.status !== "APPROVED"
                  ? ` (${entry.status.toLowerCase()})`
                  : ""}
              </span>
              <button
                type="button"
                aria-label={`Remove ${entry.label} from scope`}
                onClick={() => handleRemove(entry.id)}
                disabled={controlsDisabled}
                className="rounded-full px-1 text-current hover:bg-white/70 disabled:cursor-not-allowed disabled:opacity-60"
              >
                x
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-3 text-xs text-gray-500">
          No scope selected. Answers can use any approved document you own.
        </p>
      )}

      <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="min-w-0 flex-1">
          <label
            htmlFor="conversation-scope-select"
            className="block text-xs font-medium text-gray-700"
          >
            Add document to scope
          </label>
          <select
            id="conversation-scope-select"
            value={draftId}
            onChange={(event) => setDraftId(event.target.value)}
            disabled={controlsDisabled || isLoading}
            className="mt-1 block w-full rounded-md border border-gray-300 bg-white px-3 py-2 text-sm text-gray-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:cursor-not-allowed disabled:bg-gray-100"
          >
            <option value="">
              {isLoading
                ? "Loading documents..."
                : availableDocuments.length === 0
                  ? "No more documents available"
                  : "Select a document"}
            </option>
            {availableDocuments.map((document) => (
              <option key={document.id} value={document.id}>
                {labelForDocument(document)}
                {document.status !== "APPROVED" ? ` (${document.status.toLowerCase()})` : ""}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          onClick={handleAdd}
          disabled={controlsDisabled || isLoading || !draftId}
          className="rounded-md border border-indigo-300 bg-white px-3 py-2 text-sm font-medium text-indigo-700 hover:bg-indigo-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          Add
        </button>
      </div>
      <p className="mt-2 text-[11px] text-gray-500">
        Only your documents are listed. Scope changes apply to the next message.
      </p>
    </section>
  );
}
