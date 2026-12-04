import { useRef, useState, type ChangeEvent, type FormEvent } from "react";
import {
  uploadDocument,
  type DocumentUploadResponse,
} from "../../services/documents";

const MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024; // keep in sync with backend FR-028
const PDF_EXTENSION = ".pdf";
const PDF_MIME_TYPE = "application/pdf";

export interface DocumentUploadFormProps {
  /** Called with the API response after a successful (or duplicate) upload. */
  onUploaded?: (document: DocumentUploadResponse) => void;
  /** Injectable for tests; defaults to the real API client. */
  upload?: (file: File) => Promise<DocumentUploadResponse>;
}

function validateFile(file: File): string | null {
  const isPdfName = file.name.toLowerCase().endsWith(PDF_EXTENSION);
  const isPdfType = file.type === PDF_MIME_TYPE || file.type === "";
  if (!isPdfName || !isPdfType) {
    return "Only PDF files are supported. Choose a file ending in .pdf.";
  }
  if (file.size === 0) {
    return "The selected file is empty. Choose a non-empty PDF.";
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return "The selected file is larger than the 50 MB upload limit.";
  }
  return null;
}

export function DocumentUploadForm({
  onUploaded,
  upload = uploadDocument,
}: DocumentUploadFormProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  function resetInput() {
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
    setSuccess(null);
    setError(file ? validateFile(file) : null);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSuccess(null);

    if (!selectedFile) {
      setError("Select a PDF file to upload.");
      return;
    }

    const validationError = validateFile(selectedFile);
    if (validationError) {
      setError(validationError);
      return;
    }

    setError(null);
    setIsUploading(true);
    try {
      const result = await upload(selectedFile);
      const message = result.is_duplicate
        ? `"${result.filename}" is already in your library.`
        : `"${result.filename}" uploaded. Processing will begin shortly.`;
      setSuccess(message);
      setSelectedFile(null);
      resetInput();
      onUploaded?.(result);
    } catch (uploadError) {
      setError(
        uploadError instanceof Error
          ? uploadError.message
          : "Upload failed. Please try again.",
      );
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <section
      aria-labelledby="upload-heading"
      className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm"
    >
      <h2 id="upload-heading" className="text-lg font-semibold text-gray-900">
        Upload a document
      </h2>
      <p className="mt-1 text-sm text-gray-600">
        PDF only, up to 50 MB. The original file is stored securely and
        processed in the background.
      </p>

      <form className="mt-4 space-y-4" onSubmit={handleSubmit} noValidate>
        <div>
          <label
            htmlFor="document-file"
            className="block text-sm font-medium text-gray-700"
          >
            PDF file
          </label>
          <input
            ref={inputRef}
            id="document-file"
            name="file"
            type="file"
            accept=".pdf,application/pdf"
            onChange={handleFileChange}
            disabled={isUploading}
            className="mt-1 block w-full cursor-pointer rounded-md border border-gray-300 bg-white px-3 py-2 text-sm text-gray-700 file:mr-3 file:rounded-md file:border-0 file:bg-indigo-50 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-indigo-700 hover:file:bg-indigo-100 disabled:cursor-not-allowed disabled:opacity-60"
          />
          {selectedFile ? (
            <p className="mt-2 text-sm text-gray-500" data-testid="selected-file">
              Selected: {selectedFile.name}
            </p>
          ) : null}
        </div>

        <button
          type="submit"
          disabled={isUploading}
          className="inline-flex items-center rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-indigo-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isUploading ? "Uploading…" : "Upload document"}
        </button>

        <div aria-live="polite" className="space-y-2">
          {error ? (
            <p
              role="alert"
              className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700"
            >
              {error}
            </p>
          ) : null}
          {success ? (
            <p
              role="status"
              className="rounded-md border border-green-200 bg-green-50 px-3 py-2 text-sm text-green-700"
            >
              {success}
            </p>
          ) : null}
        </div>
      </form>
    </section>
  );
}
