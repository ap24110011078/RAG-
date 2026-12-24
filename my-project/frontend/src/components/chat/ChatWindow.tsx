import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import type { ChatMessage, Citation } from "../../services/chat";

export interface ChatWindowProps {
  title?: string;
  messages: ChatMessage[];
  isLoading?: boolean;
  isSending?: boolean;
  error?: string | null;
  inputDisabled?: boolean;
  scopeControls?: ReactNode;
  onSend: (content: string) => void | Promise<void>;
  onRetry?: () => void;
}

function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function citationSource(citation: Citation): string {
  return citation.filename?.trim() || "Untitled document";
}

export function CitationList({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) {
    return null;
  }
  return (
    <section
      aria-label="Sources"
      className="mt-3 rounded-md border border-gray-200 bg-gray-50 px-3 py-2"
    >
      <h4 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
        Sources
      </h4>
      <ol className="mt-2 space-y-2">
        {citations.map((citation) => (
          <li
            key={`${citation.index}-${citation.chunk_id}`}
            className="text-xs text-gray-700"
          >
            <p className="font-medium text-gray-800">
              <span className="mr-1 inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-indigo-100 px-1 text-[11px] font-semibold text-indigo-700">
                {citation.index}
              </span>
              {citationSource(citation)}
              {citation.page_number !== null
                ? ` · page ${citation.page_number}`
                : ""}
              {citation.heading ? ` · ${citation.heading}` : ""}
            </p>
            {citation.snippet ? (
              <p className="mt-1 text-gray-600">{citation.snippet}</p>
            ) : null}
            <p className="mt-0.5 text-[11px] text-gray-400">
              Document {citation.document_id}
            </p>
          </li>
        ))}
      </ol>
    </section>
  );
}

export function ChatWindow({
  title = "Chat",
  messages,
  isLoading = false,
  isSending = false,
  error = null,
  inputDisabled = false,
  scopeControls = null,
  onSend,
  onRetry,
}: ChatWindowProps) {
  const [content, setContent] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const node = endRef.current;
    if (node && typeof node.scrollIntoView === "function") {
      node.scrollIntoView({ block: "end" });
    }
  }, [messages, isSending]);

  const submitContent = () => {
    const trimmed = content.trim();
    if (!trimmed || isSending || inputDisabled) {
      return;
    }
    setContent("");
    void onSend(trimmed);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    submitContent();
  };

  return (
    <section
      aria-labelledby="chat-window-heading"
      className="flex min-h-[32rem] flex-col rounded-lg border border-gray-200 bg-white shadow-sm"
    >
      <div className="border-b border-gray-200 px-5 py-4">
        <h2
          id="chat-window-heading"
          className="text-lg font-semibold text-gray-900"
        >
          {title}
        </h2>
        <p className="mt-0.5 text-sm text-gray-500">
          Answers are grounded in your ingested documents and include citations.
        </p>
      </div>

      {scopeControls}

      {error ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 border-b border-red-200 bg-red-50 px-5 py-3 text-sm text-red-700"
        >
          <span>{error}</span>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="rounded-md border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-100"
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : null}

      <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
        {isLoading && messages.length === 0 ? (
          <p className="py-10 text-center text-sm text-gray-500" role="status">
            Loading conversation…
          </p>
        ) : messages.length === 0 ? (
          <div className="py-10 text-center">
            <p className="text-sm font-medium text-gray-700">
              Ask a question to get started
            </p>
            <p className="mt-1 text-sm text-gray-500">
              Try “What are the key findings in the latest report?”
            </p>
          </div>
        ) : (
          messages.map((message) => {
            const isUser = message.role === "user";
            return (
              <article
                key={message.id}
                aria-label={isUser ? "Your message" : "Assistant answer"}
                className={`flex ${isUser ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-[85%] rounded-lg px-4 py-3 ${
                    isUser
                      ? "bg-indigo-600 text-white"
                      : "border border-gray-200 bg-gray-50 text-gray-900"
                  }`}
                >
                  <p className="whitespace-pre-wrap text-sm">{message.content}</p>
                  {!isUser ? (
                    <CitationList citations={message.citations ?? []} />
                  ) : null}
                  <p
                    className={`mt-2 text-[11px] ${
                      isUser ? "text-indigo-100" : "text-gray-400"
                    }`}
                  >
                    {isUser ? "You" : "Assistant"} · {formatTime(message.created_at)}
                  </p>
                </div>
              </article>
            );
          })
        )}

        {isSending ? (
          <p className="text-sm italic text-gray-500" role="status">
            Searching your documents and drafting an answer…
          </p>
        ) : null}
        <div ref={endRef} />
      </div>

      <form
        onSubmit={handleSubmit}
        className="border-t border-gray-200 px-5 py-4"
      >
        <label htmlFor="chat-input" className="sr-only">
          Ask a question
        </label>
        <div className="flex items-end gap-2">
          <textarea
            id="chat-input"
            value={content}
            onChange={(event) => setContent(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                submitContent();
              }
            }}
            rows={2}
            maxLength={2000}
            disabled={inputDisabled}
            placeholder="Ask a question about your documents…"
            className="min-h-[2.75rem] flex-1 resize-y rounded-md border border-gray-300 px-3 py-2 text-sm text-gray-900 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:cursor-not-allowed disabled:bg-gray-50"
          />
          <button
            type="submit"
            disabled={inputDisabled || isSending || !content.trim()}
            className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSending ? "Sending…" : "Send"}
          </button>
        </div>
      </form>
    </section>
  );
}
