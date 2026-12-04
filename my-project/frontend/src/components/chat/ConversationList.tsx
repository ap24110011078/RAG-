import type { Conversation } from "../../services/chat";

export interface ConversationListProps {
  conversations: Conversation[];
  activeId: string | null;
  isLoading?: boolean;
  isCreating?: boolean;
  error?: string | null;
  onSelect: (conversationId: string) => void;
  onCreate: () => void;
  onRetry?: () => void;
}

function formatUpdated(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

export function ConversationList({
  conversations,
  activeId,
  isLoading = false,
  isCreating = false,
  error = null,
  onSelect,
  onCreate,
  onRetry,
}: ConversationListProps) {
  return (
    <aside
      aria-labelledby="conversations-heading"
      className="flex h-full flex-col rounded-lg border border-gray-200 bg-white shadow-sm"
    >
      <div className="flex items-center justify-between gap-2 border-b border-gray-200 px-4 py-3">
        <div>
          <h2
            id="conversations-heading"
            className="text-sm font-semibold text-gray-900"
          >
            Conversations
          </h2>
          <p className="text-xs text-gray-500">
            {conversations.length === 1
              ? "1 conversation"
              : `${conversations.length} conversations`}
          </p>
        </div>
        <button
          type="button"
          onClick={onCreate}
          disabled={isCreating}
          className="rounded-md bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isCreating ? "Creating…" : "New conversation"}
        </button>
      </div>

      {error ? (
        <div
          role="alert"
          className="border-b border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700"
        >
          <p>{error}</p>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-2 rounded-md border border-red-300 bg-white px-2 py-1 font-medium text-red-700 hover:bg-red-100"
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : null}

      {isLoading && conversations.length === 0 ? (
        <p className="px-4 py-8 text-center text-sm text-gray-500" role="status">
          Loading conversations…
        </p>
      ) : conversations.length === 0 ? (
        <div className="px-4 py-8 text-center">
          <p className="text-sm font-medium text-gray-700">No conversations yet</p>
          <p className="mt-1 text-xs text-gray-500">
            Start a new conversation to ask questions across your documents.
          </p>
        </div>
      ) : (
        <ul className="flex-1 space-y-1 overflow-y-auto p-2">
          {conversations.map((conversation) => {
            const isActive = conversation.id === activeId;
            const title = conversation.title?.trim() || "Untitled conversation";
            return (
              <li key={conversation.id}>
                <button
                  type="button"
                  onClick={() => onSelect(conversation.id)}
                  aria-current={isActive ? "true" : undefined}
                  className={`w-full rounded-md px-3 py-2 text-left transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                    isActive
                      ? "bg-indigo-50 text-indigo-900"
                      : "text-gray-700 hover:bg-gray-50"
                  }`}
                >
                  <span className="block truncate text-sm font-medium">
                    {title}
                  </span>
                  <span className="mt-0.5 block text-xs text-gray-500">
                    Updated {formatUpdated(conversation.updated_at)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}
