/**
 * Chat API client for grounded questions and conversation history.
 *
 * Mirrors the FastAPI contracts in `backend/app/api/chat.py` and
 * `backend/app/api/conversations.py`:
 *   POST /chat/query
 *   POST /conversations
 *   GET  /conversations
 *   GET  /conversations/{id}/messages
 *   POST /conversations/{id}/messages
 *
 * Authentication reuses the access token persisted by the auth layer. The key
 * is read defensively so the UI can render a clear error instead of crashing
 * when no session is present.
 */
import { API_BASE_URL } from "./api";
import { ACCESS_TOKEN_STORAGE_KEY } from "./documents";

export interface Citation {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string | null;
  page_number: number | null;
  section_id: string | null;
  heading: string | null;
  snippet: string;
  score: number | null;
  sources: string[];
  metadata: Record<string, unknown>;
}

export interface RetrievalMetadata {
  top_k?: number;
  document_ids?: string[];
  semantic_results?: number;
  keyword_results?: number;
  fused_results?: number;
  evidence_count?: number;
  evidence_truncated?: boolean;
  retrieval_latency_ms?: number | null;
  total_latency_ms?: number | null;
  sources?: Record<string, number>;
  provider?: string | null;
  model?: string | null;
  finish_reason?: string | null;
  usage?: Record<string, unknown>;
  reason?: string | null;
  [key: string]: unknown;
}

export interface Conversation {
  id: string;
  title: string | null;
  document_scope: string[] | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: Conversation[];
  total: number;
  page: number;
  page_size: number;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: string;
  content: string;
  standalone_query: string | null;
  citations: Citation[];
  retrieval: RetrievalMetadata;
  created_at: string;
}

export interface MessageListResponse {
  items: ChatMessage[];
  total: number;
}

export interface ChatQueryResponse {
  query: string;
  standalone_query: string;
  answer: string;
  citations: Citation[];
  retrieval: RetrievalMetadata;
}

export interface ConversationMessageResponse {
  conversation_id: string;
  answer: string;
  content: string;
  standalone_query: string;
  citations: Citation[];
  retrieval: RetrievalMetadata;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
}

export class ChatApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ChatApiError";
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
    return "Your session has expired. Sign in again to continue chatting.";
  }
  if (status === 403) {
    return "You do not have permission to access this conversation.";
  }
  if (status === 404) {
    return "The conversation could not be found.";
  }
  if (status === 503) {
    return "Answer generation is temporarily unavailable. Please try again.";
  }
  return `Request failed with status ${status}.`;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const token = getAccessToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  } catch (error) {
    throw new ChatApiError(
      0,
      "Could not reach the chat service. Check your connection and try again.",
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
    throw new ChatApiError(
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

/** Ask a grounded question, optionally scoped to specific documents. */
export async function sendChatQuery(
  query: string,
  documentIds: string[] = [],
): Promise<ChatQueryResponse> {
  return request<ChatQueryResponse>("/chat/query", {
    method: "POST",
    body: JSON.stringify({ query, document_ids: documentIds }),
  });
}

/** Create an empty conversation owned by the current user. */
export async function createConversation(
  title?: string,
): Promise<Conversation> {
  return request<Conversation>("/conversations", {
    method: "POST",
    body: JSON.stringify(title ? { title } : {}),
  });
}

/** List the current user's conversations, most recently updated first. */
export async function listConversations(
  page = 1,
  pageSize = 20,
): Promise<ConversationListResponse> {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  return request<ConversationListResponse>(
    `/conversations?${params.toString()}`,
  );
}

/** Load a conversation's messages in chronological order. */
export async function listConversationMessages(
  conversationId: string,
  limit = 100,
): Promise<MessageListResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  return request<MessageListResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages?${params.toString()}`,
  );
}

/** Send a user message and receive the persisted user/assistant turn. */
export async function sendConversationMessage(
  conversationId: string,
  content: string,
  documentIds: string[] = [],
): Promise<ConversationMessageResponse> {
  return request<ConversationMessageResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "POST",
      body: JSON.stringify({ content, document_ids: documentIds }),
    },
  );
}

/** Update the document scope for a conversation. Use null to clear scope. */
export async function updateConversationScope(
  conversationId: string,
  documentScope: string[] | null,
): Promise<Conversation> {
  return request<Conversation>(
    `/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: "PATCH",
      body: JSON.stringify({ document_scope: documentScope }),
    },
  );
}
