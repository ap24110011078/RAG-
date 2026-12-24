import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ChatApiError,
  createConversation,
  listConversationMessages,
  listConversations,
  sendChatQuery,
  sendConversationMessage,
  updateConversationScope,
} from "./chat";
import { ACCESS_TOKEN_STORAGE_KEY } from "./documents";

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

describe("chat API client", () => {
  it("posts a grounded query with the bearer token", async () => {
    window.localStorage.setItem(ACCESS_TOKEN_STORAGE_KEY, "token-123");
    fetchMock.mockResolvedValue(
      jsonResponse({
        query: "What changed?",
        standalone_query: "What changed?",
        answer: "Revenue grew [1].",
        citations: [{ index: 1 }],
        retrieval: { evidence_count: 1 },
      }),
    );

    const result = await sendChatQuery("What changed?", ["doc-1"]);

    expect(result.answer).toBe("Revenue grew [1].");
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_BASE}/chat/query`);
    expect(options?.method).toBe("POST");
    expect(options?.body).toBe(
      JSON.stringify({ query: "What changed?", document_ids: ["doc-1"] }),
    );
    expect(new Headers(options?.headers).get("Authorization")).toBe(
      "Bearer token-123",
    );
    expect(new Headers(options?.headers).get("Content-Type")).toBe(
      "application/json",
    );
  });

  it("creates a conversation with an optional title", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({
        id: "conversation-1",
        title: "Quarterly review",
        document_scope: null,
        created_at: "2026-05-01T09:00:00Z",
        updated_at: "2026-05-01T09:00:00Z",
      }),
    );

    const conversation = await createConversation("Quarterly review");

    expect(conversation.id).toBe("conversation-1");
    expect(fetchMock.mock.calls[0][0]).toBe(`${API_BASE}/conversations`);
    expect(fetchMock.mock.calls[0][1]?.body).toBe(
      JSON.stringify({ title: "Quarterly review" }),
    );
  });

  it("lists conversations with pagination parameters", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ items: [], total: 0, page: 2, page_size: 10 }),
    );

    const result = await listConversations(2, 10);

    expect(result.page).toBe(2);
    expect(fetchMock.mock.calls[0][0]).toBe(
      `${API_BASE}/conversations?page=2&page_size=10`,
    );
  });

  it("loads conversation messages with a history limit", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ items: [], total: 0 }));

    await listConversationMessages("conversation 1", 25);

    expect(fetchMock.mock.calls[0][0]).toBe(
      `${API_BASE}/conversations/conversation%201/messages?limit=25`,
    );
  });

  it("sends a message and returns the persisted turn", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse(
        {
          conversation_id: "conversation-1",
          answer: "Revenue grew [1].",
          content: "Revenue grew [1].",
          standalone_query: "How did revenue change?",
          citations: [],
          retrieval: {},
          user_message: { id: "message-1", role: "user" },
          assistant_message: { id: "message-2", role: "assistant" },
        },
        201,
      ),
    );

    const result = await sendConversationMessage(
      "conversation-1",
      "How did revenue change?",
      ["doc-1"],
    );

    expect(result.assistant_message.id).toBe("message-2");
    expect(fetchMock.mock.calls[0][0]).toBe(
      `${API_BASE}/conversations/conversation-1/messages`,
    );
    expect(fetchMock.mock.calls[0][1]?.body).toBe(
      JSON.stringify({ content: "How did revenue change?", document_ids: ["doc-1"] }),
    );
  });

  it("updates conversation scope with PATCH", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({
        id: "conversation-1",
        title: "Quarterly review",
        document_scope: ["doc-1", "doc-2"],
        created_at: "2026-05-01T09:00:00Z",
        updated_at: "2026-05-01T09:10:00Z",
      }),
    );

    const result = await updateConversationScope("conversation-1", ["doc-1", "doc-2"]);

    expect(result.document_scope).toEqual(["doc-1", "doc-2"]);
    expect(fetchMock.mock.calls[0][0]).toBe(`${API_BASE}/conversations/conversation-1`);
    expect(fetchMock.mock.calls[0][1]?.method).toBe("PATCH");
    expect(fetchMock.mock.calls[0][1]?.body).toBe(
      JSON.stringify({ document_scope: ["doc-1", "doc-2"] }),
    );
  });

  it("clears conversation scope with PATCH null", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({
        id: "conversation-1",
        title: "Quarterly review",
        document_scope: null,
        created_at: "2026-05-01T09:00:00Z",
        updated_at: "2026-05-01T09:10:00Z",
      }),
    );

    const result = await updateConversationScope("conversation-1", null);

    expect(result.document_scope).toBeNull();
    expect(fetchMock.mock.calls[0][1]?.body).toBe(
      JSON.stringify({ document_scope: null }),
    );
  });

  it("surfaces the server detail for failed requests", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ detail: "Answer generation is temporarily unavailable." }, 503),
    );

    await expect(sendChatQuery("Question")).rejects.toMatchObject({
      name: "ChatApiError",
      status: 503,
      message: "Answer generation is temporarily unavailable.",
    });
  });

  it("maps 403 responses to a clear authorization message", async () => {
    fetchMock.mockResolvedValue(jsonResponse({}, 403));

    await expect(
      listConversationMessages("conversation-1"),
    ).rejects.toThrow("You do not have permission to access this conversation.");
  });

  it("wraps network failures in ChatApiError with status 0", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));

    const error = await sendChatQuery("Question").catch(
      (caught: unknown) => caught,
    );

    expect(error).toBeInstanceOf(ChatApiError);
    expect((error as ChatApiError).status).toBe(0);
    expect((error as ChatApiError).message).toContain(
      "Could not reach the chat service",
    );
  });
});
