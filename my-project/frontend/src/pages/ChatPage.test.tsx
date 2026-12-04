import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { ChatPage } from "./ChatPage";
import {
  createConversation,
  listConversationMessages,
  listConversations,
  sendConversationMessage,
  type ChatMessage,
  type Conversation,
} from "../services/chat";

vi.mock("../services/chat", () => ({
  createConversation: vi.fn(),
  listConversationMessages: vi.fn(),
  listConversations: vi.fn(),
  sendConversationMessage: vi.fn(),
}));

const mockedListConversations = vi.mocked(listConversations);
const mockedListMessages = vi.mocked(listConversationMessages);
const mockedCreateConversation = vi.mocked(createConversation);
const mockedSendMessage = vi.mocked(sendConversationMessage);

function makeConversation(
  overrides: Partial<Conversation> = {},
): Conversation {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    title: "Quarterly review",
    created_at: "2026-05-01T09:00:00Z",
    updated_at: "2026-05-01T09:05:00Z",
    ...overrides,
  };
}

function makeMessage(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: "message-1",
    conversation_id: "11111111-1111-1111-1111-111111111111",
    role: "assistant",
    content: "Revenue increased by ten percent [1].",
    standalone_query: null,
    citations: [
      {
        index: 1,
        chunk_id: "chunk-1",
        document_id: "document-1",
        filename: "annual-report.pdf",
        page_number: 4,
        section_id: null,
        heading: "Financial results",
        snippet: "Revenue increased by ten percent.",
        score: 0.9,
        sources: ["semantic"],
        metadata: {},
      },
    ],
    retrieval: { evidence_count: 1 },
    created_at: "2026-05-01T09:05:00Z",
    ...overrides,
  };
}

function listResult(items: Conversation[]) {
  return {
    items,
    total: items.length,
    page: 1,
    page_size: 50,
  };
}

beforeEach(() => {
  mockedListConversations.mockReset();
  mockedListMessages.mockReset();
  mockedCreateConversation.mockReset();
  mockedSendMessage.mockReset();

  mockedListConversations.mockResolvedValue(listResult([]));
  mockedListMessages.mockResolvedValue({ items: [], total: 0 });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ChatPage", () => {
  it("loads conversations and selects the most recent one", async () => {
    const conversation = makeConversation();
    const question = makeMessage({
      id: "user-1",
      role: "user",
      content: "What happened to revenue?",
      citations: [],
    });
    const answer = makeMessage();
    mockedListConversations.mockResolvedValue(listResult([conversation]));
    mockedListMessages.mockResolvedValue({
      items: [question, answer],
      total: 2,
    });

    render(<ChatPage />);

    expect(
      await screen.findByText("What happened to revenue?"),
    ).toBeInTheDocument();
    const conversations = screen.getByRole("complementary");
    expect(
      within(conversations).getByText("Quarterly review"),
    ).toBeInTheDocument();
    expect(mockedListMessages).toHaveBeenCalledWith(conversation.id);

    const sources = screen.getByRole("region", { name: "Sources" });
    expect(within(sources).getByText(/annual-report\.pdf/)).toBeInTheDocument();
  });

  it("switches conversations when another one is selected", async () => {
    const first = makeConversation();
    const second = makeConversation({
      id: "22222222-2222-2222-2222-222222222222",
      title: "Risk analysis",
    });
    mockedListConversations.mockResolvedValue(listResult([first, second]));
    mockedListMessages.mockImplementation(async (conversationId) => {
      if (conversationId === second.id) {
        return {
          items: [
            makeMessage({
              id: "second-answer",
              conversation_id: second.id,
              content: "Risk exposure is limited [1].",
            }),
          ],
          total: 1,
        };
      }
      return {
        items: [
          makeMessage({
            id: "first-answer",
            conversation_id: first.id,
            content: "Revenue increased [1].",
          }),
        ],
        total: 1,
      };
    });

    render(<ChatPage />);

    expect(await screen.findByText("Revenue increased [1].")).toBeInTheDocument();

    fireEvent.click(
      within(screen.getByRole("complementary")).getByRole("button", {
        name: /Risk analysis/,
      }),
    );

    expect(
      await screen.findByText("Risk exposure is limited [1]."),
    ).toBeInTheDocument();
    expect(mockedListMessages).toHaveBeenLastCalledWith(second.id);
  });

  it("creates and selects a new conversation", async () => {
    const created = makeConversation({
      id: "33333333-3333-3333-3333-333333333333",
      title: null,
    });
    mockedCreateConversation.mockResolvedValue(created);

    render(<ChatPage />);

    expect(await screen.findByText("No conversations yet")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "New conversation" }));

    await waitFor(() => {
      expect(mockedCreateConversation).toHaveBeenCalledTimes(1);
    });
    expect(
      await screen.findByRole("button", { name: /Untitled conversation/ }),
    ).toBeInTheDocument();
    expect(mockedListMessages).toHaveBeenCalledWith(created.id);
  });

  it("sends a message in the active conversation and renders the answer", async () => {
    const conversation = makeConversation();
    mockedListConversations.mockResolvedValue(listResult([conversation]));
    mockedSendMessage.mockResolvedValue({
      conversation_id: conversation.id,
      answer: "Revenue grew by ten percent [1].",
      content: "Revenue grew by ten percent [1].",
      standalone_query: "How did revenue change?",
      citations: makeMessage().citations,
      retrieval: { evidence_count: 1 },
      user_message: makeMessage({
        id: "user-2",
        role: "user",
        content: "How did revenue change?",
        citations: [],
      }),
      assistant_message: makeMessage({
        id: "assistant-2",
        content: "Revenue grew by ten percent [1].",
      }),
    });

    render(<ChatPage />);

    expect(await screen.findByText("Ask a question to get started")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "How did revenue change?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(
      await screen.findByText("Revenue grew by ten percent [1]."),
    ).toBeInTheDocument();
    expect(screen.getByText("How did revenue change?")).toBeInTheDocument();
    expect(mockedSendMessage).toHaveBeenCalledWith(
      conversation.id,
      "How did revenue change?",
    );
  });

  it("creates a conversation automatically before sending without one", async () => {
    const created = makeConversation({
      id: "44444444-4444-4444-4444-444444444444",
      title: null,
    });
    mockedCreateConversation.mockResolvedValue(created);
    mockedSendMessage.mockResolvedValue({
      conversation_id: created.id,
      answer: "The answer is grounded [1].",
      content: "The answer is grounded [1].",
      standalone_query: "What are the findings?",
      citations: [],
      retrieval: {},
      user_message: makeMessage({
        id: "user-3",
        role: "user",
        content: "What are the findings?",
        citations: [],
      }),
      assistant_message: makeMessage({
        id: "assistant-3",
        content: "The answer is grounded [1].",
      }),
    });

    render(<ChatPage />);

    expect(await screen.findByText("No conversations yet")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "What are the findings?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(
      await screen.findByText("The answer is grounded [1]."),
    ).toBeInTheDocument();
    expect(mockedCreateConversation).toHaveBeenCalledTimes(1);
    expect(mockedSendMessage).toHaveBeenCalledWith(
      created.id,
      "What are the findings?",
    );
  });

  it("renders conversation list errors and retries", async () => {
    mockedListConversations
      .mockRejectedValueOnce(new Error("Could not load conversations."))
      .mockResolvedValueOnce(listResult([makeConversation()]));

    render(<ChatPage />);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load conversations.",
    );

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(
      await screen.findByRole("button", { name: /Quarterly review/ }),
    ).toBeInTheDocument();
    expect(mockedListConversations).toHaveBeenCalledTimes(2);
  });

  it("renders message errors and message-send failures", async () => {
    const conversation = makeConversation();
    mockedListConversations.mockResolvedValue(listResult([conversation]));
    mockedListMessages.mockRejectedValue(
      new Error("Could not load this conversation."),
    );

    render(<ChatPage />);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load this conversation.",
    );

    mockedListMessages.mockResolvedValue({ items: [], total: 0 });
    mockedSendMessage.mockRejectedValue(new Error("Could not send message."));

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText("Ask a question to get started"),
    ).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "Question" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not send message.",
    );
  });
});
