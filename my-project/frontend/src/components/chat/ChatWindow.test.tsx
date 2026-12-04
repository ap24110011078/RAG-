import { afterEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { ChatWindow } from "./ChatWindow";
import type { ChatMessage, Citation } from "../../services/chat";

function makeCitation(overrides: Partial<Citation> = {}): Citation {
  return {
    index: 1,
    chunk_id: "chunk-1",
    document_id: "document-1",
    filename: "annual-report.pdf",
    page_number: 4,
    section_id: null,
    heading: "Financial results",
    snippet: "Revenue increased by ten percent.",
    score: 0.9,
    sources: ["semantic", "keyword"],
    metadata: {},
    ...overrides,
  };
}

function makeMessage(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: "message-1",
    conversation_id: "conversation-1",
    role: "assistant",
    content: "Revenue increased by ten percent [1].",
    standalone_query: null,
    citations: [makeCitation()],
    retrieval: {},
    created_at: "2026-05-01T09:05:00Z",
    ...overrides,
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ChatWindow", () => {
  it("shows an empty state and disables send until text is entered", () => {
    render(<ChatWindow messages={[]} onSend={vi.fn()} />);

    expect(
      screen.getByText("Ask a question to get started"),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });

  it("submits trimmed content and clears the input", () => {
    const onSend = vi.fn();
    render(<ChatWindow messages={[]} onSend={onSend} />);

    const input = screen.getByLabelText("Ask a question");
    fireEvent.change(input, { target: { value: "  What changed?  " } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(onSend).toHaveBeenCalledWith("What changed?");
    expect(input).toHaveValue("");
  });

  it("submits on Enter without a shift key", () => {
    const onSend = vi.fn();
    render(<ChatWindow messages={[]} onSend={onSend} />);

    const input = screen.getByLabelText("Ask a question");
    fireEvent.change(input, { target: { value: "Summarise the report" } });
    fireEvent.keyDown(input, { key: "Enter" });

    expect(onSend).toHaveBeenCalledWith("Summarise the report");
  });

  it("renders user and assistant messages with citations", () => {
    render(
      <ChatWindow
        messages={[
          makeMessage({
            id: "user-1",
            role: "user",
            content: "What happened to revenue?",
            citations: [],
          }),
          makeMessage(),
        ]}
        onSend={vi.fn()}
      />,
    );

    expect(
      screen.getByText("What happened to revenue?"),
    ).toBeInTheDocument();
    expect(screen.getByText("Revenue increased by ten percent [1].")).toBeInTheDocument();

    const sources = screen.getByRole("region", { name: "Sources" });
    const source = within(sources).getByText(/annual-report\.pdf/);
    expect(source).toHaveTextContent("page 4");
    expect(source).toHaveTextContent("Financial results");
    expect(
      within(sources).getByText("Revenue increased by ten percent."),
    ).toBeInTheDocument();
    expect(
      within(sources).getByText("Document document-1"),
    ).toBeInTheDocument();
  });

  it("shows loading and sending states", () => {
    const { rerender } = render(
      <ChatWindow messages={[]} isLoading onSend={vi.fn()} />,
    );

    expect(screen.getByRole("status")).toHaveTextContent(
      "Loading conversation…",
    );

    rerender(<ChatWindow messages={[]} isSending onSend={vi.fn()} />);

    expect(screen.getByRole("status")).toHaveTextContent(
      "Searching your documents",
    );
    expect(screen.getByRole("button", { name: "Sending…" })).toBeDisabled();
  });

  it("renders errors and retries", () => {
    const onRetry = vi.fn();
    render(
      <ChatWindow
        messages={[]}
        error="Could not send your message."
        onSend={vi.fn()}
        onRetry={onRetry}
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent(
      "Could not send your message.",
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("disables input when no conversation is available", () => {
    render(<ChatWindow messages={[]} inputDisabled onSend={vi.fn()} />);

    expect(screen.getByLabelText("Ask a question")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });
});
