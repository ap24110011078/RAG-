import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ConversationList } from "./ConversationList";
import type { Conversation } from "../../services/chat";

function makeConversation(
  overrides: Partial<Conversation> = {},
): Conversation {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    title: "Quarterly review",
    document_scope: null,
    created_at: "2026-05-01T09:00:00Z",
    updated_at: "2026-05-01T09:05:00Z",
    ...overrides,
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("ConversationList", () => {
  it("shows an empty state and creates a conversation", () => {
    const onCreate = vi.fn();
    render(
      <ConversationList
        conversations={[]}
        activeId={null}
        onCreate={onCreate}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.getByText("No conversations yet")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New conversation" }));

    expect(onCreate).toHaveBeenCalledTimes(1);
  });

  it("shows a loading state while conversations are fetched", () => {
    render(
      <ConversationList
        conversations={[]}
        activeId={null}
        isLoading
        onCreate={vi.fn()}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.getByRole("status")).toHaveTextContent(
      "Loading conversations",
    );
  });

  it("marks the active conversation and reports selection", () => {
    const onSelect = vi.fn();
    const first = makeConversation();
    const second = makeConversation({
      id: "22222222-2222-2222-2222-222222222222",
      title: null,
    });

    render(
      <ConversationList
        conversations={[first, second]}
        activeId={first.id}
        onCreate={vi.fn()}
        onSelect={onSelect}
      />,
    );

    const activeButton = screen.getByRole("button", {
      name: /Quarterly review/,
    });
    const untitledButton = screen.getByRole("button", {
      name: /Untitled conversation/,
    });

    expect(activeButton).toHaveAttribute("aria-current", "true");
    expect(untitledButton).not.toHaveAttribute("aria-current");
    expect(screen.getByText("2 conversations")).toBeInTheDocument();

    fireEvent.click(untitledButton);

    expect(onSelect).toHaveBeenCalledWith(second.id);
  });

  it("renders errors and retries loading", () => {
    const onRetry = vi.fn();
    render(
      <ConversationList
        conversations={[]}
        activeId={null}
        error="Could not load your conversations."
        onCreate={vi.fn()}
        onSelect={vi.fn()}
        onRetry={onRetry}
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent(
      "Could not load your conversations.",
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("disables creation while a conversation is being created", () => {
    render(
      <ConversationList
        conversations={[]}
        activeId={null}
        isCreating
        onCreate={vi.fn()}
        onSelect={vi.fn()}
      />,
    );

    expect(
      screen.getByRole("button", { name: /Creating/ }),
    ).toBeDisabled();
  });
});
