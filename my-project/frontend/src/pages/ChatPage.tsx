import { useCallback, useEffect, useRef, useState } from "react";
import { ChatWindow } from "../components/chat/ChatWindow";
import { ConversationList } from "../components/chat/ConversationList";
import { ConversationScopeSelector } from "../components/chat/ConversationScopeSelector";
import {
  createConversation,
  listConversationMessages,
  listConversations,
  sendConversationMessage,
  updateConversationScope,
  type ChatMessage,
  type Conversation,
} from "../services/chat";
import { listDocuments, type DocumentRecord } from "../services/documents";

const CONVERSATION_PAGE_SIZE = 50;
const DOCUMENT_PAGE_SIZE = 100;

function messageFor(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

function deriveTitle(content: string): string {
  const cleaned = content.trim().replace(/\s+/g, " ");
  if (cleaned.length <= 80) {
    return cleaned;
  }
  return `${cleaned.slice(0, 79).trimEnd()}...`;
}

function mergeMessages(
  history: ChatMessage[],
  current: ChatMessage[],
): ChatMessage[] {
  const byId = new Map<string, ChatMessage>();
  for (const message of history) {
    byId.set(message.id, message);
  }
  for (const message of current) {
    byId.set(message.id, message);
  }
  return [...byId.values()].sort((left, right) =>
    left.created_at.localeCompare(right.created_at),
  );
}

function normalizeScope(scope: string[] | null | undefined): string[] {
  if (!Array.isArray(scope)) {
    return [];
  }
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const value of scope) {
    if (typeof value !== "string") {
      continue;
    }
    const id = value.trim();
    if (!id || seen.has(id)) {
      continue;
    }
    seen.add(id);
    ids.push(id);
  }
  return ids;
}

function sameScope(left: string[], right: string[]): boolean {
  if (left.length !== right.length) {
    return false;
  }
  return left.every((value, index) => value === right[index]);
}

export function ChatPage() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [isLoadingConversations, setIsLoadingConversations] = useState(true);
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true);
  const [isCreating, setIsCreating] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [isSavingScope, setIsSavingScope] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const [scopeError, setScopeError] = useState<string | null>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const activeIdRef = useRef<string | null>(null);

  useEffect(() => {
    activeIdRef.current = activeId;
  }, [activeId]);

  const refreshConversations = useCallback(async (): Promise<Conversation[]> => {
    setIsLoadingConversations(true);
    try {
      const result = await listConversations(1, CONVERSATION_PAGE_SIZE);
      setConversations(result.items);
      setListError(null);
      return result.items;
    } catch (error) {
      setListError(
        messageFor(error, "Could not load your conversations."),
      );
      return [];
    } finally {
      setIsLoadingConversations(false);
    }
  }, []);

  const refreshDocuments = useCallback(async (): Promise<DocumentRecord[]> => {
    setIsLoadingDocuments(true);
    try {
      const result = await listDocuments(1, DOCUMENT_PAGE_SIZE);
      setDocuments(result.items);
      setDocumentsError(null);
      return result.items;
    } catch (error) {
      setDocumentsError(
        messageFor(error, "Could not load your documents for scope selection."),
      );
      return [];
    } finally {
      setIsLoadingDocuments(false);
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const items = await refreshConversations();
      if (cancelled) {
        return;
      }
      setActiveId((current) => {
        if (current && items.some((item) => item.id === current)) {
          return current;
        }
        return items[0]?.id ?? null;
      });
    })();
    return () => {
      cancelled = true;
    };
  }, [refreshConversations]);

  useEffect(() => {
    if (!activeId) {
      setMessages([]);
      setIsLoadingMessages(false);
      return;
    }
    let cancelled = false;
    setIsLoadingMessages(true);
    setChatError(null);
    void (async () => {
      try {
        const result = await listConversationMessages(activeId);
        if (!cancelled) {
          setMessages((current) => mergeMessages(result.items, current));
        }
      } catch (error) {
        if (!cancelled) {
          setChatError(
            messageFor(error, "Could not load this conversation."),
          );
        }
      } finally {
        if (!cancelled) {
          setIsLoadingMessages(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId, reloadToken]);

  const handleCreate = async () => {
    setIsCreating(true);
    setListError(null);
    try {
      const conversation = await createConversation();
      setConversations((current) => [conversation, ...current]);
      activeIdRef.current = conversation.id;
      setActiveId(conversation.id);
      setMessages([]);
      setChatError(null);
      setScopeError(null);
    } catch (error) {
      setListError(
        messageFor(error, "Could not create a new conversation."),
      );
    } finally {
      setIsCreating(false);
    }
  };

  const handleSelect = (conversationId: string) => {
    activeIdRef.current = conversationId;
    setActiveId(conversationId);
    setMessages([]);
    setChatError(null);
    setScopeError(null);
  };

  const handleScopeChange = async (documentIds: string[]) => {
    const conversationId = activeIdRef.current;
    if (!conversationId) {
      return;
    }
    const currentConversation = conversations.find(
      (conversation) => conversation.id === conversationId,
    );
    const currentScope = normalizeScope(currentConversation?.document_scope);
    const nextScope = normalizeScope(documentIds);
    if (sameScope(currentScope, nextScope)) {
      return;
    }

    setIsSavingScope(true);
    setScopeError(null);
    try {
      const updated = await updateConversationScope(
        conversationId,
        nextScope.length > 0 ? nextScope : null,
      );
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === updated.id
            ? { ...conversation, ...updated }
            : conversation,
        ),
      );
    } catch (error) {
      setScopeError(
        messageFor(error, "Could not update the conversation scope."),
      );
    } finally {
      setIsSavingScope(false);
    }
  };

  const handleSend = async (content: string) => {
    setIsSending(true);
    setChatError(null);
    try {
      let conversationId = activeId;
      if (!conversationId) {
        const conversation = await createConversation();
        conversationId = conversation.id;
        setConversations((current) => [conversation, ...current]);
        activeIdRef.current = conversation.id;
        setActiveId(conversation.id);
        setMessages([]);
      }

      const activeScope = normalizeScope(
        conversations.find((conversation) => conversation.id === conversationId)
          ?.document_scope,
      );
      const result = await sendConversationMessage(
        conversationId,
        content,
        activeScope,
      );
      if (activeIdRef.current === conversationId) {
        setMessages((current) => [
          ...current,
          result.user_message,
          result.assistant_message,
        ]);
      }
      setConversations((current) => {
        const updated = current.map((conversation) =>
          conversation.id === result.conversation_id
            ? {
                ...conversation,
                title: conversation.title?.trim()
                  ? conversation.title
                  : deriveTitle(result.user_message.content),
                updated_at: result.assistant_message.created_at,
              }
            : conversation,
        );
        const target = updated.find(
          (conversation) => conversation.id === result.conversation_id,
        );
        if (!target) {
          return updated;
        }
        return [
          target,
          ...updated.filter(
            (conversation) => conversation.id !== result.conversation_id,
          ),
        ];
      });
    } catch (error) {
      setChatError(
        messageFor(error, "Could not send your message. Please try again."),
      );
    } finally {
      setIsSending(false);
    }
  };

  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeId,
  );
  const chatTitle =
    activeConversation?.title?.trim() || "New conversation";
  const activeScope = normalizeScope(activeConversation?.document_scope);

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-gray-900">Chat</h1>
        <p className="mt-1 text-sm text-gray-600">
          Ask questions across your approved documents. Every answer cites the
          evidence it used.
        </p>
      </header>

      <div className="grid gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
        <ConversationList
          conversations={conversations}
          activeId={activeId}
          isLoading={isLoadingConversations}
          isCreating={isCreating}
          error={listError}
          onSelect={handleSelect}
          onCreate={() => void handleCreate()}
          onRetry={() => void refreshConversations()}
        />
        <ChatWindow
          title={chatTitle}
          messages={messages}
          isLoading={isLoadingMessages}
          isSending={isSending}
          error={chatError}
          onSend={handleSend}
          onRetry={() => setReloadToken((token) => token + 1)}
          scopeControls={
            <ConversationScopeSelector
              documents={documents}
              selectedIds={activeScope}
              isLoading={isLoadingDocuments}
              isSaving={isSavingScope}
              error={scopeError ?? documentsError}
              disabled={!activeConversation}
              onChange={handleScopeChange}
            />
          }
        />
      </div>
    </div>
  );
}
