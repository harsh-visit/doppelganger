import type {
  ChatResponse,
  Conversation,
  Model,
  ProviderStatus,
  UserUsage,
} from "./types";

const apiBase = import.meta.env.VITE_API_BASE_URL ?? "";
let csrfToken = "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  const isFormData = typeof FormData !== "undefined" && init?.body instanceof FormData;

  if (isFormData) {
    headers.delete("Content-Type");
  } else if (!headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const method = (init?.method ?? "GET").toUpperCase();
  if (
    !["GET", "HEAD", "OPTIONS"].includes(method) &&
    !path.endsWith("/auth/login") &&
    !path.endsWith("/auth/register") &&
    csrfToken
  ) {
    headers.set("X-CSRF-Token", csrfToken);
  }
  const response = await fetch(`${apiBase}${path}`, {
    ...init,
    credentials: "include",
    headers,
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

async function authRequest(path: string, body?: unknown) {
  const session = await request<import("./types").AuthSession>(path, {
    method: "POST",
    body: JSON.stringify(body ?? {}),
  });
  csrfToken = session.csrf_token;
  return session;
}

export const api = {
  session: async () => {
    const session = await request<import("./types").AuthSession>("/api/auth/session");
    csrfToken = session.csrf_token;
    return session;
  },
  register: (
    fullName: string,
    email: string,
    phoneNumber: string,
    password: string,
    acceptedTerms: boolean,
  ) =>
    authRequest("/api/auth/register", {
      full_name: fullName,
      email,
      phone_number: phoneNumber || null,
      password,
      accepted_terms: acceptedTerms,
    }),
  login: (email: string, password: string) =>
    authRequest("/api/auth/login", { email, password }),
  logout: async () => {
    await request<void>("/api/auth/logout", { method: "POST" });
    csrfToken = "";
  },
  models: () => request<Model[]>("/api/models"),
  providers: () => request<ProviderStatus[]>("/api/providers"),
  settings: () => request<{ preferred_model_id: string | null }>("/api/settings"),
  saveModelPreference: (modelId: string | null) =>
    request<{ preferred_model_id: string | null }>("/api/settings", {
      method: "PUT",
      body: JSON.stringify({ preferred_model_id: modelId }),
    }),
  usage: () => request<UserUsage>("/api/usage"),
  conversations: () => request<Conversation[]>("/api/conversations"),
  clearConversations: (excludeActiveId?: string) =>
    request<{ deleted: number }>(
      `/api/conversations${excludeActiveId ? `?exclude_conversation_id=${encodeURIComponent(excludeActiveId)}` : ""}`,
      { method: "DELETE" },
    ),
  conversation: (id: string) => request<Conversation>(`/api/conversations/${id}`),
  createConversation: () =>
    request<Conversation>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  chat: (
    message: string,
    conversationId: string,
    modelId: string | null,
    signal?: AbortSignal,
    files: File[] = [],
  ) => {
    if (files.length > 0) {
      const body = new FormData();
      body.append("message", message);
      body.append("conversation_id", conversationId);
      if (modelId) body.append("model_id", modelId);
      files.forEach((file) => body.append("files", file));

      return request<ChatResponse>("/api/chat", {
        method: "POST",
        signal,
        body,
      });
    }

    return request<ChatResponse>("/api/chat", {
      method: "POST",
      signal,
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        model_id: modelId,
      }),
    });
  },
  deleteMessagesFrom: (conversationId: string, messageId: number) =>
    request<{ deleted: number }>(
      `/api/conversations/${conversationId}/messages/${messageId}`,
      { method: "DELETE" },
    ),
  checkProvider: (provider: string) =>
    request<ProviderStatus>(`/api/providers/${encodeURIComponent(provider)}/health`, {
      method: "POST",
    }),
};
