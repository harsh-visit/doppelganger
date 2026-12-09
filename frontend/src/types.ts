export interface Model {
  id: string;
  name: string;
  provider: string;
  capabilities: string[];
  context_length: number;
  pricing: Record<string, number>;
  quota: Record<string, number | string>;
  configured: boolean;
}

export interface ProviderStatus {
  provider: string;
  configured: boolean;
  health: "not_checked" | "healthy" | "unhealthy";
  detail: string;
}

export interface Message {
  id: number;
  role: "user" | "assistant";
  content: string;
  model_id: string | null;
  created_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: Message[];
}

export interface ChatResponse {
  conversation_id: string;
  message: Message;
  model_id: string;
  provider: string;
  fallback_used: boolean;
}

export interface AuthenticatedUser {
  id: string;
  email: string;
  platform_role: "user" | "admin";
  tenant_id: string;
  tenant_role: "owner" | "admin" | "member";
}

export interface AuthSession {
  user: AuthenticatedUser;
  csrf_token: string;
}

export interface UserUsage {
  attempts: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  models: Array<{
    provider_id: string;
    model_id: string;
    attempts: number;
    prompt_tokens: number | null;
    completion_tokens: number | null;
    total_tokens: number | null;
  }>;
}
