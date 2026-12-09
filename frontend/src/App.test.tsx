import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { api } from "./api";

vi.mock("./api", () => ({
  api: {
    session: vi.fn().mockResolvedValue({
      user: {
        id: "user-1",
        email: "user@example.test",
        platform_role: "user",
        tenant_id: "tenant-1",
        tenant_role: "owner",
      },
      csrf_token: "csrf-test",
    }),
    login: vi.fn(),
    register: vi.fn(),
    models: vi.fn().mockResolvedValue([]),
    providers: vi.fn().mockResolvedValue([]),
    conversations: vi.fn().mockResolvedValue([]),
    settings: vi.fn().mockResolvedValue({ preferred_model_id: null }),
    usage: vi.fn().mockResolvedValue({
      attempts: 0,
      prompt_tokens: null,
      completion_tokens: null,
      total_tokens: null,
      models: [],
    }),
  },
}));

describe("App", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("shows a neutral unavailable message when chat is unavailable", async () => {
    render(<App />);

    expect(await screen.findByText(/Chat is temporarily unavailable/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled();
  });

  it("shows sign-in after an expired session and loads the user's workspace", async () => {
    vi.mocked(api.session).mockRejectedValueOnce(new Error("Not signed in"));
    vi.mocked(api.login).mockResolvedValueOnce({
      user: {
        id: "user-1",
        email: "user@example.test",
        platform_role: "user",
        tenant_id: "tenant-1",
        tenant_role: "owner",
      },
      csrf_token: "csrf-test",
    });

    render(<App />);

    fireEvent.change(await screen.findByLabelText("Email"), {
      target: { value: "user@example.test" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "Secure-test-password-2026" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(await screen.findByText("user@example.test")).toBeInTheDocument();
    expect(api.login).toHaveBeenCalledWith(
      "user@example.test",
      "Secure-test-password-2026",
    );
    expect(api.conversations).toHaveBeenCalled();
  });
});
