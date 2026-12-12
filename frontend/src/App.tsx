import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  AlertCircle,
  ArrowUp,
  Check,
  Copy,
  FileImage,
  FileText,
  Download,
  History,
  Pencil,
  LoaderCircle,
  LogOut,
  Mic,
  MicOff,
  Paperclip,
  X,
  MessageSquare,
  Plus,
  Search,
  Sparkles,
  Trash2,
  UserRound
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "./api";
import type {
  AuthenticatedUser,
  Conversation,
  Message,
  Model,
} from "./types";

type InstallPromptEvent = Event & {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
};


function AttachmentPreview({
  file,
  onRemove,
  disabled,
}: {
  file: File;
  onRemove: () => void;
  disabled: boolean;
}) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const isImage = file.type.startsWith("image/");

  useEffect(() => {
    if (!isImage) return;

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);

    return () => URL.revokeObjectURL(url);
  }, [file, isImage]);

  const fileSize = file.size < 1024 * 1024
    ? `${Math.max(1, Math.round(file.size / 1024))} KB`
    : `${(file.size / (1024 * 1024)).toFixed(1)} MB`;

  return (
    <div className={`attachment-preview-card${isImage ? " is-image" : ""}`}>
      <div className="attachment-preview-visual">
        {isImage && previewUrl ? (
          <img src={previewUrl} alt="" />
        ) : isImage ? (
          <FileImage size={25} />
        ) : (
          <FileText size={25} />
        )}
      </div>
      <div className="attachment-preview-meta">
        <span title={file.name}>{file.name}</span>
        <small>{fileSize}</small>
      </div>
      <button
        type="button"
        className="attachment-remove-button"
        aria-label={`Remove ${file.name}`}
        title={`Remove ${file.name}`}
        disabled={disabled}
        onClick={onRemove}
      >
        <X size={14} />
      </button>
    </div>
  );
}

export default function App() {
  const [models, setModels] = useState<Model[]>([]);
  const [accountOpen, setAccountOpen] = useState(false);
  const [logoutOpen, setLogoutOpen] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversation, setActiveConversation] = useState<Conversation | null>(null);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [sendingConversationIds, setSendingConversationIds] = useState<Set<string>>(new Set());
  const [creatingConversation, setCreatingConversation] = useState(false);
  const [copiedMessageId, setCopiedMessageId] = useState<number | null>(null);
  const [attachments, setAttachments] = useState<File[]>([]);
  const [listening, setListening] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const recognitionRef = useRef<any>(null);
  const requestControllersRef = useRef<Map<string, AbortController>>(new Map());
  const pendingRequestsRef = useRef<Map<string, Promise<unknown>>>(new Map());
  const activeConversationIdRef = useRef<string | null>(null);
  const [clearingHistory, setClearingHistory] = useState(false);
  const [clearHistoryOpen, setClearHistoryOpen] = useState(false);
  const [error, setError] = useState("");
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPhone, setAuthPhone] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authAcceptedTerms, setAuthAcceptedTerms] = useState(false);
  const [legalDoc, setLegalDoc] = useState<"terms" | "privacy" | null>(null);
  const [authBusy, setAuthBusy] = useState(false);
  const [workspaceLoading, setWorkspaceLoading] = useState(false);
  const [authError, setAuthError] = useState("");
  const [installPrompt, setInstallPrompt] = useState<InstallPromptEvent | null>(null);
  const [appInstalled, setAppInstalled] = useState(false);
  const [iosInstallHelp, setIosInstallHelp] = useState(false);
  const [mobileHistoryOpen, setMobileHistoryOpen] = useState(false);
  const [mobileHistoryQuery, setMobileHistoryQuery] = useState("");
  const composerInputRef = useRef<HTMLTextAreaElement | null>(null);
  const [mobileAccountOpen, setMobileAccountOpen] = useState(false);

  const readyModels = useMemo(() => models.filter((model) => model.configured), [models]);
  const filteredMobileConversations = useMemo(() => {
    const query = mobileHistoryQuery.trim().toLocaleLowerCase();
    if (!query) return conversations;
    return conversations.filter((conversation) =>
      conversation.title.toLocaleLowerCase().includes(query),
    );
  }, [conversations, mobileHistoryQuery]);
  const sending = activeConversation
    ? sendingConversationIds.has(activeConversation.id)
    : creatingConversation;

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [modelList, conversationList] = await Promise.all([
        api.models(),
        api.conversations(),
      ]);
      setModels(modelList);
      setConversations(conversationList);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not connect to the API.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    void api.session()
      .then((session) => {
        if (!active) return;
        setUser(session.user);
        void refresh();
      })
      .catch(() => {
        if (active) setAuthReady(true);
      });
    return () => {
      active = false;
    };
  }, [refresh]);

  useEffect(() => {
    if (user) setAuthReady(true);
  }, [user]);

  async function submitAuth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAuthBusy(true);
    setAuthError("");
    try {
      const session = authMode === "login"
        ? await api.login(authEmail, authPassword)
        : await api.register(
            authName.trim(),
            authEmail,
            authPhone.trim(),
            authPassword,
            authAcceptedTerms,
          );
      setWorkspaceLoading(true);
      setUser(session.user);
      setAuthPassword("");
      await Promise.all([
        refresh(),
        new Promise<void>((resolve) => window.setTimeout(resolve, 900)),
      ]);
    } catch (reason) {
      setAuthError(reason instanceof Error ? reason.message : "Authentication failed.");
    } finally {
      setWorkspaceLoading(false);
      setAuthBusy(false);
    }
  }

  async function logout() {
    try {
      await api.logout();
      setUser(null);
      setConversations([]);
      setActiveConversation(null);
      setModels([]);
      setAccountOpen(false);
      setLogoutOpen(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not log out.");
    }
  }

  function startConversation() {
    activeConversationIdRef.current = null;
    setError("");
    setDraft("");
    setAttachments([]);
    setActiveConversation(null);
  }

  async function openConversation(id: string) {
    setError("");
    try {
      const conversation = await api.conversation(id);
      activeConversationIdRef.current = id;
      setActiveConversation(conversation);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load conversation.");
    }
  }

  async function clearHistory() {
    if (!conversations.length || clearingHistory) return;

    const activeId = activeConversation?.id;

    setClearingHistory(true);
    setError("");
    try {
      await api.clearConversations(activeId);

      setConversations((items) =>
        activeId ? items.filter((item) => item.id === activeId) : [],
      );

      // Only reset the workspace when there is no active conversation.
      // Never reset or abort an active conversation or its pending response.
      if (!activeId) {
        setActiveConversation(null);
        setDraft("");
        setAttachments([]);
      }

      setClearHistoryOpen(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not clear conversation history.");
    } finally {
      setClearingHistory(false);
    }
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const submittedDraft = draft;
    const submittedAttachments = [...attachments];
    const text = [
      submittedDraft.trim(),
      ...submittedAttachments.map((file) => `[Attached file: ${file.name}]`),
    ].filter(Boolean).join("\\n\\n");

    if (!text || sending) return;

    setError("");
    let conversation = activeConversation;

    if (!conversation) setCreatingConversation(true);

    try {
      if (!conversation) {
        conversation = await api.createConversation();
        activeConversationIdRef.current = conversation.id;
        setActiveConversation(conversation);
        setConversations((items) => [conversation!, ...items]);
      }

      const conversationId = conversation.id;
      const controller = new AbortController();

      requestControllersRef.current.set(conversationId, controller);
      setSendingConversationIds((current) => new Set(current).add(conversationId));

      const optimistic: Message = {
        id: Date.now(),
        role: "user",
        content: text,
        model_id: null,
        created_at: new Date().toISOString(),
      };

      setActiveConversation((current) =>
        current?.id === conversationId
          ? { ...current, messages: [...current.messages, optimistic] }
          : current,
      );

      const request = api.chat(
        text,
        conversationId,
        null,
        controller.signal,
        submittedAttachments,
      );
      pendingRequestsRef.current.set(conversationId, request);

      const response = await request;
      const updated = await api.conversation(response.conversation_id);

      setActiveConversation((current) =>
        current?.id === updated.id ? updated : current,
      );

      setConversations((items) =>
        items.map((item) =>
          item.id === updated.id
            ? { ...item, title: updated.title, updated_at: updated.updated_at }
            : item,
        ),
      );

      // Clear only the composer belonging to the conversation that sent this request.
      if (activeConversationIdRef.current === conversationId) {
        setDraft((current) => current === submittedDraft ? "" : current);
        setAttachments((current) =>
          current.length === submittedAttachments.length &&
          current.every((file, index) => file === submittedAttachments[index])
            ? []
            : current,
        );

      }
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) {
        if (
          !conversation ||
          activeConversationIdRef.current === conversation.id
        ) {
          setError(reason instanceof Error ? reason.message : "Message could not be sent.");
        }

        if (conversation) {
          try {
            const updated = await api.conversation(conversation.id);
            setActiveConversation((current) =>
              current?.id === updated.id ? updated : current,
            );
          } catch {
            // Preserve the currently displayed conversation if refresh fails.
          }
        }
      }
    } finally {
      if (conversation) {
        const conversationId = conversation.id;
        requestControllersRef.current.delete(conversationId);
        pendingRequestsRef.current.delete(conversationId);
        setSendingConversationIds((current) => {
          const next = new Set(current);
          next.delete(conversationId);
          return next;
        });
      }
      setCreatingConversation(false);
    }
  }

  async function copyMessage(message: Message) {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedMessageId(message.id);
      window.setTimeout(() => {
        setCopiedMessageId((current) => current === message.id ? null : current);
      }, 1600);
    } catch {
      setError("Could not copy this message. Check clipboard permissions.");
    }
  }

  async function editMessage(message: Message) {
    if (message.role !== "user" || !activeConversation) return;

    const conversationId = activeConversation.id;
    const wasSending = sendingConversationIds.has(conversationId);

    if (wasSending) {
      requestControllersRef.current.get(conversationId)?.abort();
      try {
        await pendingRequestsRef.current.get(conversationId);
      } catch {
        // The cancelled request is expected to reject.
      }
    }

    try {
      const current = await api.conversation(conversationId);
      let targetMessageId = message.id;

      if (wasSending) {
        const persistedTarget = [...current.messages].reverse().find(
          (item) => item.role === "user" && item.content === message.content,
        );
        if (!persistedTarget) {
          throw new Error("The message could not be found in saved history.");
        }
        targetMessageId = persistedTarget.id;
      }

      await api.deleteMessagesFrom(conversationId, targetMessageId);
      const updated = await api.conversation(conversationId);
      setActiveConversation(updated);
      setConversations((items) =>
        items.map((item) =>
          item.id === updated.id
            ? { ...item, title: updated.title, updated_at: updated.updated_at }
            : item,
        ),
      );
      setDraft(message.content);
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not edit this message.");
    }
  }

  const messages = activeConversation?.messages ?? [];
  const isIosDevice =
    /iphone|ipad|ipod/i.test(navigator.userAgent) &&
    (navigator as Navigator & { standalone?: boolean }).standalone !== true;
  const showInstallButton = !appInstalled && (Boolean(installPrompt) || isIosDevice);

  async function handleInstallApp() {
    if (!installPrompt) {
      setIosInstallHelp(true);
      return;
    }

    try {
      await installPrompt.prompt();
      await installPrompt.userChoice;
    } finally {
      setInstallPrompt(null);
    }
  }

  function toggleVoiceInput() {
    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
      return;
    }

    const browserWindow = window as typeof window & {
      SpeechRecognition?: new () => any;
      webkitSpeechRecognition?: new () => any;
    };
    const Recognition = browserWindow.SpeechRecognition ?? browserWindow.webkitSpeechRecognition;

    if (!Recognition) {
      setError("Voice input is not supported. Try Chrome or Edge.");
      return;
    }

    try {
      const recognition = new Recognition();
      recognition.lang = navigator.language || "en-IN";
      recognition.interimResults = false;
      recognition.onresult = (event: any) => {
        const transcript = event.results?.[0]?.[0]?.transcript?.trim();
        if (transcript) setDraft((current) => [current.trim(), transcript].filter(Boolean).join(" "));
      };
      recognition.onerror = () => {
        setError("Microphone access failed. Check browser permissions.");
        setListening(false);
      };
      recognition.onend = () => setListening(false);
      recognitionRef.current = recognition;
      recognition.start();
      setListening(true);
      setError("");
    } catch {
      setError("Could not start voice input. Check microphone permissions.");
      setListening(false);
    }
  }

  useEffect(() => {
    const standalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      (navigator as Navigator & { standalone?: boolean }).standalone === true;

    setAppInstalled(standalone);

    const beforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as InstallPromptEvent);
    };
    const installed = () => {
      setAppInstalled(true);
      setInstallPrompt(null);
    };

    window.addEventListener("beforeinstallprompt", beforeInstallPrompt);
    window.addEventListener("appinstalled", installed);

    return () => {
      window.removeEventListener("beforeinstallprompt", beforeInstallPrompt);
      window.removeEventListener("appinstalled", installed);
    };
  }, []);

  useEffect(() => {
    const list = document.querySelector(".message-list");
    if (list) list.scrollTo({ top: list.scrollHeight, behavior: "smooth" });
  }, [messages.length, sending, activeConversation?.id]);

  useEffect(() => {
    const viewport = window.visualViewport;
    if (!viewport) return;
    const updateViewport = () => {
      document.documentElement.style.setProperty(
        "--mobile-viewport-height", `${viewport.height}px`,
      );
      document.documentElement.style.setProperty(
        "--mobile-viewport-offset", `${viewport.offsetTop}px`,
      );
    };
    updateViewport();
    viewport.addEventListener("resize", updateViewport);
    viewport.addEventListener("scroll", updateViewport);
    return () => {
      viewport.removeEventListener("resize", updateViewport);
      viewport.removeEventListener("scroll", updateViewport);
      document.documentElement.style.removeProperty("--mobile-viewport-height");
      document.documentElement.style.removeProperty("--mobile-viewport-offset");
    };
  }, []);

  useEffect(() => {
    const textarea = composerInputRef.current;
    if (!textarea) return;
    textarea.style.height = "0px";
    const nextHeight = Math.min(textarea.scrollHeight, 156);
    textarea.style.height = `${Math.max(44, nextHeight)}px`;
    textarea.style.overflowY = textarea.scrollHeight > 156 ? "auto" : "hidden";
  }, [draft]);

  if (!authReady) {
    return (
      <main className="auth-shell" aria-busy="true">
        <div className="auth-card"><LoaderCircle className="spin" size={18} /> Checking session…</div>
      </main>
    );
  }

  if (user && workspaceLoading) {
    return (
      <main className="workspace-transition" aria-busy="true" aria-live="polite">
        <section className="workspace-transition-card">
          <div className="workspace-transition-brand">
            <div className="brand-mark"><MessageSquare size={19} /></div>
            <span>Doppelgänger</span>
          </div>
          <div className="workspace-transition-spinner">
            <LoaderCircle className="spin" size={30} />
          </div>
          <h1>Preparing your workspace</h1>
          <p>Loading your conversations and getting everything ready.</p>
          <div className="workspace-transition-track" aria-hidden="true">
            <span />
          </div>
        </section>
      </main>
    );
  }

  if (!user) {
    return (
      <main className="auth-shell">
        <form className="auth-card" onSubmit={(event) => void submitAuth(event)}>
          <div className="brand-mark"><Sparkles size={17} /></div>
          <h1>{authMode === "login" ? "Welcome back" : "Create your account"}</h1>
          <p>Sign in to your private Doppelgänger workspace.</p>
          {authError && <div className="error-banner" role="alert">{authError}</div>}
          {authMode === "register" && (
            <>
              <label>
                Full name
                <input
                  type="text"
                  autoComplete="name"
                  value={authName}
                  onChange={(event) => setAuthName(event.target.value)}
                  maxLength={100}
                  required
                />
              </label>
              <label>
                Phone number <span className="optional-field">Optional</span>
                <input
                  type="tel"
                  autoComplete="tel"
                  value={authPhone}
                  onChange={(event) => setAuthPhone(event.target.value)}
                  maxLength={30}
                />
              </label>
            </>
          )}
          <label>
            Email
            <input
              type="email"
              autoComplete="email"
              value={authEmail}
              onChange={(event) => setAuthEmail(event.target.value)}
              required
            />
          </label>
          <label>
            Password
            <input
              type="password"
              autoComplete={authMode === "login" ? "current-password" : "new-password"}
              minLength={authMode === "register" ? 12 : 1}
              value={authPassword}
              onChange={(event) => setAuthPassword(event.target.value)}
              required
            />
          </label>
          {authMode === "register" && (
            <div className="legal-acceptance">
              <input
                id="accept-legal"
                type="checkbox"
                checked={authAcceptedTerms}
                onChange={(event) => setAuthAcceptedTerms(event.target.checked)}
                required
              />
              <label htmlFor="accept-legal">
                I agree to the{" "}
                <button type="button" onClick={() => setLegalDoc("terms")}>
                  Terms of Service
                </button>{" "}
                and{" "}
                <button type="button" onClick={() => setLegalDoc("privacy")}>
                  Privacy Policy
                </button>.
              </label>
            </div>
          )}
          <button
            className="welcome-action"
            type="submit"
            disabled={authBusy || (authMode === "register" && !authAcceptedTerms)}
          >
            {authBusy ? "Please wait…" : authMode === "login" ? "Sign in" : "Create account"}
          </button>
          <button
            className="auth-mode-toggle"
            type="button"
            onClick={() => {
              setAuthError("");
              setAuthAcceptedTerms(false);
              setLegalDoc(null);
              setAuthMode((mode) => mode === "login" ? "register" : "login");
            }}
          >
            {authMode === "login" ? "New here? Create an account" : "Already have an account? Sign in"}
          </button>
        </form>
        {legalDoc && (
          <div className="legal-backdrop" role="presentation" onMouseDown={(event) => {
            if (event.target === event.currentTarget) setLegalDoc(null);
          }}>
            <section className="legal-dialog" role="dialog" aria-modal="true"
              aria-labelledby="legal-heading">
              <button className="legal-close" type="button" onClick={() => setLegalDoc(null)}>
                Close
              </button>
              <h2 id="legal-heading">
                {legalDoc === "terms" ? "Terms of Service" : "Privacy Policy"}
              </h2>
              <div className="legal-copy">
                {legalDoc === "terms" ? (
                  <>
                    <p><strong>Effective date: December 6, 2026 · Version 1.0</strong></p>
                    <h3>1. Agreement</h3>
                    <p>These Terms govern your use of Doppelgänger. By creating an account, you agree to them. If you do not agree, do not use the service.</p>
                    <h3>2. The service</h3>
                    <p>Doppelgänger is an AI orchestration interface that can route requests to configured language-model and other AI providers. Available models, features, limits and routing behavior may change.</p>
                    <h3>3. Your account</h3>
                    <p>Provide accurate registration information, keep your credentials secure and promptly notify the service operator if you believe your account has been compromised. You are responsible for activity performed through your account.</p>
                    <h3>4. Your content</h3>
                    <p>You retain your rights to content you submit. You authorize Doppelgänger to process that content as necessary to operate the service, route requests, provide responses, maintain security and troubleshoot the platform.</p>
                    <h3>5. Third-party AI providers</h3>
                    <p>When a request is routed to an external provider, relevant prompts, conversation context and associated request data may be transmitted to that provider. The provider's own terms, privacy practices, retention rules and model-training policies may apply. Do not submit information you are not authorized to share.</p>
                    <h3>6. AI output</h3>
                    <p>AI output may be inaccurate, incomplete, outdated, biased or unsuitable for your purpose. You are responsible for reviewing outputs before relying on or distributing them. Do not treat outputs as professional legal, medical, financial or other regulated advice.</p>
                    <h3>7. Acceptable use</h3>
                    <p>Do not use the service to break laws, violate others' rights, compromise systems, distribute malware, bypass provider safeguards, or interfere with the service or its users. You must comply with applicable third-party provider policies.</p>
                    <h3>8. Availability and changes</h3>
                    <p>The service is provided on an evolving basis. Features and provider availability are not guaranteed. We may modify, suspend or discontinue features and may restrict accounts involved in abuse or security risks.</p>
                    <h3>9. Disclaimer and liability</h3>
                    <p>To the extent permitted by applicable law, the service is provided without warranties of uninterrupted availability, accuracy or fitness for a particular purpose. Nothing in these Terms excludes liability that cannot legally be excluded.</p>
                    <h3>10. Changes and contact</h3>
                    <p>We may update these Terms and revise the version and effective date when we do. Material changes should be communicated through the service. The service operator's legal name, contact address and governing-law details must be published before public launch.</p>
                  </>
                ) : (
                  <>
                    <p><strong>Effective date: December 6, 2026 · Version 1.0</strong></p>
                    <h3>1. Information collected</h3>
                    <p>Account information may include your name, email address, optional phone number and securely hashed password. The service may also process prompts, conversation history, selected or automatically routed model information, usage records, error reports and technical logs.</p>
                    <h3>2. How information is used</h3>
                    <p>Information is used to create and secure accounts, provide conversations, route AI requests, display usage, troubleshoot errors, prevent abuse and maintain the platform.</p>
                    <h3>3. Third-party AI processing</h3>
                    <p>Your prompt and relevant conversation context may be sent to the external AI provider selected by the router. Those providers process data under their own policies and contractual terms. Their retention and training practices can differ. Review the applicable provider policy before sending sensitive information.</p>
                    <h3>4. Storage and retention</h3>
                    <p>Account records and conversation history may be stored by the Doppelgänger operator for service functionality. Retention depends on deployment configuration and applicable provider behavior. Deleting conversation history in the interface does not necessarily delete data already transmitted to a third-party provider or records retained for security, backups or legal compliance.</p>
                    <h3>5. Sharing</h3>
                    <p>We do not sell personal information to advertisers. Information may be processed by infrastructure and AI providers that support the service, or disclosed where required by law or necessary to protect the service and its users.</p>
                    <h3>6. Security</h3>
                    <p>Reasonable technical and organizational safeguards should be used to protect stored information. No internet transmission or storage system can be guaranteed completely secure.</p>
                    <h3>7. Your choices</h3>
                    <p>You may stop using the service and request account-related assistance from the operator. Available deletion controls may remove data from the application database, but cannot guarantee deletion from third-party providers or backups.</p>
                    <h3>8. Children</h3>
                    <p>The service is not intended for children who are not legally permitted to use it under applicable law.</p>
                    <h3>9. Policy changes and contact</h3>
                    <p>This policy may be updated as the service changes. The operator's legal identity, privacy contact and applicable jurisdiction must be published before public launch.</p>
                  </>
                )}
              </div>
            </section>
          </div>
        )}
      </main>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Sparkles size={17} /></div>
          <span>Doppelgänger</span>
        </div>
        <button className="new-chat-button" onClick={() => void startConversation()}>
          <Plus size={17} /> New conversation <span className="shortcut">⌘ K</span>
        </button>
        <button
          className="clear-history-button"
          onClick={() => setClearHistoryOpen(true)}
          disabled={!conversations.length || clearingHistory}
          title="Delete all conversations except the one currently open"
        >
          <Trash2 size={15} />
          <span>Clear history</span>
        </button>
        <div className="sidebar-label">YOUR CONVERSATIONS</div>
        <nav className="conversation-list" aria-label="Conversations">
          {conversations.map((conversation) => (
            <button
              className={`conversation-link ${activeConversation?.id === conversation.id ? "active" : ""}`}
              key={conversation.id}
              onClick={() => void openConversation(conversation.id)}
            >
              <MessageSquare size={15} />
              <span title={conversation.title}>{conversation.title}</span>
            </button>
          ))}
          {!conversations.length && !loading && (
            <div className="sidebar-empty">Your conversations will appear here.</div>
          )}
        </nav>
        <div className="sidebar-bottom">
          <div className="account-menu-wrap">
            <button
              className="account-menu-trigger"
              type="button"
              aria-expanded={accountOpen}
              onClick={() => setAccountOpen((open) => !open)}
            >
              <span className="account-avatar">{user.email.slice(0, 1).toUpperCase()}</span>
              <span className="account-identity">
                <strong>{user.email.split("@")[0]}</strong>
                <small>{user.email}</small>
              </span>
              <UserRound size={16} />
            </button>
            {accountOpen && (
              <div className="account-menu">
                <div className="account-menu-email">{user.email}</div>
                <button type="button" onClick={() => {
                  setAccountOpen(false);
                  setLogoutOpen(true);
                }}>
                  <LogOut size={15} /> Log out
                </button>
              </div>
            )}
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-context">Your AI workspace</div>
          <div className="topbar-right">
            {showInstallButton && (
              <button
                className="install-app-button"
                type="button"
                onClick={() => void handleInstallApp()}
              >
                <Download size={14} />
                <span>Install app</span>
              </button>
            )}
            {activeConversation && (
              <button className="share-conversation-button" type="button" disabled title="Sharing is not available yet">
                Share
              </button>
            )}
          </div>
        </header>

        {error && (
          <div className="error-banner" role="alert">
            <AlertCircle size={16} /><span>{error}</span><button onClick={() => setError("")}>Dismiss</button>
          </div>
        )}

        <section className="conversation-view">
          {!activeConversation && !messages.length ? (
            <div className="welcome">
              <div className="welcome-icon"><Sparkles size={22} /></div>
              <div className="eyebrow"><span className="live-pulse" /> YOUR AI WORKSPACE</div>
              <h1>Beyond one model.<br /><span>Built for every task.</span></h1>
              <p>
                One AI workspace for coding, research, writing and problem-solving.
                It chooses an appropriate AI model for each task automatically.
              </p>

              {loading && (
                <div className="loading-state" role="status">
                  <LoaderCircle className="spin" size={14} /> Loading models and conversations...
                </div>
              )}
              {!loading && !readyModels.length && (
                <div className="configure-hint">
                  <AlertCircle size={15} />
                  <span>Chat is temporarily unavailable. Please try again later.</span>
                </div>
              )}
            </div>
          ) : (
            <div className="message-list" aria-live="polite">
              {messages.map((message) => (
                <article className={`message ${message.role}`} key={message.id}>
                  <div className="message-content">
                    <div className="message-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
                    </div>
                    <div className="message-actions">
                      <button
                        className="message-action"
                        type="button"
                        onClick={() => void copyMessage(message)}
                        aria-label="Copy message"
                        title="Copy message"
                      >
                        {copiedMessageId === message.id ? <Check size={13} /> : <Copy size={13} />}
                        {copiedMessageId === message.id ? "Copied" : "Copy"}
                      </button>
                      {message.role === "user" && (
                        <button
                          className="message-action"
                          type="button"
                          onClick={() => void editMessage(message)}
                          aria-label="Edit and resend message"
                          title="Edit and resend"
                        >
                          <Pencil size={13} /> Edit
                        </button>
                      )}
                    </div>
                  </div>
                </article>
              ))}
              {sending && (
                <div className="message assistant">
                  <div className="message-content">
                    <div className="message-body">
                      <div className="thinking"><span /><span /><span /></div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <div className="composer-wrap">
    <form className="composer" onSubmit={(event) => void sendMessage(event)}>
      <input
        ref={fileInputRef}
        type="file"
        hidden
        multiple
        accept=".pdf,.docx,.txt,.md,.csv,.png,.jpg,.jpeg,.webp"
        onChange={(event) => {
          const selectedFiles = Array.from(event.currentTarget.files ?? []);
          event.currentTarget.value = "";

          const allowedPattern = /\.(pdf|docx|txt|md|csv|png|jpe?g|webp)$/i;
          const allowed = selectedFiles.filter((file) => allowedPattern.test(file.name));
          const valid = allowed.filter((file) => file.size > 0 && file.size <= 10 * 1024 * 1024);

          if (valid.length !== selectedFiles.length) {
            setError("Supported files: PDF, DOCX, TXT, MD, CSV, PNG, JPG and WEBP. Each file must be under 10 MB.");
          } else {
            setError("");
          }

          const remaining = Math.max(0, 5 - attachments.length);
          const selected = valid.slice(0, remaining);
          const combinedSize = [...attachments, ...selected].reduce(
            (total, file) => total + file.size,
            0,
          );

          if (selected.length < valid.length) {
            setError("You can attach a maximum of 5 files.");
          } else if (combinedSize > 25 * 1024 * 1024) {
            setError("The combined attachment size cannot exceed 25 MB.");
            return;
          }

          setAttachments((current) => [...current, ...selected].slice(0, 5));
        }}
      />

      {attachments.length > 0 && (
        <div className="attachment-preview-list">
          {attachments.map((file, index) => (
            <AttachmentPreview
              key={`${file.name}-${file.lastModified}-${index}`}
              file={file}
              disabled={sending}
              onRemove={() =>
                setAttachments((current) => current.filter((_, i) => i !== index))
              }
            />
          ))}
        </div>
      )}

      <div className="composer-main-row">
        <button
          className="composer-tool-button"
          type="button"
          aria-label="Attach files"
          onClick={() => fileInputRef.current?.click()}
          disabled={sending || attachments.length >= 5}
        >
          <Paperclip size={18} />
        </button>

        <textarea
          ref={composerInputRef}
          aria-label="Message"
          placeholder={readyModels.length ? "Message Doppelgänger..." : "Chat is temporarily unavailable..."}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }
          }}
          rows={1}
          disabled={!readyModels.length || sending}
        />

        <button
          className={`composer-tool-button voice-button${listening ? " is-listening" : ""}`}
          type="button"
          aria-label={listening ? "Stop voice input" : "Start voice input"}
          onClick={toggleVoiceInput}
          disabled={!readyModels.length || sending}
        >
          {listening ? <MicOff size={18} /> : <Mic size={18} />}
        </button>

        <button
          className="send-button"
          aria-label="Send message"
          type="submit"
          disabled={(!draft.trim() && attachments.length === 0) || !readyModels.length || sending}
        >
          {sending ? <LoaderCircle className="spin" size={16} /> : <ArrowUp size={17} />}
        </button>
      </div>
    </form>
    <div className="composer-caption">
      <AlertCircle size={13} />
      <span>
        Doppelgänger is an AI assistant and can make mistakes.
        Verify important information before relying on it.
      </span>
    </div>
  </div>
      </main>

      <nav className="mobile-bottom-nav" aria-label="Mobile navigation">
        <button
          type="button"
          className="mobile-nav-item mobile-nav-primary"
          onClick={() => {
            startConversation();
            setMobileHistoryOpen(false);
            setMobileAccountOpen(false);
          }}
        >
          <Plus size={19} />
          <span>New chat</span>
        </button>
        <button
          type="button"
          className="mobile-nav-item"
          aria-expanded={mobileHistoryOpen}
          onClick={() => {
            setMobileHistoryOpen(true);
            setMobileAccountOpen(false);
          }}
        >
          <History size={19} />
          <span>History</span>
        </button>
        <button
          type="button"
          className="mobile-nav-item"
          aria-expanded={mobileAccountOpen}
          onClick={() => {
            setMobileAccountOpen(true);
            setMobileHistoryOpen(false);
          }}
        >
          <UserRound size={19} />
          <span>Account</span>
        </button>
      </nav>

      {mobileHistoryOpen && (
        <div
          className="mobile-sheet-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setMobileHistoryOpen(false);
          }}
        >
          <section className="mobile-sheet" role="dialog" aria-modal="true" aria-label="Conversation history">
            <div className="mobile-sheet-heading">
              <div>
                <strong>Conversation history</strong>
                <span>{conversations.length} conversations</span>
              </div>
              <button type="button" aria-label="Close history" onClick={() => setMobileHistoryOpen(false)}>
                <X size={19} />
              </button>
            </div>
            <button
              type="button"
              className="mobile-sheet-new-chat"
              onClick={() => {
                startConversation();
                setMobileHistoryOpen(false);
              }}
            >
              <Plus size={17} /> New conversation
            </button>
            <label className="mobile-history-search">
              <Search size={17} aria-hidden="true" />
              <input
                type="search"
                aria-label="Search conversations"
                placeholder="Search conversations..."
                value={mobileHistoryQuery}
                onChange={(event) => setMobileHistoryQuery(event.target.value)}
              />
              {mobileHistoryQuery && (
                <button
                  type="button"
                  aria-label="Clear conversation search"
                  onClick={() => setMobileHistoryQuery("")}
                >
                  <X size={16} />
                </button>
              )}
            </label>
            <div className="mobile-sheet-list">
              {filteredMobileConversations.map((conversation) => (
                <button
                  type="button"
                  key={conversation.id}
                  className={`mobile-sheet-conversation${activeConversation?.id === conversation.id ? " active" : ""}`}
                  onClick={() => {
                    setMobileHistoryOpen(false);
                    void openConversation(conversation.id);
                  }}
                >
                  <MessageSquare size={17} />
                  <span>{conversation.title}</span>
                </button>
              ))}
              {!conversations.length && (
                <p className="mobile-sheet-empty">Your conversations will appear here.</p>
              )}
              {conversations.length > 0 && !filteredMobileConversations.length && (
                <p className="mobile-sheet-empty">No conversations match your search.</p>
              )}
            </div>
            <button
              type="button"
              className="mobile-sheet-clear"
              disabled={!conversations.length || clearingHistory}
              onClick={() => {
                setMobileHistoryOpen(false);
                setClearHistoryOpen(true);
              }}
            >
              <Trash2 size={15} /> Clear conversation history
            </button>
          </section>
        </div>
      )}

      {mobileAccountOpen && (
        <div
          className="mobile-sheet-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setMobileAccountOpen(false);
          }}
        >
          <section className="mobile-sheet mobile-account-sheet" role="dialog" aria-modal="true" aria-label="Account">
            <div className="mobile-sheet-heading">
              <div>
                <strong>Your account</strong>
                <span>Signed in to Doppelgänger</span>
              </div>
              <button type="button" aria-label="Close account" onClick={() => setMobileAccountOpen(false)}>
                <X size={19} />
              </button>
            </div>
            <div className="mobile-account-identity">
              <span className="account-avatar">{user.email.slice(0, 1).toUpperCase()}</span>
              <div>
                <strong>{user.email.split("@")[0]}</strong>
                <span>{user.email}</span>
              </div>
            </div>
            <button
              type="button"
              className="mobile-account-logout"
              onClick={() => {
                setMobileAccountOpen(false);
                setLogoutOpen(true);
              }}
            >
              <LogOut size={17} /> Log out
            </button>
          </section>
        </div>
      )}

      {iosInstallHelp && (
        <div className="mobile-sheet-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setIosInstallHelp(false);
        }}>
          <section className="mobile-sheet install-help-sheet" role="dialog" aria-modal="true" aria-label="Install Doppelgänger">
            <div className="mobile-sheet-heading">
              <div>
                <strong>Install Doppelgänger</strong>
                <span>Add the app to your iPhone Home Screen</span>
              </div>
              <button type="button" aria-label="Close install instructions" onClick={() => setIosInstallHelp(false)}>
                <X size={19} />
              </button>
            </div>
            <ol>
              <li>Open this page in Safari.</li>
              <li>Tap the Share button in Safari.</li>
              <li>Choose <strong>Add to Home Screen</strong>.</li>
              <li>Tap <strong>Add</strong> to finish.</li>
            </ol>
            <p>Installation is available when Doppelgänger is served over HTTPS.</p>
          </section>
        </div>
      )}

      {logoutOpen && (
        <div className="dialog-backdrop">
          <section className="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="logout-title">
            <div className="confirm-dialog-icon"><LogOut size={20} /></div>
            <h2 id="logout-title">Log out?</h2>
            <p>You will need to sign in again to access your conversations.</p>
            <div className="confirm-dialog-actions">
              <button className="confirm-cancel" type="button" onClick={() => setLogoutOpen(false)}>
                Cancel
              </button>
              <button className="confirm-delete" type="button" onClick={() => void logout()}>
                <LogOut size={15} /> Log out
              </button>
            </div>
          </section>
        </div>
      )}

      {clearHistoryOpen && (
        <div
          className="dialog-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !clearingHistory) {
              setClearHistoryOpen(false);
            }
          }}
        >
          <section
            className="confirm-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="clear-history-title"
            aria-describedby="clear-history-description"
          >
            <div className="confirm-dialog-icon">
              <Trash2 size={20} />
            </div>
            <h2 id="clear-history-title">Clear conversation history?</h2>
            <p id="clear-history-description">
              This will permanently delete all {conversations.length} conversations
              and their messages. Your account, settings, and provider configuration
              will remain unchanged.
            </p>
            <div className="confirm-dialog-actions">
              <button
                className="confirm-cancel"
                type="button"
                disabled={clearingHistory}
                onClick={() => setClearHistoryOpen(false)}
              >
                Cancel
              </button>
              <button
                className="confirm-delete"
                type="button"
                disabled={clearingHistory}
                onClick={() => void clearHistory()}
              >
                {clearingHistory ? (
                  <><LoaderCircle className="spin" size={15} /> Deleting...</>
                ) : (
                  <><Trash2 size={15} /> Delete all</>
                )}
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
