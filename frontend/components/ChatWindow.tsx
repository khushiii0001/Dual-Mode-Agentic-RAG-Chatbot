"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";

type Citation = {
  source: string;
  page: number;
  score?: number;
};

type MessageMeta = {
  tool?: string;
  sql?: string;
  citations?: Citation[];
};

type Message = {
  role: "user" | "assistant";
  content: string;
  meta?: MessageMeta;
};

type StreamEvent =
  | { type: "meta"; tool: string; sql?: string; citations?: Citation[] }
  | { type: "token"; text: string }
  | { type: "done" };

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function toolLabel(tool?: string) {
  if (tool === "rag_search") return { text: "📄 RAG", classes: "bg-emerald-100 text-emerald-800 border-emerald-200" };
  if (tool === "sql_query") return { text: "🗄️ SQL", classes: "bg-blue-100 text-blue-800 border-blue-200" };
  if (tool === "both") return { text: "🔀 Both", classes: "bg-violet-100 text-violet-800 border-violet-200" };
  return { text: "Out of scope", classes: "bg-slate-100 text-slate-700 border-slate-200" };
}

function LoadingDots() {
  return (
    <span className="inline-flex gap-1 px-1">
      <span className="h-2 w-2 animate-bounce rounded-full bg-slate-400 [animation-delay:-0.2s]" />
      <span className="h-2 w-2 animate-bounce rounded-full bg-slate-400 [animation-delay:-0.1s]" />
      <span className="h-2 w-2 animate-bounce rounded-full bg-slate-400" />
    </span>
  );
}

export default function ChatWindow() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [expandedCitations, setExpandedCitations] = useState<Record<number, boolean>>({});
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendMessage(event?: FormEvent) {
    event?.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    const history = messages.map((message) => ({
      role: message.role,
      content: message.content
    }));
    const assistantIndex = messages.length + 1;

    setMessages((current) => [
      ...current,
      { role: "user", content: question },
      { role: "assistant", content: "", meta: {} }
    ]);
    setInput("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history })
      });

      if (!response.ok || !response.body) {
        throw new Error(`Request failed with status ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          const line = rawEvent.split("\n").find((entry) => entry.startsWith("data: "));
          if (!line) continue;

          const parsed = JSON.parse(line.replace(/^data:\s*/, "")) as StreamEvent;
          if (parsed.type === "meta") {
            setMessages((current) =>
              current.map((message, index) =>
                index === assistantIndex
                  ? { ...message, meta: { tool: parsed.tool, sql: parsed.sql, citations: parsed.citations || [] } }
                  : message
              )
            );
          }

          if (parsed.type === "token") {
            setMessages((current) =>
              current.map((message, index) =>
                index === assistantIndex ? { ...message, content: message.content + parsed.text } : message
              )
            );
          }

          if (parsed.type === "done") {
            setLoading(false);
          }
        }
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      setMessages((current) =>
        current.map((entry, index) =>
          index === assistantIndex
            ? { ...entry, content: `The chat service could not respond: ${message}`, meta: { tool: "none" } }
            : entry
        )
      );
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  }

  return (
    <main className="flex min-h-screen bg-[#eef2f7]">
      <aside className="hidden w-72 shrink-0 border-r border-slate-800 bg-[#111827] px-6 py-7 text-white lg:block">
        <div className="text-lg font-semibold tracking-wide">EMB Global</div>
        <div className="mt-2 text-sm leading-6 text-slate-300">Dual-mode support assistant for policies and orders.</div>
        <div className="mt-8 space-y-3 text-sm text-slate-300">
          <div className="rounded-md border border-slate-700 bg-slate-900/60 p-3">Documents via ChromaDB RAG</div>
          <div className="rounded-md border border-slate-700 bg-slate-900/60 p-3">Orders via safe SQLite SELECT</div>
          <div className="rounded-md border border-slate-700 bg-slate-900/60 p-3">Groq routes every question</div>
        </div>
      </aside>

      <section className="flex min-w-0 flex-1 flex-col">
        <header className="border-b border-slate-200 bg-white px-5 py-4 shadow-sm">
          <h1 className="text-xl font-semibold text-slate-950">Agentic RAG Chatbot</h1>
          <p className="text-sm text-slate-500">Ask about policies, product FAQs, order statuses, revenue, or mixed questions.</p>
        </header>

        <div className="flex-1 overflow-y-auto px-4 py-6">
          <div className="mx-auto flex max-w-4xl flex-col gap-4">
            {messages.length === 0 && (
              <div className="rounded-md border border-slate-200 bg-white p-6 text-slate-600 shadow-sm">
                <div className="text-base font-medium text-slate-900">Ready for EMB Global questions.</div>
                <div className="mt-2 text-sm">Try "What is the refund window?" or "How many orders are pending?"</div>
              </div>
            )}

            {messages.map((message, index) => {
              const isUser = message.role === "user";
              const badge = toolLabel(message.meta?.tool);
              const citations = message.meta?.citations || [];
              const hasSql = Boolean(message.meta?.sql);

              return (
                <div key={index} className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
                  <div
                    className={`max-w-[88%] rounded-md border px-4 py-3 shadow-sm md:max-w-[75%] ${
                      isUser
                        ? "border-blue-600 bg-blue-600 text-white"
                        : "border-slate-200 bg-white text-slate-900"
                    }`}
                  >
                    {!isUser && message.meta?.tool && (
                      <div className={`mb-2 inline-flex rounded-full border px-2.5 py-1 text-xs font-medium ${badge.classes}`}>
                        {badge.text}
                      </div>
                    )}

                    <div className="whitespace-pre-wrap text-sm leading-6">
                      {message.content || (!isUser && loading ? <LoadingDots /> : null)}
                    </div>

                    {!isUser && hasSql && (
                      <div className="mt-3 rounded-md border border-slate-200 bg-slate-950 p-3 text-xs text-slate-100">
                        <div className="mb-2 font-semibold text-slate-300">Generated SQL</div>
                        <pre className="overflow-x-auto whitespace-pre-wrap">{message.meta?.sql}</pre>
                      </div>
                    )}

                    {!isUser && citations.length > 0 && (
                      <div className="mt-3 border-t border-slate-200 pt-3">
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedCitations((current) => ({
                              ...current,
                              [index]: !current[index]
                            }))
                          }
                          className="text-xs font-semibold text-slate-600 hover:text-slate-950"
                        >
                          {expandedCitations[index] ? "Hide citations" : `Show citations (${citations.length})`}
                        </button>
                        {expandedCitations[index] && (
                          <div className="mt-2 grid gap-2">
                            {citations.map((citation, citationIndex) => (
                              <div key={`${citation.source}-${citation.page}-${citationIndex}`} className="rounded-md bg-slate-50 px-3 py-2 text-xs text-slate-600">
                                {citation.source}, page {citation.page}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={bottomRef} />
          </div>
        </div>

        <form onSubmit={sendMessage} className="border-t border-slate-200 bg-white px-4 py-4">
          <div className="mx-auto flex max-w-4xl gap-3">
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
              rows={2}
              placeholder="Ask a policy, FAQ, order, revenue, or mixed question..."
              className="min-h-[52px] flex-1 resize-none rounded-md border border-slate-300 px-3 py-3 text-sm outline-none ring-blue-500 transition focus:border-blue-500 focus:ring-2"
              disabled={loading}
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="h-[52px] rounded-md bg-slate-950 px-5 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              Send
            </button>
          </div>
        </form>
      </section>
    </main>
  );
}
