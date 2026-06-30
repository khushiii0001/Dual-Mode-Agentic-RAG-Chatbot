import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EMB Global RAG Chatbot",
  description: "Dual-mode agentic RAG chatbot for documents and order data"
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
