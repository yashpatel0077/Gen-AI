import React, { useState } from "react";
import Sidebar from "./components/Sidebar";
import ChatArea from "./components/ChatArea";
import "./index.css";

const App = () => {
  const [messages, setMessages] = useState([]);
  const [chatHistory, setChatHistory] = useState([]);

  const handleSend = async (question) => {
    if (!question.trim()) return;

    // Save user message
    const userMessage = { sender: "user", text: question };
    setMessages((prev) => [...prev, userMessage]);
    setChatHistory((prev) => [...prev, question]);

    try {
      const res = await fetch("http://localhost:5000/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });

      const data = await res.json();

      // Handle split paragraphs or single string
      const botReplies = Array.isArray(data.answer)
        ? data.answer.map((text) => ({ sender: "bot", text }))
        : [{ sender: "bot", text: data.answer }];

      setMessages((prev) => [...prev, ...botReplies]);

    } catch (error) {
      setMessages((prev) => [
        ...prev,
        { sender: "bot", text: "❌ Failed to get response." },
      ]);
    }
  };

  return (
    <div className="app-container">
      <Sidebar chatHistory={chatHistory} />
      <ChatArea messages={messages} onSend={handleSend} />
    </div>
  );
};

export default App;
