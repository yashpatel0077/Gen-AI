// src/components/Sidebar.jsx
import React from "react";

const Sidebar = ({ chatHistory }) => {
  return (
    <div className="sidebar">
      <h2>Chat History</h2>
      {chatHistory.length === 0 ? (
        <p></p>
      ) : (
        chatHistory.map((item, index) => (
          <div key={index} className="history-item">
            {item.question}
          </div>
        ))
      )}
    </div>
  );
};

export default Sidebar;
