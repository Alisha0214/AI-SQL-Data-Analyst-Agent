# 🧠 AI SQL Data Analyst Agent
**CSV → SQLite → LangChain SQL Agent → Groq LLM → Answer + SQL + Chart**

## 🚀 Quick Setup

### 1. Clone & install
```bash
git clone <your-repo-url>
cd ai_sql_agent
pip install -r requirements.txt
```

### 2. Get a free Groq API key
Go to [console.groq.com](https://console.groq.com) → Sign up → Create API Key

### 3. Run the app
```bash
streamlit run app.py
```

---

## 🏗️ System Architecture

```
User Input (CSV + Question)
        ↓
  Data Loader (Pandas)
        ↓
  SQLite Database
        ↓
  LangChain SQL Agent
        ↓
  Groq LLM (Llama 3 / Mixtral)
        ↓
  SQL Query Generation
        ↓
  Execution Engine (sqlite3)
        ↓
  Final Answer + Chart (Matplotlib)
```

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| LLM | Groq (Llama 3.1 / Mixtral) |
| Agent Framework | LangChain SQL Agent |
| Database | SQLite (in-memory temp file) |
| Data Handling | Pandas |
| Visualization | Matplotlib |

## 💡 Example Questions
- "How many rows are in the dataset?"
- "What are the top 5 products by sales?"
- "What is the average age of customers?"
- "Which region has the highest revenue?"
- "Show me the distribution of order status"

## 📁 Project Structure
```
ai_sql_agent/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## 🔑 How It Works

1. **Upload CSV** → Pandas reads it and sanitizes column names
2. **SQLite** → Data is loaded into a temp SQLite database
3. **LangChain SQL Agent** → Takes your question, figures out what SQL to write
4. **Groq LLM** → Fast inference for SQL generation (free tier available)
5. **Result** → Returns: plain English answer + the SQL query used + auto-generated chart

## 📝 Comparison with MultiPDF Chatbot

| Feature | MultiPDF Chatbot | AI SQL Agent |
|---------|-----------------|--------------|
| Input | PDF files | CSV files |
| Storage | FAISS vector store | SQLite DB |
| Query method | RAG (semantic search) | SQL (structured query) |
| Output | Text answer | Answer + SQL + Chart |
| Best for | Unstructured text | Tabular/structured data |
