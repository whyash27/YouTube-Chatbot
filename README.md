# 🎬 YouTube Video Chatbot (RAG)

An AI-powered Retrieval-Augmented Generation (RAG) web application that allows users to paste any YouTube video link and ask questions about its content. The chatbot retrieves relevant sections directly from the video transcript and synthesizes accurate, grounded answers using Google Gemini embeddings and Groq LLMs.

---

## 🌟 Key Features

- **Flexible YouTube URL Parsing:** Automatically extracts video IDs from full URLs (`watch?v=...`), short links (`youtu.be/...`), Shorts (`/shorts/...`), embeds, or direct IDs.
- **Robust Transcript Fetching:** Uses custom session headers to bypass automated scraping restrictions and retrieve English transcripts via `youtube-transcript-api`.
- **Semantic Search with FAISS:** Chunks the video transcript with `RecursiveCharacterTextSplitter` and embeds it using Google's `gemini-embedding-2`.
- **Local Index Caching:** Persists FAISS indexes locally (`faiss_index/<video_id>`), eliminating redundant embedding API calls and transcript re-downloads on repeated sessions.
- **High-Speed Inference:** Leverages `ChatGroq` (`openai/gpt-oss-20b`) for rapid, low-latency conversational responses.
- **Interactive Streamlit UI:** Complete with video preview, progress notifications, and a multi-turn chat history interface.

---

## 🏗️ Architecture & Pipeline

```text
[ YouTube URL ]
       │
       ▼
[ Extract Video ID ] ──► [ Fetch Transcript (youtube-transcript-api) ]
                                      │
                                      ▼
                        [ Text Splitter (Chunking) ]
                                      │
                                      ▼
                 [ Embeddings (Google Gemini gemini-embedding-2) ]
                                      │
                                      ▼
                         [ FAISS Vector Store Index ]
                                      │
  [ User Question ] ──► [ Similarity Search (Top-k Chunks) ]
                                      │
                                      ▼
                           [ Prompt Augmentation ]
                                      │
                                      ▼
                           [ LLM (ChatGroq) ]
                                      │
                                      ▼
                             [ Streamed Answer ]
```

---

## 🛠️ Tech Stack

- **Frontend:** [Streamlit](https://streamlit.io/)
- **Orchestration:** [LangChain](https://www.langchain.com/) (LCEL Runnables)
- **Embeddings:** [Google Generative AI](https://ai.google.dev/) (`gemini-embedding-2`)
- **LLM Provider:** [Groq](https://groq.com/) (`ChatGroq`)
- **Vector Database:** [FAISS (CPU)](https://github.com/facebookresearch/faiss)
- **Transcript Extraction:** [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api)

---

## 📂 Project Structure

```text
YouTubeChatbot/
├── app.py               # Streamlit web application with interactive chat UI
├── chatbot.py           # Standalone Python script for terminal execution / testing
├── requirements.txt     # Python project dependencies
├── .env                 # API keys (GOOGLE_API_KEY, GROQ_API_KEY)
└── faiss_index/         # Cached vector stores organized by video ID
    └── <video_id>/
        ├── index.faiss
        └── index.pkl
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10+ (Python 3.11 recommended)
- [Google Gemini API Key](https://aistudio.google.com/)
- [Groq API Key](https://console.groq.com/)

### 2. Setup Virtual Environment

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# (Or Windows Command Prompt)
.\venv\Scripts\activate.bat

# (Or Linux / macOS)
source venv/bin/activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create or edit `.env` in the root folder:

```ini
GOOGLE_API_KEY=your_google_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

---

## 💻 Running the Application

### Option A: Interactive Streamlit Web App (Recommended)

```powershell
streamlit run app.py
```

1. Open your browser at `http://localhost:8501`.
2. Paste any YouTube video URL into the sidebar.
3. Click **Load Video & Build Knowledge Base**.
4. Chat with the video in the main chat pane.

### Option B: Standalone Python Script

```powershell
python chatbot.py
```

Executes the step-by-step pipeline for the configured `video_id` in [chatbot.py](file:///d:/YouTubeChatbot/chatbot.py) and outputs the final answer in your terminal.

---
