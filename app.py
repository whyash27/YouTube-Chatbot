import re
import requests
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    YouTubeTranscriptApiException,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

st.set_page_config(page_title="YouTube Video Chatbot", page_icon="🎬", layout="wide")

st.title("🎬 YouTube Video Chatbot")
st.caption("Ask questions and get answers strictly grounded in the video's transcript.")


def extract_video_id(url_or_id: str) -> str | None:
    """Extract 11-character YouTube video ID from various URL patterns or direct ID."""
    clean = url_or_id.strip()
    pattern = r"(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:[^\/\n\s]+\/\S+\/|(?:v|e(?:mbed)?|shorts)\/|\S*?[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, clean)
    if match:
        return match.group(1)
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", clean):
        return clean
    return None


def fetch_transcript(video_id: str) -> str:
    """Fetch transcript using custom browser headers to avoid IP blocks."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    })
    ytt_api = YouTubeTranscriptApi(http_client=session)
    transcript_list = ytt_api.fetch(video_id, languages=["en"])
    return " ".join(chunk.text for chunk in transcript_list)


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_qa_chain(video_id: str, transcript: str):
    """Build retriever and RAG chain, caching vector store on disk."""
    cache_dir = Path(__file__).resolve().parent / "faiss_index" / video_id
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

    if (cache_dir / "index.faiss").exists() and (cache_dir / "index.pkl").exists():
        vector_store = FAISS.load_local(
            str(cache_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript])
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(str(cache_dir))

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

    prompt = PromptTemplate(
        template="""You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

Context:
{context}

Question: {question}
Answer:""",
        input_variables=["context", "question"],
    )

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    parser = StrOutputParser()
    chain = parallel_chain | prompt | llm | parser
    return chain


# Sidebar: URL input and controls
with st.sidebar:
    st.header("📌 Input Video")
    yt_url = st.text_input(
        "YouTube Video URL:",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    process_btn = st.button("Load Video & Build Knowledge Base", type="primary")

    if "current_video_id" in st.session_state:
        st.divider()
        st.write(f"**Loaded Video ID:** `{st.session_state.current_video_id}`")
        st.video(f"https://www.youtube.com/watch?v={st.session_state.current_video_id}")

# Handle processing
if process_btn:
    if not yt_url.strip():
        st.error("Please enter a YouTube video URL.")
    else:
        vid = extract_video_id(yt_url)
        if not vid:
            st.error("Could not extract a valid YouTube video ID from the provided URL.")
        else:
            with st.spinner("Fetching transcript and creating embeddings..."):
                try:
                    transcript_text = fetch_transcript(vid)
                    chain = build_qa_chain(vid, transcript_text)

                    # Update session state
                    st.session_state.current_video_id = vid
                    st.session_state.chain = chain
                    st.session_state.messages = []
                    st.success("Transcript processed and vector database ready!")
                except TranscriptsDisabled:
                    st.error("Transcripts are disabled for this video.")
                except YouTubeTranscriptApiException as e:
                    st.error(f"Failed to retrieve transcript: {e}")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")

# Main Chat Interface
if "chain" in st.session_state:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if user_prompt := st.chat_input("Ask a question about this video..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chain.invoke(user_prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"Error generating answer: {e}")
else:
    st.info("👈 Enter a YouTube URL in the sidebar and click **Load Video & Build Knowledge Base** to start chatting.")
