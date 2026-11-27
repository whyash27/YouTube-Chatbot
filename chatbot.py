import requests
from pathlib import Path
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    YouTubeTranscriptApiException,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


# Step 1a. Indexing (Document Ingestion)
video_id = "oX7OduG1YmI"
try:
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

  #Flatten it to plain text
  transcript = " ".join(chunk.text for chunk in transcript_list)
  #print(transcript)

except TranscriptsDisabled:
  print("No transcript available for the video")
  raise SystemExit(1)
except YouTubeTranscriptApiException as e:
  print(f"Could not retrieve transcript: {e}")
  raise SystemExit(1)


# Step 1b. Indexing (Text Spliting)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
#print(f"Total chunks: {len(chunks)}")


# Step 1c.& 1d Indexing (Embedding + Storing in Vector Store)
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vector_store = FAISS.from_documents(chunks, embeddings)
#print(vector_store.index_to_docstore_id)
#print(vector_store.get_by_ids(['']))



# Step 2.Retrieval
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})
#print(retriever)

#print(retriever.invoke('What are Meta Orion Glasses'))


# Step 3.Augmentation
llm = ChatGroq(model='openai/gpt-oss-20b')

prompt = PromptTemplate(
  template="""
    You are a helpful assistant.
    Answer ONLY  from the provided transcript context.
    If the context is insufficient, just say you dont know.

    {context}
    Question: {question}
  """,
  input_variables=['context','question']
)

#question = "is the topic of AI discussed in the video? is yes then aht was discussed."
#retrieved_docs = retriever.invoke(question)
#print(retrieved_docs)

#context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
#print(context_text)

#final_prompt = prompt.invoke({"context":context_text, "question":question})



# Step 4. Generation
#answer = llm.invoke(final_prompt)
#print(answer.content)



# BUILDING A CHAIN

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text


parallel_chain = RunnableParallel({
  'context': retriever | RunnableLambda(format_docs),
  'question': RunnablePassthrough()
})

#print(parallel_chain.invoke('Who is Mark Zukerberg'))
parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser

reply = main_chain.invoke('Summarize about AI discussed in the video?')
print(reply)