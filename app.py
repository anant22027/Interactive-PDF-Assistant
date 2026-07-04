"""
Chat with PDF using Gemini
===========================
A Retrieval-Augmented Generation (RAG) app that lets a user upload one or
more PDF files and ask natural-language questions about their content.

Pipeline (matches the architecture in the project PPT / Architecture doc):
  1. Input        -> User uploads multiple PDFs (Streamlit file_uploader)
  2. Extraction   -> Raw text pulled out of each PDF (PyPDF2)
  3. Chunking     -> Text split into overlapping chunks (LangChain RecursiveCharacterTextSplitter)
  4. Embeddings   -> Each chunk converted to a vector (Google Generative AI Embeddings)
  5. Vector Store -> Vectors stored in a local FAISS index for fast similarity search
  6. Query        -> User question is embedded the same way
  7. Retrieval    -> FAISS does a k-NN semantic search to find the most relevant chunks
  8. Generation   -> Relevant chunks + question are sent to Gemini (LLM) to produce the final answer
"""

import os
import streamlit as st
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# LangChain building blocks
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

# Google Gemini integrations for LangChain
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# FAISS vector store wrapper from LangChain
from langchain_community.vectorstores import FAISS

# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------

# Load variables from a local .env file (GOOGLE_API_KEY=...) into the environment
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Name of the folder where the FAISS index is persisted on disk between runs
FAISS_INDEX_DIR = "faiss_index"

# Which Gemini models to use. Kept as constants so they're easy to swap later
# if Google renames/deprecates a model version.
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"  # fast + cheap; swap for "gemini-2.5-pro" for higher quality


# ---------------------------------------------------------------------------
# 1. PDF TEXT EXTRACTION
# ---------------------------------------------------------------------------
def get_pdf_text(pdf_docs) -> str:
    """
    Takes a list of uploaded PDF file objects (from st.file_uploader) and
    returns a single concatenated string containing all the text from
    every page of every PDF.
    """
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)          # open the PDF
        for page in pdf_reader.pages:        # loop through every page
            page_text = page.extract_text()  # pull raw text out of the page
            if page_text:                    # some pages (e.g. scanned images) may return None
                text += page_text
    return text


# ---------------------------------------------------------------------------
# 2. TEXT CHUNKING
# ---------------------------------------------------------------------------
def get_text_chunks(text: str) -> list[str]:
    """
    Splits one big block of text into smaller overlapping chunks.
    Chunking matters because:
      - Embedding models work better on smaller, focused pieces of text.
      - Overlap (1000 chars) preserves context that would otherwise be cut
        off at a chunk boundary.
    Values (10000 / 1000) match the architecture spec in the PPT.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = splitter.split_text(text)
    return chunks


# ---------------------------------------------------------------------------
# 3. EMBEDDINGS + VECTOR STORE
# ---------------------------------------------------------------------------
def get_vector_store(text_chunks: list[str]) -> None:
    """
    Converts each text chunk into a numeric vector (embedding) using Google's
    embedding model, then stores all vectors in a FAISS index so we can later
    do fast similarity search over them. The index is saved to disk
    (FAISS_INDEX_DIR) so it survives between app runs / reruns.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GOOGLE_API_KEY)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(FAISS_INDEX_DIR)


# ---------------------------------------------------------------------------
# 4. THE QUESTION-ANSWERING CHAIN (RETRIEVAL + GENERATION)
# ---------------------------------------------------------------------------
def get_conversational_chain():
    """
    Builds the pieces needed to answer a question strictly from retrieved
    context: a prompt template + the Gemini chat model.

    Note: older LangChain versions had a `load_qa_chain(chain_type="stuff")`
    helper for this. LangChain 1.x removed the whole `langchain.chains`
    module, so instead we "stuff" the context into the prompt ourselves and
    call the model directly below (see `user_input`). This is simpler and
    has no dependency on legacy chain classes.
    """
    prompt_template = """
    Answer the question as detailed as possible from the provided context.
    Make sure to provide all the details. If the answer is not available
    in the provided context, just say:
    "Answer is not available in the context."
    Do NOT provide a wrong or made-up answer.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    model = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.3, google_api_key=GOOGLE_API_KEY)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return model, prompt


# ---------------------------------------------------------------------------
# 5. HANDLE A USER QUESTION END-TO-END
# ---------------------------------------------------------------------------
def user_input(user_question: str) -> str:
    """
    Given a user's typed question:
      1. Re-embed the question with the same embedding model used for the docs.
      2. Load the previously saved FAISS index from disk.
      3. Run a similarity search to find the most relevant text chunks.
      4. Feed those chunks + the question into the Gemini QA chain.
      5. Return the generated answer text.
    """
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GOOGLE_API_KEY)

    # allow_dangerous_deserialization=True is required by newer LangChain
    # versions to load a locally-saved (trusted, self-created) FAISS index.
    new_db = FAISS.load_local(FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    # Semantic search: find the chunks whose embeddings are closest to the question's embedding
    docs = new_db.similarity_search(user_question)

    # "Stuff" the retrieved chunks together into one context string, then
    # fill in the prompt template and ask Gemini to answer using only this context.
    model, prompt = get_conversational_chain()
    context_text = "\n\n".join(doc.page_content for doc in docs)
    filled_prompt = prompt.format(context=context_text, question=user_question)

    response = model.invoke(filled_prompt)

    return response.content


# ---------------------------------------------------------------------------
# 6. STREAMLIT UI  (built to match the reference screenshots)
# ---------------------------------------------------------------------------
def main():
    # Browser tab title/icon + wide layout
    st.set_page_config(page_title="Chat PDF", page_icon="💁")

    # ---- Sidebar : "Menu" -> upload + Submit & Process (left panel in screenshots) ----
    with st.sidebar:
        st.title("Menu:")
        st.write("Upload your PDF Files and Click on the Submit & Process Button")

        # Native Streamlit uploader already renders as "Drag and drop files here /
        # Limit 200MB per file / Browse files" — exactly like the screenshots.
        pdf_docs = st.file_uploader(
            "Drag and drop files here",
            accept_multiple_files=True,
            type=["pdf"],
            label_visibility="collapsed",
        )

        if st.button("Submit & Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF file first.")
            elif not GOOGLE_API_KEY:
                st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)          # step 1-2: extract text
                    text_chunks = get_text_chunks(raw_text)    # step 3: chunk text
                    get_vector_store(text_chunks)               # step 4-5: embed + store in FAISS
                st.success("Done! You can now ask questions about your PDFs.")

    # ---- Main area : title + question box + reply (matches screenshots) ----
    st.header("Chat with PDF using Gemini 💁")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        if not GOOGLE_API_KEY:
            st.error("GOOGLE_API_KEY is missing. Add it to your .env file.")
        elif not os.path.exists(FAISS_INDEX_DIR):
            st.warning("Please upload and process a PDF first (use the sidebar).")
        else:
            with st.spinner("Thinking..."):
                answer = user_input(user_question)
            st.write("Reply:", answer)


if __name__ == "__main__":
    main()