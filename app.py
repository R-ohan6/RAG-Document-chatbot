import streamlit as st
import tempfile
import os

from document_process import load_pdf, split_documents
from vector import create_vector_store, save_vector_store, load_vector_store
from rag_pipeline import create_rag_chain


# Page Configuration
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="centered"
)

st.title(" Chat with Your Documents")
st.write("Upload a PDF and ask questions based on its content.")


# Initialize Session State
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Load Existing FAISS Database
if st.session_state.rag_chain is None and os.path.isdir("vector_db"):
    try:
        vector_store = load_vector_store()
        st.session_state.rag_chain = create_rag_chain(vector_store)

    except Exception as e:
        st.warning(f"Could not load existing database: {e}")


# PDF Upload
st.subheader("Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


# Process PDF
if st.button("Process PDF", use_container_width=True):

    if uploaded_file is None:
        st.warning("Please upload a PDF first.")

    else:
        temp_path = None

        try:
            with st.spinner("Processing your document..."):

                # Save PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Load PDF
                documents = load_pdf(temp_path)

                if not documents:
                    raise ValueError("No text found in the PDF.")

                # Split documents
                chunks = split_documents(documents)

                if not chunks:
                    raise ValueError("No document chunks created.")

                # Create FAISS vector database
                vector_store = create_vector_store(chunks)

                # Save FAISS database
                save_vector_store(vector_store)

                # Create RAG chain
                st.session_state.rag_chain = create_rag_chain(vector_store)

                # Clear previous chat
                st.session_state.messages = []

            st.success(
                f"PDF processed successfully! Total chunks: {len(chunks)}"
            )

        except Exception as e:
            st.error(f"Error processing PDF: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# Chat Section
st.divider()
st.subheader("Chat with Your Documents")

if st.session_state.rag_chain is None:

    st.info("Please upload and process a PDF to start chatting.")

else:

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # User Question
    question = st.chat_input("Ask a question about your PDF...")

    if question:

        # Display User Message
        with st.chat_message("user"):
            st.write(question)

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Generate Answer
        with st.chat_message("assistant"):

            with st.spinner("Finding relevant information..."):

                try:
                    answer = st.session_state.rag_chain.invoke(question)

                    st.write(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error generating answer: {e}")