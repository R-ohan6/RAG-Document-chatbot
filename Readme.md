


 1. Project Overview

The RAG-Based Document Chatbot is a document question-answering application that allows users to upload PDF files and ask questions based on their content.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate answers using Google's Gemini LLM.

The main goal of this project is to provide document-based answers, reduce irrelevant information, and avoid generating unsupported answers when the required information is unavailable.

 2. Features

- Upload PDF documents.
- Extract text from uploaded PDFs.
- Split extracted text into smaller chunks.
- Generate embeddings using HuggingFace.
- Store embeddings in a FAISS vector database.
- Retrieve relevant document chunks using MMR.
- Filter insufficiently relevant chunks using a similarity threshold.
- Generate answers using Google Gemini.
- Interactive chatbot interface using Streamlit.
- Handle questions when information is unavailable in the uploaded documents.

3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Building the RAG pipeline |
| Streamlit | Creating the chatbot interface |
| HuggingFace | Generating text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector database |
| Google Gemini | Generating answers |
| PyPDF | Extracting text from PDF documents |

Why These Technologies?

**Python:** Used as the primary programming language because of its libraries and support for AI applications.

**LangChain:** Used to connect document processing, retrieval, prompts, and the language model.

**HuggingFace:** Used to generate embeddings locally without requiring a paid embedding API.

**FAISS:** Used to store and search document embeddings efficiently.

**Google Gemini:** Used to generate natural-language answers using retrieved document context.

**Streamlit:** Used to create a simple and interactive chatbot interface.

 4. Project Architecture

```text
                  User
                   |
                   v
              Upload PDF
                   |
                   v
             Text Extraction
                   |
                   v
              Text Splitting
                   |
                   v
           Generate Embeddings
                   |
                   v
            FAISS Vector Store
                   |
                   v
              User Question
                   |
                   v
          Generate Query Embedding
                   |
                   v
          Retrieve Relevant Chunks
                   |
                   v
              MMR Retrieval
                   |
                   v
          Similarity Threshold
                   |
                   v
          Context + User Question
                   |
                   v
               Gemini LLM
                   |
                   v
             Generated Answer
                   |
                   v
           Streamlit Interface
```
5. How the Application Works

 Step 1: PDF Upload

The user uploads a PDF document through the Streamlit interface.

Step 2: Text Extraction

The application extracts text from the uploaded PDF using a PDF loader.

Step 3: Text Chunking

The extracted text is divided into smaller chunks. This makes it easier to retrieve relevant information instead of searching through the entire document.

 Step 4: Embedding Generation

The HuggingFace `all-MiniLM-L6-v2` model converts each text chunk into a numerical vector called an embedding.

 Step 5: Vector Storage

The generated embeddings are stored in a FAISS vector database.

 Step 6: Query Embedding

When the user asks a question, the same embedding model converts the question into a vector.

 Step 7: Information Retrieval

FAISS searches for relevant document chunks using the configured retrieval strategy.

MMR helps retrieve relevant and diverse chunks, while the similarity threshold filters out insufficiently relevant results.

 Step 8: Answer Generation

The retrieved document context and user question are passed to Google Gemini using a prompt template.

 Step 9: Display Answer

The generated answer is displayed to the user through the Streamlit chatbot interface.

 6. Project Structure

```text
RAG_Chatbot/
│
├── app.py                 # Streamlit application
│
├── document_process.py    # PDF loading and text splitting
│
├── vector.py              # Embedding generation and FAISS operations
│
├── rag_pipeline.py        # RAG chain and document retrieval
│
├── llm.py                 # Gemini LLM configuration
│
├── .env                   # API key configuration
│
├── requirements.txt       # Project dependencies
│
└── README.md              # Project documentation
```

Note: The FAISS database is saved separately by the application when a document is processed. It does not need to be included as a manually maintained source-code folder.

 7. Installation and Setup

 Prerequisites

- Python 3.10 or later
- Google Gemini API key
- Internet connection

 Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

Navigate to the project directory:

```bash
cd RAG_Chatbot
```

 Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

 Step 4: Configure Environment Variables

Create a `.env` file in the project root directory.

Add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_google_api_key
```

Replace `your_google_api_key` with your actual API key.

Never upload your `.env` file or expose your API key on GitHub.

 Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

8. Retrieval Improvements

Two retrieval improvements are used to improve the quality of retrieved document context.

 Improvement 1: Maximum Marginal Relevance (MMR)

Initially, the chatbot used basic similarity-based retrieval.

However, similarity search can sometimes retrieve multiple chunks containing nearly identical information.

MMR balances relevance and diversity while selecting document chunks.

**Benefits:**
- Reduces redundant retrieved chunks.
- Provides more diverse context.
- Can improve the information supplied to the LLM.

Improvement 2: Similarity Score Threshold

A similarity threshold is used to filter out chunks that are not sufficiently relevant to the user's question.

This helps prevent irrelevant information from being passed to the LLM.

**Benefits:**
- Reduces irrelevant context.
- Helps identify questions that may not be answered by the documents.
- Can improve answer reliability.

The threshold should be calibrated using actual retrieval results. Its value depends on the scoring method and embedding configuration.

 9. Testing and Evaluation

The chatbot will be evaluated using at least 10 questions divided into three categories:

1. Direct questions answered by the documents.
2. Questions requiring information from multiple sections.
3. Questions whose answers are unavailable in the documents.

The same questions will be used to compare the original similarity-based retrieval approach with the improved retrieval approach.

The evaluation will consider:

- Answer correctness.
- Relevance of retrieved chunks.
- Redundant retrieved information.
- Handling of unavailable information.

No.	Test question	Similarity	,MMR
1	What is machine learning?	Correct answer, expected	Correct answer expected
2	How does a machine learning model learn?	Correct answer ,expected	Correct answer expected
3	What are the different types of machine learning?	Correct answer ,expected	Correct answer expected
4	What are common evaluation metrics?	Correct answer ,expected	Correct answer expected
5	Explain the process of training and evaluating a model.	May retrieve overlapping chunks,	Expected to retrieve more diverse chunks
6	What is the relationship between training and testing data?	Correct answer ,expected	Correct answer expected
7	Why is model evaluation important?	May retrieve redundant information	,Expected to retrieve diverse information
8	Who invented Python?	May retrieve irrelevant chunks	,Should reject irrelevant chunks if below threshold
9	What is OpenAI's current market value?	May retrieve irrelevant chunks	,Should reject irrelevant chunks if below threshold
10	What is the salary of an ML engineer at Google?	May retrieve irrelevant chunks	,Should reject irrelevant chunks if below threshold
 10. Future Improvements

- Support multiple PDF and TXT documents.
- Display source document names and page references.
- Improve retrieval using a reranking model.
- Add conversational memory.
- Optimize document processing and retrieval performance.

11. Conclusion

This project demonstrates how Retrieval-Augmented Generation can be used to build a document-based question-answering system.

It combines document processing, embedding generation, vector search, and a large language model to generate answers based on uploaded documents.

The project focuses on building a simple and understandable RAG application while exploring techniques to improve retrieval quality and answer reliability.