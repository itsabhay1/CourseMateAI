# CourseMateAI — AI-Powered Document & Web Assistant

CourseMateAI is an intelligent question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload documents, provide website URLs, and interact with their content through a conversational AI interface.

The application combines semantic search, vector embeddings, and large language models to generate context-aware responses grounded in the provided information.

## Features

- **Document Question Answering:** Upload PDF, TXT, DOCX, CSV, Markdown, JSON, and HTML files.
- **Website Integration:** Extract and process content from public website URLs.
- **Semantic Search:** Retrieve relevant information using vector embeddings.
- **MMR Retrieval:** Balance relevance and diversity while retrieving document chunks.
- **Conversational Memory:** Support follow-up questions using token-efficient conversation history.
- **Context-Grounded Responses:** Generate answers based on retrieved source content to reduce hallucinations.
- **In-Memory Vector Database:** Process documents without persistent database storage.
- **Interactive UI:** Modern chat interface built with Streamlit.

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Application development |
| Streamlit | Interactive frontend |
| LangChain | RAG pipeline and LLM integration |
| Google Gemini | Text embeddings |
| ChromaDB | Vector storage and retrieval |
| Groq | LLM inference |
| BeautifulSoup | Website content extraction |
| PyPDF | PDF processing |
| CSS | Custom frontend styling |

## System Architecture

```mermaid
flowchart TD
    A[Document Upload] --> C[Text Extraction]
    B[Website URLs] --> C
    C --> D[Text Chunking]
    D --> E[Gemini Embeddings]
    E --> F[In-Memory ChromaDB]
    G[User Question] --> H[MMR Retriever]
    F --> H
    H --> I[Retrieved Context]
    I --> J[Prompt Template]
    G --> J
    K[Conversation Memory] --> J
    J --> L[Groq LLM]
    L --> M[AI Response]
    M --> N[Streamlit Chat Interface]
    M --> K
```

## How It Works

1. The user uploads a document or provides website URLs.
2. Text is extracted from the provided sources.
3. RecursiveCharacterTextSplitter divides the text into overlapping chunks.
4. Google Gemini generates vector embeddings for each chunk.
5. The embeddings are stored in an in-memory ChromaDB vector store.
6. When the user asks a question, MMR retrieves relevant and diverse chunks.
7. The retrieved context, user question, and recent conversation history are combined into a structured prompt.
8. The LLM generates a context-aware response.
9. The response is displayed through the Streamlit chat interface.

## RAG Configuration

| Parameter | Value |
|-----------|-------|
| Text Splitter | RecursiveCharacterTextSplitter |
| Chunk Size | 1000 |
| Chunk Overlap | 200 |
| Embedding Dimensions | 512 |
| Vector Database | ChromaDB |
| Retrieval Strategy | Maximal Marginal Relevance |
| Retrieved Documents (k) | 4 |
| Candidate Documents (fetch_k) | 10 |
| MMR Lambda | 0.5 |
| Conversation Memory | Last 2 exchanges |
| Memory Character Limit | 1200 |

## Conversation Memory

CourseMateAI uses lightweight conversation memory to support follow-up questions without sending the entire conversation to the language model.

- Retains only the last two question-answer exchanges.
- Limits conversation history included in the prompt to approximately 1200 characters.
- Reduces unnecessary token consumption.
- Does not require additional LLM calls for memory management.
- Does not permanently store conversations.

## Project Structure

```text
CourseMateAI/
├── main.py
├── create_database.py
├── sources.py
├── style.css
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── .streamlit/
    └── config.toml
```

## Getting Started

### Prerequisites

- Python
- Google Gemini API Key
- Groq API Key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/itsabhay1/CourseMateAI.git
cd CourseMateAI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows (Command Prompt):

```cmd
.venv\Scripts\activate.bat
```

Activate on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add your API keys:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

Get your API keys from:

- [Google AI Studio](https://aistudio.google.com/apikey)
- [Groq Console](https://console.groq.com/keys)

### 5. Run the Application

```bash
streamlit run main.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Supported File Formats

| Format | Extension |
|--------|-----------|
| PDF | .pdf |
| Text | .txt |
| Word Document | .docx |
| CSV | .csv |
| Markdown | .md |
| JSON | .json |
| HTML | .html |
| Public Websites | URL |

## Deployment

The application can be deployed on Streamlit Community Cloud.

1. Push the project to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Select `main.py` as the entry point.
5. Configure the following environment variables in Streamlit Secrets:

```toml
GOOGLE_API_KEY = "your_google_api_key"
GROQ_API_KEY = "your_groq_api_key"
```

6. Deploy the application.

## Use Cases

- Studying academic documents and learning materials.
- Understanding research papers.
- Exploring technical documentation.
- Extracting information from lengthy reports.
- Interacting with website content.
- Creating personalized knowledge assistants.


## Future Improvements

- Multiple document uploads.
- Hybrid search using semantic and keyword retrieval.
- Contextual query rewriting.
- Document reranking.
- Streaming LLM responses.
- RAG evaluation using faithfulness, relevance, and answer correctness.
- Support for additional document formats.
