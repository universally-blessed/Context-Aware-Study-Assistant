# Context-Aware Study Assistant (RAG Pipeline)

A full-stack AI application built to query technical and machine learning literature semantically while eliminating LLM hallucinations.

## 🛠️ Tech Stack
- **Frontend:** Streamlit (Dynamic Chat Interface)
- **Orchestration:** LangChain
- **LLM API:** Google Gemini 1.5 Flash (Model-Agnostic Design)
- **Vector Database:** ChromaDB
- **Data Ingestion:** PyPDFLoader & NumPy

## Key Technical Implementations
1. **Chunking Strategy:** Implemented `RecursiveCharacterTextSplitter` with a `chunk_size` of 1000 and a `chunk_overlap` of 200 to maintain context across boundary limits.
2. **Vector Space Search:** Used `GoogleGenerativeAIEmbeddings` to convert unstructured text into mathematical vectors, storing them in a local `ChromaDB` instance.
3. **Anti-Hallucination Guardrails:** Formulated a strict system prompt instructing the LLM to rely strictly on the retrieved context window (k=3). If the answer is unavailable, it gracefully defaults rather than hallucinating facts.
