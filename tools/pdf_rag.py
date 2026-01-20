"""
PDF RAG retriever for OmniAgent Pro.

Responsibilities:
- Load multiple PDFs
- Chunk + embed documents
- Build ONE vector store
- Retrieve relevant context ONLY (no answer generation)

IMPORTANT:
❌ Does NOT generate answers
✅ Returns clean text for LLM reasoning
"""

from typing import List
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_core.documents import Document


# =========================================================
# BUILD PDF RETRIEVER TOOL
# =========================================================
def build_pdf_tool(uploaded_files: List):
    """
    Build a SINGLE PDF RAG retriever tool
    over multiple uploaded PDF files.
    """

    all_docs: List[Document] = []

    # -----------------------------------------------------
    # 1️⃣ LOAD ALL PDF FILES
    # -----------------------------------------------------
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf"
        ) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = Path(tmp_file.name)

        loader = PyPDFLoader(str(tmp_path))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = uploaded_file.name

        all_docs.extend(docs)

    if not all_docs:
        raise ValueError("No documents loaded from uploaded PDFs.")

    # -----------------------------------------------------
    # 2️⃣ CHUNK DOCUMENTS
    # -----------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(all_docs)

    # -----------------------------------------------------
    # 3️⃣ EMBEDDINGS + VECTOR STORE
    # -----------------------------------------------------
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks, embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    # -----------------------------------------------------
    # 4️⃣ TOOL: CONTEXT RETRIEVAL ONLY
    # -----------------------------------------------------
    @tool
    def retrieve_pdf_context(question: str) -> str:
        """
        Retrieve relevant context from uploaded PDF documents.

        Use this tool ONLY when the user's question
        refers to the uploaded PDFs.
        """

        # ✅ CORRECT API (LangChain ≥ 0.1.x)
        docs = retriever.invoke(question)

        if not docs:
            return "No relevant information found in the uploaded documents."

        context_blocks = []
        sources = set()

        for doc in docs:
            source = (
                f"{doc.metadata.get('source_file', 'PDF')} "
                f"| page {doc.metadata.get('page', 'N/A')}"
            )
            sources.add(source)

            context_blocks.append(
                f"[{source}]\n{doc.page_content}"
            )

        return (
            "DOCUMENT CONTEXT:\n"
            + "\n\n".join(context_blocks)
            + "\n\nSOURCES:\n"
            + "\n".join(f"- {s}" for s in sorted(sources))
        )

    return retrieve_pdf_context
