from typing import Callable, Optional

from chromadb import PersistentClient
from langchain_chroma import Chroma
from langchain.docstore.document import Document
from langchain_ollama import OllamaEmbeddings


class VectorDBManager:
    def __init__(self, db_path: str,
                 schema_collection: str = "schema_collection",
                 query_collection: str = "user_query_collection"):

        self.db_path = db_path
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.client = PersistentClient(path=db_path)

        # Schema collection
        self.schema_store = Chroma(
            client=self.client,
            collection_name=schema_collection,
            embedding_function=self.embeddings,
            persist_directory=db_path,
            create_collection_if_not_exists=True
        )

        # Query/feedback collection
        self.query_store = Chroma(
            client=self.client,
            collection_name=query_collection,
            embedding_function=self.embeddings,
            persist_directory=db_path,
            create_collection_if_not_exists=True
        )

        self.schema_collection = schema_collection
        self.query_collection = query_collection

    # ---- Safe helpers to avoid Chroma "Nothing found on disk" errors ----
    def _recreate_schema_store(self):
        try:
            self.client.delete_collection(self.schema_collection)
        except Exception:
            pass
        self.schema_store = Chroma(
            client=self.client,
            collection_name=self.schema_collection,
            embedding_function=self.embeddings,
            persist_directory=self.db_path,
            create_collection_if_not_exists=True
        )

    def _recreate_query_store(self):
        try:
            self.client.delete_collection(self.query_collection)
        except Exception:
            pass
        self.query_store = Chroma(
            client=self.client,
            collection_name=self.query_collection,
            embedding_function=self.embeddings,
            persist_directory=self.db_path,
            create_collection_if_not_exists=True
        )

    def _safe_get_meta(self, store, recreate: Optional[Callable] = None) -> dict | None:
        try:
            return store.get()
        except Exception:
            if recreate:
                recreate()
            try:
                return store.get()
            except Exception:
                return None

    def _safe_similarity_search(self, store, text: str, k: int, recreate: Optional[Callable] = None):
        try:
            return store.similarity_search(text, k=k)
        except Exception:
            if recreate:
                recreate()
            try:
                return store.similarity_search(text, k=k)
            except Exception:
                return []

    def ingest_schema(self, schema_text: str, force: bool = False):
        if not schema_text:
            return
        schema_chunks = self._parse_schema_into_chunks(schema_text)
        schema_docs = [Document(page_content=chunk) for chunk in schema_chunks]
        if force:
            try:
                self.client.delete_collection(self.schema_collection)
            except Exception:
                pass
            self.schema_store = Chroma(
                client=self.client,
                collection_name=self.schema_collection,
                embedding_function=self.embeddings,
                persist_directory=self.db_path,
                create_collection_if_not_exists=True
            )
        if force or not self.schema_store.get()["ids"]:
            self.schema_store.add_documents(schema_docs)

    def _parse_schema_into_chunks(self, schema_text: str) -> list[str]:
        chunks = []
        lines = schema_text.split('\n')
        current_chunk = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith('Table:'):
                if current_chunk:
                    chunks.append('\n'.join(current_chunk))
                current_chunk = [line]
            else:
                current_chunk.append(line)
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        return chunks

    def retrieve_schema_context(self, question: str, top_k: int = 5) -> str:
        if not self.schema_store:
            return ""
        meta = self._safe_get_meta(self.schema_store, recreate=self._recreate_schema_store)
        if not meta or not meta.get("ids"):
            return ""
        results = self._safe_similarity_search(self.schema_store, question, top_k, recreate=self._recreate_schema_store)
        return "\n".join([doc.page_content for doc in results]) if results else ""

    def get_schema_summary(self) -> str:
        if not self.schema_store:
            return ""
        meta = self._safe_get_meta(self.schema_store, recreate=self._recreate_schema_store)
        if not meta or not meta.get("documents"):
            return ""
        all_docs = meta["documents"]
        return "\n".join(all_docs) if all_docs else ""

    def retrieve_query_context(self, question: str, top_k: int = 6) -> str:
        if not self.query_store:
            return ""
        meta = self._safe_get_meta(self.query_store, recreate=self._recreate_query_store)
        if not meta or not meta.get("ids"):
            return ""
        qa_results = self._safe_similarity_search(self.query_store, question, top_k, recreate=self._recreate_query_store)
        return "\n".join([doc.page_content for doc in qa_results]) if qa_results else ""

    def save_feedback(self, question: str, sql: str, feedback: str):
        feedback_doc = Document(page_content=f"Q: {question}\nSQL: {sql}\nFeedback: {feedback}")
        self.query_store.add_documents([feedback_doc])

    def get_positive_examples(self, question: str, top_k: int = 3) -> str:
        if not self.query_store:
            return ""
        meta = self._safe_get_meta(self.query_store, recreate=self._recreate_query_store)
        if not meta or not meta.get("ids"):
            return ""
        qa_results = self._safe_similarity_search(self.query_store, question, top_k, recreate=self._recreate_query_store) or []
        examples = []
        for doc in qa_results:
            if "Feedback: Correct" in doc.page_content:
                examples.append(doc.page_content)
        return "\n---\n".join(examples) if examples else ""


