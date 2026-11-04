import os
import tempfile
import streamlit as st
import streamlit.components.v1 as components

from insightgraph import config
from insightgraph.llm.client import OllamaClient, OllamaUnavailable
from insightgraph.ingestion.loader import DocumentLoader
from insightgraph.ingestion.chunker import Chunker
from insightgraph.ingestion.extractor import EntityExtractor
from insightgraph.ingestion.resolver import EntityResolver
from insightgraph.ingestion.pipeline import IngestionPipeline
from insightgraph.stores.graph_store import GraphStore
from insightgraph.stores.vector_store import VectorStore
from insightgraph.query.retriever import Retriever
from insightgraph.query.prompt_builder import PromptBuilder
from insightgraph.query.conversation import ConversationManager
from insightgraph.query.answerer import Answerer
from insightgraph.ui.graph_view import build_graph_html

GRAPH_PATH = os.path.join(config.DATA_DIR, "graph.pkl")

st.set_page_config(page_title="InsightGraph", layout="wide")

def get_client():
    client = OllamaClient()
    try:
        client.health_check()
    except OllamaUnavailable as e:
        st.error(str(e))
        st.stop()
    return client

def init_state():
    if "client" not in st.session_state:
        st.session_state.client = get_client()
    if "graph_store" not in st.session_state:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        st.session_state.graph_store = (
            GraphStore.load(GRAPH_PATH) if os.path.exists(GRAPH_PATH) else GraphStore()
        )
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore(st.session_state.client)
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationManager(st.session_state.client)
    if "messages" not in st.session_state:
        st.session_state.messages = []

def run_ingestion(folder: str):
    client = st.session_state.client
    # Start from empty stores so re-ingesting doesn't duplicate edges or mix corpora.
    st.session_state.graph_store = GraphStore()
    st.session_state.vector_store.reset()
    st.session_state.conversation = ConversationManager(client)
    st.session_state.messages = []
    pipe = IngestionPipeline(
        DocumentLoader(), Chunker(), EntityExtractor(client),
        EntityResolver(), st.session_state.graph_store, st.session_state.vector_store,
    )
    log = st.empty()
    report = pipe.run(folder, on_progress=lambda m: log.write(m))
    st.session_state.graph_store.save(GRAPH_PATH)
    st.success(
        f"Ingested {report.docs_loaded} docs, {report.entities} entities, "
        f"{report.relations} relations. "
        f"Docs failed: {report.docs_failed or 'none'}; chunks failed: {report.chunks_failed}"
    )

def run_ingestion_uploads(files):
    # Persist the uploaded files to a temp folder so the existing directory-based
    # pipeline can ingest them unchanged; filename (sans extension) becomes doc_id.
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            with open(os.path.join(tmp, f.name), "wb") as out:
                out.write(f.getbuffer())
        run_ingestion(tmp)

init_state()
st.title("InsightGraph")

with st.sidebar:
    st.header("Corpus")

    uploads = st.file_uploader(
        "Upload documents",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        help="Drag & drop PDF, Markdown, or text files to build the graph.",
    )
    if st.button("Ingest uploaded files", type="primary", disabled=not uploads):
        run_ingestion_uploads(uploads)

    st.divider()

    folder = st.text_input("…or a documents folder", value="./corpus")
    if st.button("Ingest folder"):
        if os.path.isdir(folder):
            run_ingestion(folder)
        else:
            st.error(f"Not a folder: {folder}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Knowledge Graph")
    if st.session_state.graph_store.node_names():
        components.html(build_graph_html(st.session_state.graph_store), height=620)
    else:
        st.info("Ingest a corpus to build the graph.")

with right:
    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("citations"):
                st.caption("Sources: " + ", ".join(msg["citations"]))

    if question := st.chat_input("Ask about your documents"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        answerer = Answerer(
            st.session_state.client,
            Retriever(st.session_state.vector_store, st.session_state.graph_store),
            PromptBuilder(), st.session_state.conversation,
        )
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answerer.ask(question)
            st.write(result["answer"])
            if result["citations"]:
                st.caption("Sources: " + ", ".join(result["citations"]))
        st.session_state.messages.append({
            "role": "assistant", "content": result["answer"],
            "citations": result["citations"],
        })
