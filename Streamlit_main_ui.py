import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="RAG Chat",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Chatbot")
st.caption("Ask questions about the document. Answers are grounded in the vector store — nothing more, nothing less.")

# ----------------------------
# Cached resources (loaded once)
# ----------------------------
@st.cache_resource(show_spinner="Loading vector store and model...")
def load_rag_components():
    embedding_model = MistralAIEmbeddings(model="mistral-embed")
    vector_store = Chroma(
        persist_directory="Chroma_for_main",
        embedding_function=embedding_model,
    )
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )
    llm = ChatMistralAI(model="mistral-small-2506")

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                you are a helpful ai assistant. you only use provided context to answer the question.
                if the answer is not present in context, say: i could not find answer in the document
                """,
            ),
            (
                "human",
                """
                context: {context}
                Question: {question}
                """,
            ),
        ]
    )
    return retriever, llm, prompt


retriever, llm, prompt = load_rag_components()

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown(
        """
        **Retriever:** MMR search
        **k:** 4  |  **fetch_k:** 10  |  **lambda:** 0.5

        **Model:** mistral-small-2506
        **Embeddings:** mistral-embed
        """
    )
    show_sources = st.checkbox("Show retrieved context for each answer", value=True)

    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# ----------------------------
# Chat state
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., "content": ..., "sources": [...]}

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander("📎 Retrieved context"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(src)

# ----------------------------
# Chat input
# ----------------------------
query = st.chat_input("Ask a question about the document...")

if query:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieve + generate
    with st.chat_message("assistant"):
        with st.spinner("Searching document and thinking..."):
            docs = retriever.invoke(query)
            context = "\n\n".join(doc.page_content for doc in docs)

            final_prompt = prompt.invoke({"context": context, "question": query})
            response = llm.invoke(final_prompt)

        st.markdown(response.content)

        sources = [doc.page_content for doc in docs]
        if show_sources and sources:
            with st.expander("📎 Retrieved context"):
                for i, src in enumerate(sources, start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(src)

    st.session_state.messages.append(
        {"role": "assistant", "content": response.content, "sources": sources}
    )