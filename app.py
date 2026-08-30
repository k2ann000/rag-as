import streamlit as st
import sqlite3
import json
import math
from foundry_local_sdk import Configuration, FoundryLocalManager
import ollama

st.set_page_config(page_title="Local RAG Assistant", page_icon="ui/icon.png", layout="wide")

def cosinus_similarity(vec1, vec2):
    numerator = sum(v1 * v2 for v1, v2 in zip(vec1, vec2))
    mag1 = math.sqrt(sum(v ** 2 for v in vec1))
    mag2 = math.sqrt(sum(v ** 2 for v in vec2))
    denumerator = mag1 * mag2
    if denumerator == 0:
        return 0.0
    return numerator / denumerator

@st.cache_resource
def initialize_foundry_and_embeddings():
    config = Configuration(app_name="microsoft_intern_prog")
    FoundryLocalManager.initialize(config)
    manager = FoundryLocalManager.instance
    
    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    embedding_model.load()

    embedding_client = embedding_model.get_embedding_client()
    return embedding_client

def fetch_documents_from_db():
    connection = sqlite3.connect("data/rag_data.db")
    cursor = connection.cursor()
    cursor.execute("SELECT content, embedding FROM documents")
    lines = cursor.fetchall()
    connection.close()
    return lines

try:
    embedding_client = initialize_foundry_and_embeddings()
    db_lines = fetch_documents_from_db()
except Exception as e:
    st.error(f"Altyapı yükleme hatası! Lütfen Microsoft Foundry servislerini kontrol edin: {e}")
    st.stop()

with st.sidebar:
    st.title("⚙️ System Status")
    st.success("🟢 Connected to Microsoft Foundry")
    st.success(f"📚 Indexed Chunks: {len(db_lines)} Paragraphs")

    st.markdown("---")
    st.markdown("### Model Architecture")
    st.code("Embedder: qwen3-embedding\nLLM Beyni: Phi-3 (3.8B)")

    if st.button("Clear Chat History", type="primary"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

st.title("🤖 Microsoft Foundry Local")
st.subheader("Fully Offline Cross-Lingual RAG Assistant")
st.caption("Ask questions in English about your local knowledge base documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# TEK VE TEMİZ INPUT BLOĞU
if question := st.chat_input("Ask to RAG"):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        status_placeholder.info("Searching local vector database...")

        query_response = embedding_client.generate_embedding(question)
        question_vector = query_response.data[0].embedding

        results = []
        for line in db_lines:
            text = line[0]
            db_vector = json.loads(line[1])
            score = cosinus_similarity(question_vector, db_vector)
            results.append((score, text))

        results.sort(reverse=True, key=lambda x: x[0])
        context = "\n".join([f"- {results[i][1]}" for i in range(min(2, len(results)))])
        
        status_placeholder.empty()
        with st.expander("🔍 View Retrieved Context Chunks (Top 2 Matches)"):
            st.write(context)

#         prompt_with_context = f"""Instruction: You are a strict RAG verification assistant. Answer the user's question in English using ONLY the facts found within the Context provided below. If the Context does not contain enough evidence to answer the question completely, strictly reply with "This information is not available in the local knowledge base." Do not use your own pre-trained knowledge.

# Context:
# {context}

# Question: {question}"""

            prompt_with_context = f"""You are a local RAG assistant. Your priority is to answer the user's question in English using ONLY the facts provided in the Context below.

Strict Constraints:
1. Rely ONLY on the facts directly mentioned in the Context. Do not invent new concepts.
2. Minor programming variations (such as async/sync method variations like .Any() vs .AnyAsync()) are conceptually the same; you are allowed to match them if the underlying core method is present in the text.
3. Do NOT use any external pre-trained knowledge outside the scope of the provided text.
4. If the Context does not contain the answer, strictly reply with ONLY: "This information is not available in the local knowledge base."

Context:
{context}

Question: {question}"""
        
        messages_payload = [{'role': 'user', 'content': prompt_with_context}]

        status_placeholder.info("AI is analyzing the context chunks...")

        try:
            response = ollama.chat(
                model='phi3',
                messages=messages_payload,
                options={'temperature': 0.1, 'num_predict': 1000},
                stream=True
            )
            
            status_placeholder.empty()
            message_placeholder = st.empty()
            full_response = ""
            
            for chunk in response:
                content_chunk = chunk['message']['content']
                full_response += content_chunk
                message_placeholder.markdown(full_response + "▌")
                
            message_placeholder.markdown(full_response)
            
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.session_state.chat_history.append({'role': 'user', 'content': question})
            st.session_state.chat_history.append({'role': 'assistant', 'content': full_response})
            
        except Exception as e:
            status_placeholder.error(f"Ollama Connection Error: {e}")