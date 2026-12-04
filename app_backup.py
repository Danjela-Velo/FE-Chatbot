
import os
import streamlit as st

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate


# ==========================================
# 1. KONFIGURIMI I FAQES
# ==========================================

st.set_page_config(
    page_title="FE Chatbot",
    page_icon="🎓",
    layout="centered"
)

FOLDER = "/content/drive/MyDrive/FE_Chatbot"
VECTORSTORE_PATH = f"{FOLDER}/vectorstore"


# ==========================================
# 2. NGARKIMI I MODELEVE DHE FAISS
# ==========================================

@st.cache_resource
def initialize_chatbot():

    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"]
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings_model,
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        normalize_L2=True
    )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        groq_api_key=os.environ["GROQ_API_KEY"]
    )

    return vectorstore, llm


# ==========================================
# 3. PROMPT-I I CHATBOT-IT
# ==========================================

prompt_template = """
Ti je një asistent virtual i Fakultetit të Ekonomisë,
Universiteti i Tiranës.

Detyra jote është t'u përgjigjesh pyetjeve të studentëve
duke u bazuar vetëm në informacionin e dhënë në kontekst.

RREGULLAT:

1. Përgjigju gjithmonë në gjuhën shqipe.
2. Përdor vetëm informacionin që gjendet në kontekst.
3. Mos shpik informacione, afate, kritere apo rregulla.
4. Nëse informacioni nuk gjendet në dokumente,
   thuaj: "Nuk e gjeta këtë informacion në dokumentet e ngarkuara."
5. Jep përgjigje të qarta dhe të kuptueshme.
6. Kur burimet kanë informacion të ndryshëm,
   përmendi ndryshimet dhe mos vendos vetë se cili është i saktë.
7. Përmend dokumentin dhe faqen, kur është e disponueshme.
8. Mos e trajto ngjashmërinë e një dokumenti me pyetjen
   si provë se ai përmban përgjigjen.

KONTEKSTI:
{context}

PYETJA:
{question}

PËRGJIGJJA:
"""

prompt = ChatPromptTemplate.from_template(prompt_template)


# ==========================================
# 4. FUNKSIONI RAG
# ==========================================

def rag_chat(question, vectorstore, llm):

    results_with_scores = vectorstore.similarity_search_with_score(
        question,
        k=5
    )

    results = [
        (doc, score)
        for doc, score in results_with_scores
        if score >= 0.72
    ]

    if not results:
        return {
            "answer": "Nuk e gjeta këtë informacion në dokumentet e ngarkuara.",
            "sources": []
        }

    context_parts = []

    for doc, score in results:

        metadata = doc.metadata

        context_parts.append(f"""
Burimi: {metadata.get('source', 'Burim i panjohur')}
Tipi: {metadata.get('type', 'I panjohur')}
Faqja: {metadata.get('page') or 'Nuk disponohet'}
Linku: {metadata.get('url') or 'Nuk disponohet'}

Përmbajtja:
{doc.page_content}
""")

    context = "\n\n".join(context_parts)

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(messages)

    sources = []
    seen = set()

    for doc, score in results:

        metadata = doc.metadata

        key = (
            metadata.get("source"),
            metadata.get("page"),
            metadata.get("url")
        )

        if key not in seen:
            seen.add(key)

            sources.append({
                "document": metadata.get("source"),
                "type": metadata.get("type"),
                "page": metadata.get("page"),
                "url": metadata.get("url"),
                "score": round(float(score), 3)
            })

    return {
        "answer": response.content,
        "sources": sources
    }


# ==========================================
# 5. NGARKIMI I CHATBOT-IT
# ==========================================

try:
    vectorstore, llm = initialize_chatbot()
except Exception as e:
    st.error("Ndodhi një problem gjatë ngarkimit të chatbot-it.")
    st.exception(e)
    st.stop()


# ==========================================
# 6. NDËRTIMI I NDËRFAQES
# ==========================================

st.title("🎓 FE Chatbot")

st.subheader("Fakulteti i Ekonomisë – Universiteti i Tiranës")

st.write(
    "Përshëndetje! Jam asistenti virtual i Fakultetit të Ekonomisë. "
    "Mund të më pyesni për programet e studimit, bursat, "
    "rregulloret, tarifat dhe shërbimet studentore."
)

st.divider()


# ==========================================
# 7. HISTORIKU I BISEDËS
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("💬 Biseda")

    if st.button("Pastro bisedën", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Asistent virtual për studentët e FEUT.")


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 Shiko burimet"):

                for source in message["sources"]:

                    st.markdown(
                        f"**Dokumenti:** {source['document']}"
                    )

                    st.markdown(
                        f"**Tipi:** {source['type']}"
                    )

                    if source["page"]:
                        st.markdown(
                            f"**Faqja:** {source['page']}"
                        )

                    st.markdown(
                        f"**Ngjashmëria:** {source['score']}"
                    )

                    if source["url"]:
                        st.markdown(
                            f"[Hap burimin]({source['url']})"
                        )

                    st.divider()


# ==========================================
# 8. MARRJA E PYETJES DHE PËRGJIGJES
# ==========================================

question = st.chat_input("Shkruani pyetjen tuaj këtu...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Po kërkoj informacionin..."):

            try:
                result = rag_chat(
                    question,
                    vectorstore,
                    llm
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:

                    with st.expander("📚 Shiko burimet"):

                        for source in sources:

                            st.markdown(
                                f"**Dokumenti:** {source['document']}"
                            )

                            st.markdown(
                                f"**Tipi:** {source['type']}"
                            )

                            if source["page"]:
                                st.markdown(
                                    f"**Faqja:** {source['page']}"
                                )

                            st.markdown(
                                f"**Ngjashmëria:** {source['score']}"
                            )

                            if source["url"]:
                                st.markdown(
                                    f"[Hap burimin]({source['url']})"
                                )

                            st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                error_message = (
                    "Ndodhi një gabim gjatë përpunimit të pyetjes. "
                    "Ju lutem provoni përsëri."
                )

                st.error(error_message)
                st.exception(e)
