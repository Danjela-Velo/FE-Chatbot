import os
import base64
import streamlit as st

from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. KONFIGURIMI
# ==========================================

st.set_page_config(
    page_title="FE Chatbot | Fakulteti i Ekonomisë",
    page_icon="🎓",
    layout="wide"
)

# RRUGET E PROJEKTIT
FOLDER = Path(__file__).resolve().parent
ASSETS = FOLDER / "assets"
VECTORSTORE_PATH = FOLDER / "vectorstore"

# FOTOJA E FAKULTETIT PËR SFOND
faculty_photo = ASSETS / "fakulteti.jpg"

with open(faculty_photo, "rb") as image_file:
    photo_base64 = base64.b64encode(image_file.read()).decode()

# ==========================================
# 2. DIZAJNI CSS
# ==========================================

st.markdown(f"""
<style>

/* SFONDI I FAQES */
.stApp {{
    background: transparent;
}}

.stApp::before {{
    content: "";
    position: fixed;
    inset: -8px;
    z-index: -1;
    background-image: url("data:image/jpeg;base64,{photo_base64}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    filter: blur(3px) brightness(0.48);
    transform: scale(1.03);
}}

/* HIJA GRI MBI FOTO */
.stApp::after {{
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    background: rgba(35, 40, 48, 0.22);
    pointer-events: none;
}}

/* KONTENIERI KRYESOR */
.block-container {{
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    position: relative;
}}

/* HEADER */
header[data-testid="stHeader"] {{
    background: transparent;
}}

/* TITULLI */
.hero-title {{
    color: white;
    font-size: 40px;
    font-weight: 800;
    letter-spacing: 2px;
    text-align: center;
    text-shadow: 0 2px 12px rgba(0,0,0,0.4);
}}

.hero-subtitle {{
    color: #f0f0f0;
    font-size: 16px;
    text-align: center;
    margin-top: 8px;
    line-height: 1.6;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5);
}}

.header-center {{
    text-align: center;
}}

/* PREZANTIMI */
.welcome-box {{
    background: rgba(255,255,255,0.94);
    border: 1px solid rgba(255,255,255,0.5);
    border-radius: 20px;
    padding: 25px;
    margin-top: 25px;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.15);
}}

.welcome-box h3 {{
    color: #293b66;
    margin-top: 0;
}}

.welcome-box p {{
    color: #596579;
    font-size: 15px;
    line-height: 1.7;
}}

/* TITULLI I SEKSIONEVE */
.section-title {{
    color: white;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5);
}}

/* PYETJET E SUGJERUARA */
div.stButton > button {{
    background: rgba(255,255,255,0.94);
    color: #34466e;
    border: 1px solid #dce2ee;
    border-radius: 13px;
    padding: 12px;
    min-height: 65px;
    transition: 0.2s;
}}

div.stButton > button:hover {{
    background: #e9edf6;
    border-color: #8294c1;
    color: #26365d;
}}

/* MESAZHET E CHAT-IT */
[data-testid="stChatMessage"] {{
    background: rgba(255,255,255,0.95);
    border: 1px solid rgba(255,255,255,0.5);
    border-radius: 16px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.08);
}}

/* FUSHA E PYETJES */
[data-testid="stChatInput"] {{
    background: white;
    border-radius: 15px;
}}

/* BURIMET */
div[data-testid="stExpander"] {{
    background: rgba(255,255,255,0.95);
    border: 1px solid #e3e8f0;
    border-radius: 12px;
}}

/* SIDEBAR */
[data-testid="stSidebar"] {{
    background: rgba(245,247,251,0.97);
}}

footer {{
    visibility: hidden;
}}

@media (max-width: 650px) {{
    .hero-title {{
        font-size: 25px;
    }}

    .hero-subtitle {{
        font-size: 12px;
    }}

    .block-container {{
        padding-top: 1rem;
    }}
}}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. HEADER – LOGOT DHE TITULLI
# ==========================================

logo_uni = ASSETS / "logo_universitetit.png"
logo_fe = ASSETS / "logo_fakultetit.png"

col1, col2, col3 = st.columns([1, 3, 1], vertical_alignment="center")

with col1:
    if logo_uni.exists():
        st.image(str(logo_uni), width=110)

with col2:
    st.markdown(
        """
        <div class="header-center">
            <div class="hero-title">FE CHATBOT</div>
            <div class="hero-subtitle">
                Asistenti Virtual i Fakultetit të Ekonomisë<br>
                Universiteti i Tiranës
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    if logo_fe.exists():
        st.image(str(logo_fe), width=150)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 4. FOTOJA DHE PREZANTIMI
# ==========================================

st.markdown("""
<div class="welcome-box">
    <h3>Mirë se vini në FE Chatbot! 🎓</h3>
    <p>
        Përshëndetje! Unë jam asistenti virtual i Fakultetit të Ekonomisë.
        Mund të më drejtoni pyetje rreth programeve të studimit,
        bursave, rregulloreve, tarifave dhe shërbimeve studentore.
    </p>
    <p>
        Përgjigjet bazohen në dokumentet dhe informacionet
        e ngarkuara nga Fakulteti i Ekonomisë.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 5. NGARKIMI I MODELEVE DHE FAISS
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
# 6. PROMPT-I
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
# 7. FUNKSIONI RAG
# ==========================================

def rag_chat(question, vectorstore, llm):

    greeting_words = [
        "pershendetje", "përshëndetje",
        "miredita", "mirëdita",
        "mirmengjes", "mirëmëngjes",
        "mirembrema", "mirëmbrëma",
        "tung", "hello", "hi"
    ]

    normalized_question = question.lower().strip()
    cleaned_question = normalized_question.strip("!.,? ")

    if cleaned_question in greeting_words:
        return {
            "answer": (
                "Përshëndetje! 😊 Mirë se vini në FE Chatbot! "
                "Jam asistenti virtual i Fakultetit të Ekonomisë, "
                "Universiteti i Tiranës. Si mund t'ju ndihmoj sot? "
                "Mund të më pyesni për programet e studimit, "
                "bursat, tarifat, rregulloret dhe shërbimet studentore."
            ),
            "sources": []
        }

    results_with_scores = vectorstore.similarity_search_with_score(
        question, k=5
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
# 8. SHFAQJA E BURIMEVE
# ==========================================

def display_sources(sources):

    if sources:
        with st.expander("📚 Shiko burimet e informacionit"):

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

# ==========================================
# 9. NGARKIMI I CHATBOT-IT
# ==========================================

try:
    vectorstore, llm = initialize_chatbot()

except Exception as e:
    st.error("Ndodhi një problem gjatë ngarkimit të chatbot-it.")
    st.exception(e)
    st.stop()

# ==========================================
# 10. HISTORIKU DHE SIDEBAR
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:

    st.title("💬 Biseda")

    st.write(
        "Asistenti virtual i Fakultetit të Ekonomisë."
    )

    if st.button("🗑️ Pastro bisedën", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("FE Chatbot | Universiteti i Tiranës")

# ==========================================
# 11. PYETJE TË SUGJERUARA
# ==========================================

st.markdown(
    '<div class="section-title">Me çfarë mund t’ju ndihmoj?</div>',
    unsafe_allow_html=True
)

suggestions = [
    "Cilat janë programet e studimit?",
    "Si mund të përfitoj bursë?",
    "Sa është tarifa e studimeve Master?"
]

columns = st.columns(3)

for i, suggestion in enumerate(suggestions):

    with columns[i]:

        if st.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

# ==========================================
# 12. SHFAQJA E HISTORIKUT
# ==========================================

st.markdown(
    '<div class="section-title">Biseda juaj</div>',
    unsafe_allow_html=True
)

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
    message["content"].replace("\\<br>", "\n").replace("<br>", "\n"),
    unsafe_allow_html=False
)

        if message["role"] == "assistant":
            display_sources(message.get("sources", []))

# ==========================================
# 13. MARRJA E PYETJES DHE PËRGJIGJES
# ==========================================

question = st.chat_input("Shkruani pyetjen tuaj këtu...")

if not question:
    question = st.session_state.pop("pending_question", None)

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

                answer = answer.replace("\\<br>", "<br>").replace("<br />", "<br>")

                st.markdown(answer, unsafe_allow_html=True)
                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    "Ndodhi një gabim gjatë përpunimit të pyetjes. "
                    "Ju lutem provoni përsëri."
                )

                st.exception(e)



