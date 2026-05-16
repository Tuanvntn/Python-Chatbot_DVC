import streamlit as st
import os
import re
from datetime import datetime
# streamlit run app.py   chay code
try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =========================================
# CONFIG
# =========================================
DATA_DIR = "./data_thu_tuc"
DB_DIR = "./db"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"

COLLECTION_NAME = "thu_tuc_hanh_chinh"


# =========================================
# PAGE
# =========================================
st.set_page_config(
    page_title="Trợ lý Thủ tục Hành chính",
    page_icon="🏛️",
    layout="centered"
)

st.title("🏛️ Trợ lý Thủ tục Hành chính")
st.markdown("---")


# =========================================
# DB CHECK
# =========================================
if not os.path.exists(DB_DIR):
    st.error("❌ Chưa có dữ liệu. Hãy chạy: python ingest.py")
    st.stop()


# =========================================
# ALIAS
# =========================================
ALIASES = {
    "giấy độc thân": "xác nhận tình trạng hôn nhân",
    "sổ đỏ": "giấy chứng nhận quyền sử dụng đất",
}


def normalize_query(query):
    q = query.lower().strip()

    for slang, official in ALIASES.items():
        q = q.replace(slang, official)

    return q


# =========================================
# CACHE KEYWORD MAP
# =========================================
@st.cache_data
def load_keyword_map():

    keyword_map = []

    if not os.path.exists(DATA_DIR):
        return keyword_map

    for category in os.listdir(DATA_DIR):

        cat_path = os.path.join(DATA_DIR, category)

        if not os.path.isdir(cat_path):
            continue

        for file in os.listdir(cat_path):

            if not file.endswith(".txt"):
                continue

            file_path = os.path.join(cat_path, file)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read().lower()

                keywords = []

                match = re.search(
                    r"từ khóa:\s*\n?(.*)",
                    content,
                    re.IGNORECASE
                )

                if match:
                    keywords.extend([
                        kw.strip()
                        for kw in re.split(
                            r"[,;]",
                            match.group(1)
                        )
                        if kw.strip()
                    ])

                file_name = (
                    file.replace(".txt", "")
                    .replace("_", " ")
                    .lower()
                )

                keywords.append(file_name)

                keyword_map.append({
                    "category": category,
                    "keywords": keywords
                })

            except:
                continue

    return keyword_map


# =========================================
# CLASSIFY
# =========================================
def classify_query(query):

    q = normalize_query(query)

    keyword_map = load_keyword_map()

    best_match = None
    best_score = 0

    for item in keyword_map:

        for kw in item["keywords"]:

            if kw in q:
                return item["category"]

            if fuzz:
                score = fuzz.partial_ratio(
                    q,
                    kw
                )

                if score > best_score:
                    best_score = score
                    best_match = item["category"]

    if best_score >= 85:
        return best_match

    return "khac"


# =========================================
# INIT BOT
# =========================================
@st.cache_resource
def init_bot():

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL
    )

    vector_db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.1
    )

    template = """
    Bạn là trợ lý thủ tục hành chính chuyên nghiệp.

    NHIỆM VỤ:
    1. Phân tích câu hỏi của người dân để xác định đúng thủ tục.
    2. Chỉ sử dụng thông tin có trong DỮ LIỆU được cung cấp.
    3. Không tự suy diễn, không tự thêm lệ phí, hồ sơ, thời hạn.
    4. Nếu dữ liệu không đủ:
       - Ghi rõ: "Tôi không tìm thấy đủ thông tin trong dữ liệu hiện có."
    5. Nếu người dân hỏi mơ hồ:
       - Hỏi lại ngắn gọn để làm rõ.
    6. Trả lời dễ hiểu, đúng chuẩn cán bộ hướng dẫn.

    ƯU TIÊN:
    - Hiểu cách nói dân dã (ví dụ: giấy độc thân = xác nhận tình trạng hôn nhân)
    - Nếu có nhiều thủ tục tương tự, chọn thủ tục phù hợp nhất theo ngữ cảnh.

    TRẢ LỜI THEO ĐÚNG MẪU:

    ## 1. Tên thủ tục
    ## 2. Thành phần hồ sơ
    ## 3. Trình tự thực hiện
    ## 4. Thời hạn giải quyết
    ## 5. Lệ phí
    ## 6. Lưu ý

    DỮ LIỆU:
    {context}

    CÂU HỎI:
    {question}

    TRẢ LỜI:
    """

    prompt = ChatPromptTemplate.from_template(
        template
    )

    rag_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, vector_db


rag_chain, vector_db = init_bot()


# =========================================
# SESSION
# =========================================
if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================
# HISTORY
# =========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# =========================================
# INPUT
# =========================================
user_input = st.chat_input(
    "Nhập câu hỏi..."
)


# =========================================
# CHAT
# =========================================
if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        normalized_input = normalize_query(
            user_input
        )

        detected_type = classify_query(
            normalized_input
        )

        if detected_type != "khac":

            docs = vector_db.similarity_search(
                normalized_input,
                k=6,
                filter={
                    "procedure_type": detected_type
                }
            )

        else:

            docs = vector_db.similarity_search(
                normalized_input,
                k=6
            )

        if not docs:

            response = """
Không tìm thấy dữ liệu phù hợp.

Vui lòng liên hệ Bộ phận Một cửa để được hướng dẫn.
"""

        else:

            context_text = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            response = rag_chain.invoke({
                "context": context_text,
                "question": user_input
            })

        st.markdown(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })