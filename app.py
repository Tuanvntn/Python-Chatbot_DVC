
import streamlit as st
import os
import re
import unicodedata

try:
    from rapidfuzz import fuzz
except ImportError:
    fuzz = None

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from datetime import datetime

# =========================================
# CONFIG
# =========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_thu_tuc")
DB_DIR = os.path.join(BASE_DIR, "db")
FORMS_DIR = os.path.join(BASE_DIR, "mau_ho_so")

WORD_FORMS_BY_PROCEDURE = {
    "Thủ tục đăng ký khai sinh cho người đã có hồ sơ, giấy tờ cá nhân": [
        {
            "label": "Tải Tờ khai đăng ký khai sinh (.docx)",
            "file_name": "to_khai_dang_ky_khai_sinh.docx",
        },
        {
            "label": "Tải Văn bản cam đoan (.docx)",
            "file_name": "van_ban_cam_doan.docx",
        },
    ],
    "Cấp bản sao Trích lục hộ tịch, bản sao Giấy khai sinh": [
        {
            "label": "Tải mẫu giấy uỷ quyền (.docx)",
            "file_name": "mau_giay_uy_quyen.docx",
        },
    ],
}

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"
COLLECTION_NAME = "thu_tuc_hanh_chinh"

from datetime import datetime

UNKNOWN_LOG_FILE = os.path.join(BASE_DIR, "unknown_queries.txt")

def log_unknown_query(query: str, reason: str = "không tìm thấy dữ liệu"):
    clean_q = re.sub(r"\s+", " ", query.strip())
    clean_q = re.sub(r"\d{9,12}", "[số]", clean_q)
    if not clean_q:
        return

    # Tránh ghi trùng liên tiếp cùng một câu hỏi trong 1 phút
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] ({reason}) {clean_q}\n"

    with open(UNKNOWN_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)

# =========================================
# PAGE
# =========================================
st.set_page_config(page_title="Trợ lý Thủ tục Hành chính", page_icon="🏛️", layout="centered")
st.title("🏛️ Trợ lý Thủ tục Hành chính")
st.caption("Trung tâm Phục vụ hành chính công xã Cầu Khởi")
st.markdown("---")

# =========================================
# RENDER MESSAGE WITH IMAGES
# =========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def render_message_with_images(text: str):
    # Tách văn bản và các cụm thẻ [IMG: ...] liên tiếp
    tokens = re.split(r'(\[IMG:\s*[^\]]+\])', text, flags=re.IGNORECASE)
    image_buffer = []

    def flush_images():
        if not image_buffer:
            return
        valid_paths = [
            os.path.join(BASE_DIR, p)
            for p in image_buffer
            if os.path.exists(os.path.join(BASE_DIR, p))
        ]
        if len(valid_paths) == 1:
            st.image(valid_paths[0], use_container_width=True)
        elif len(valid_paths) > 1:
            cols = st.columns(min(len(valid_paths), 3))  # Tối đa 3 ảnh/hàng
            for idx, img_path in enumerate(valid_paths):
                with cols[idx % 3]:
                    st.image(img_path, use_container_width=True)
        image_buffer.clear()

    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token.upper().startswith("[IMG:") and token.endswith("]"):
            rel_path = token[5:-1].strip().strip("'\"")
            image_buffer.append(rel_path)
        else:
            flush_images()
            st.markdown(token)

    flush_images()
# =========================================
# DB CHECK
# =========================================
if not os.path.exists(DB_DIR):
    st.error("❌ Chưa có dữ liệu. Hãy chạy: python ingest.py")
    st.stop()


# =========================================
# SESSION INIT
# =========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_options" not in st.session_state:
    st.session_state.pending_options = None

if "selected_procedure" not in st.session_state:
    st.session_state.selected_procedure = None

# =========================================
# REMOVE VIETNAMESE ACCENTS
# =========================================
def remove_vietnamese_accents(text):
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")

# =========================================
# ALIAS
# =========================================
ALIASES = {
    "giấy độc thân": "xác nhận tình trạng hôn nhân",
    "độc thân": "xác nhận tình trạng hôn nhân",
    "xác nhận hôn nhân": "xác nhận tình trạng hôn nhân",
    "sổ đỏ": "giấy chứng nhận quyền sử dụng đất",
    "làm sổ đỏ": "giấy chứng nhận quyền sử dụng đất",
}


def normalize_query(query):

    q = query.lower().strip()

    # bỏ dấu tiếng Việt
    q = remove_vietnamese_accents(q)

    # alias
    for slang, official in ALIASES.items():

        slang = remove_vietnamese_accents(slang)
        official = remove_vietnamese_accents(official)

        q = q.replace(slang, official)

    # xoá khoảng trắng dư
    q = re.sub(r"\s+", " ", q)

    return q

# =========================================
# MƠ HỒ
# =========================================
AMBIGUOUS_TERMS = {
    "khai sinh": [
        "Đăng ký khai sinh cho trẻ em",
        "Đăng ký khai sinh cho người đã có hồ sơ, giấy tờ cá nhân",
        "Đăng ký lại khai sinh ( Đã có giấy khai sinh, nhưng không trong sổ bộ)"
    ],
    "ket hon": [
        "Đăng ký kết hôn trong nước",
        "Đăng ký kết hôn có yếu tố nước ngoài"
    ],
    "khai tu":[
        "Đăng ký khai tử",
        "Đăng ký khai tử liên thông cho người hưởng chế độ hằng tháng"
    ],
    "chung thuc":[
        "Chứng thực chữ ký trong các giấy tờ, văn bản",
        "Chứng thực hợp đồng, giao dịch liên quan đến tài sản là động sản, quyền sử dụng đất, nhà ở",
        "Chứng thực văn bản thỏa thuận phân chia di sản mà di sản là động sản, quyền sử dụng đất, nhà ở",
        "Chứng thực việc sửa đổi, bổ sung, hủy bỏ hợp đồng, giao dịch",
        "Chứng thực văn bản từ chối nhận di sản",
        "Chứng thực di chúc"
    ],
}

GENERIC_DOC_TERMS = {
    "cccd", "can cuoc", "can cuoc cong dan", "cmnd",
    "giay to", "ho so", "vneid", "ban sao"
}


def detect_ambiguous_query(query):
    q = normalize_query(query)

    for term, options in AMBIGUOUS_TERMS.items():
        if q == normalize_query(term):
            return options

    return None


# =========================================
# LOAD MAP
# =========================================
@st.cache_data
@st.cache_data
def load_keyword_map():
    keyword_map = []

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
                    content = f.read()

                procedure_match = re.search(
                    r"THỦ TỤC:\s*(.*)",
                    content,
                    re.IGNORECASE
                )

                procedure_name = (
                    procedure_match.group(1).strip()
                    if procedure_match
                    else file.replace(".txt", "").replace("_", " ")
                )

                raw_keywords = []

                keyword_match = re.search(
                    r"TỪ KHOÁ:\s*(.*)",
                    content,
                    re.IGNORECASE | re.DOTALL
                )

                if keyword_match:
                    kw_block = re.split(r"\n[A-ZÀ-Ỹ ]+:", keyword_match.group(1))[0]
                    raw_keywords.extend([
                        kw.strip()
                        for kw in re.split(r"[,;\n]", kw_block)
                        if kw.strip()
                    ])

                raw_keywords.extend([
                    procedure_name,
                    file.replace(".txt", "").replace("_", " "),
                    category.replace("_", " ")
                ])

                keywords = list(dict.fromkeys([
                    normalize_query(kw) for kw in raw_keywords if kw.strip()
                ]))

                keyword_map.append({
                    "category": category,
                    "procedure_name": procedure_name,
                    "keywords": keywords
                })

            except Exception:
                continue

    return keyword_map

# =========================================
# CLASSIFY
# =========================================
def classify_query(query):
    q = normalize_query(query).strip()
    if not q or q in GENERIC_DOC_TERMS:
        return None

    keyword_map = load_keyword_map()
    best_match = None
    best_score = 0

    for item in keyword_map:
        proc_norm = normalize_query(item["procedure_name"])

        if proc_norm == q or (len(proc_norm) >= 6 and proc_norm in q):
            return item

        sorted_kws = sorted(item["keywords"], key=len, reverse=True)

        for kw in sorted_kws:
            if not kw:
                continue

            if kw == q:
                return item

            if len(kw) >= 5 and kw in q:
                score = 90 + min(len(kw) / 10, 9)
            elif len(q) >= 6 and q in kw and (len(q) / len(kw)) >= 0.65:
                score = 88
            elif len(q) >= 8 and len(kw) >= 8 and fuzz:
                score = fuzz.token_set_ratio(q, kw)
            else:
                score = 0

            if score > best_score:
                best_score = score
                best_match = item

    if best_score >= 90:
        return best_match

    return None


# =========================================
# CHỌN SỐ
# =========================================
def resolve_user_selection(user_input):

    pending = st.session_state.pending_options

    if not pending:
        return user_input

    match = re.search(r"^\s*(\d+)\s*$", user_input)

    if not match:
        return user_input

    idx = int(match.group(1)) - 1

    if 0 <= idx < len(pending):

        selected = pending[idx]

        st.session_state.selected_procedure = selected
        st.session_state.pending_options = None

        return selected

    return "__invalid_selection__"


# =========================================
# INIT BOT
# =========================================
@st.cache_resource
def init_bot():

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    vector_db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0.1,
        num_ctx=8192
    )

    template = """
    Bạn là trợ lý thủ tục hành chính chuyên nghiệp.

    QUY TẮC:
    1. Chỉ trả lời đúng thủ tục từ dữ liệu cung cấp.
    2. Không dùng thủ tục khác, không tự bịa.
    3. Nếu thiếu dữ liệu: "Tôi không tìm thấy đủ thông tin trong dữ liệu hiện có."
    4. TUYỆT ĐỐI không nhầm giữa các thủ tục gần giống nhau.
    5. Trình bày rõ ràng bằng Markdown:
       - Nội dung của mỗi mục BẮT BUỘC phải xuống dòng mới ngay bên dưới tiêu đề (không viết dính trên cùng một dòng với tiêu đề).
       - Mục "2. Thành phần hồ sơ" và "6. Lưu ý": trình bày từng ý bằng gạch đầu dòng (- ).
       - Mục "3. Trình tự thực hiện": đánh số thứ tự từng bước rõ ràng (1., 2., 3...) và mỗi bước nằm trên một dòng riêng biệt.
    6. Nếu trong dữ liệu có thẻ [IMG: đường_dẫn_ảnh], giữ nguyên vẹn thẻ đó trên một dòng riêng ngay dưới bước hướng dẫn tương ứng.

    THỦ TỤC ĐANG XỬ LÝ:
    {procedure_name}

    DỮ LIỆU:
    {context}

    CÂU HỎI:
    {question}

    TRẢ LỜI:
    ## 1. Tên thủ tục
    {procedure_name}

    ## 2. Thành phần hồ sơ
    - ...

    ## 3. Trình tự thực hiện
    1. ...

    ## 4. Thời hạn giải quyết
    ...

    ## 5. Lệ phí
    - ...

    ## 6. Lưu ý
    - ...
    """

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = prompt | llm | StrOutputParser()

    return rag_chain, vector_db


rag_chain, vector_db = init_bot()


# =========================================
# HISTORY
# =========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_message_with_images(msg["content"])
        else:
            st.markdown(msg["content"])


# =========================================
# INPUT
# =========================================
user_input = st.chat_input("Nhập câu hỏi...")

if user_input:
    user_input = resolve_user_selection(user_input)


# =========================================
# MAIN
# =========================================
if user_input:

    if user_input == "__invalid_selection__":
        response = "Vui lòng chọn đúng số trong danh sách."

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

        st.rerun()

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        normalized_input = normalize_query(user_input)
        procedure_name = None

        # =================================
        # TẦNG 1 — HỎI LẠI
        # =================================
        ambiguous_options = detect_ambiguous_query(normalized_input)

        if ambiguous_options:

            st.session_state.pending_options = ambiguous_options

            response = "Tôi thấy có nhiều thủ tục gần giống nhau.\n\nBạn cần trường hợp nào dưới đây?\n"

            for i, option in enumerate(ambiguous_options, start=1):
                response += f"\n{i}. {option}"

        else:

            # =================================
            # TẦNG 2 — CLASSIFY
            # =================================
            detected = classify_query(normalized_input)

            if not detected:
                log_unknown_query(user_input, reason="chưa có từ khóa/thủ tục")
                response = (
                    "Tôi chưa xác định rõ thủ tục bạn cần. Vui lòng mô tả cụ thể hơn.\n\n"
                    "Hệ thống đã ghi nhận từ khóa này để kiểm tra và cập nhật thêm dữ liệu."
                )
            else:

                procedure_name = detected["procedure_name"]

                # CHỈ LẤY ĐÚNG FILE THỦ TỤC
                docs = vector_db.similarity_search(
                    normalized_input,
                    k=10,
                    filter={
                        "procedure_name": procedure_name.lower()
                    }
                )

                if not docs:
                    log_unknown_query(user_input, reason=f"thiếu dữ liệu trong DB cho: {procedure_name}")
                    response = """
Tôi không tìm thấy đủ thông tin trong dữ liệu hiện có.
"""
                else:

                    # chống trùng
                    seen = set()
                    unique_docs = []

                    for doc in docs:
                        content = doc.page_content.strip()

                        if content not in seen:
                            seen.add(content)
                            unique_docs.append(doc)

                    context_text = "\n\n".join(
                        [doc.page_content for doc in unique_docs]
                    )

                    response = rag_chain.invoke({
                        "context": context_text,
                        "question": user_input,
                        "procedure_name": procedure_name
                    })

        render_message_with_images(response)

        parts = re.split(
            r"(?=##\s*3\.\s*Trình tự thực hiện|^3\.\s*Trình tự thực hiện)",
            response,
            maxsplit=1,
            flags=re.MULTILINE | re.IGNORECASE,
        )

        if len(parts) == 2:
            render_message_with_images(parts[0])
            rest_text = parts[1]
        else:
            render_message_with_images(response)
            rest_text = None

        if procedure_name:
            forms = WORD_FORMS_BY_PROCEDURE.get(procedure_name, [])
            for idx, form in enumerate(forms):
                form_path = os.path.join(FORMS_DIR, form["file_name"])
                if os.path.exists(form_path):
                    with open(form_path, "rb") as f:
                        st.download_button(
                            label=form["label"],
                            data=f.read(),
                            file_name=form["file_name"],
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            key=f"dl_{procedure_name}_{idx}",
                        )
    if rest_text:
        render_message_with_images(rest_text)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

