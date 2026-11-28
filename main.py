import os
import re
import shutil

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# =========================================
# CONFIG
# =========================================
DATA_DIR = "./data_thu_tuc"
DB_DIR = "./db"

EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "thu_tuc_hanh_chinh"


# =========================================
# CLEAN TEXT
# =========================================
def clean_text(text):
    if not text:
        return ""

    text = text.replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# =========================================
# EXTRACT LINE BLOCK
# =========================================
def extract_section(content, section_names):
    if isinstance(section_names, str):
        section_names = [section_names]

    joined_names = "|".join(re.escape(name) for name in section_names)
    pattern = rf"(?:{joined_names}):\s*\n?(.*?)(?:\n[A-ZÀ-Ỹ ]+:|$)"
    match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)

    if match:
        return match.group(1).strip()

    return ""


# =========================================
# EXTRACT METADATA
# =========================================
def extract_metadata_from_text(content, file_name, category, file_path):

    content = clean_text(content)

    procedure_name = (
        file_name.replace(".txt", "")
        .replace("_", " ")
        .strip()
        .lower()
    )

    extracted_procedure = extract_section(
        content,
        "THỦ TỤC"
    )

    if extracted_procedure:
        procedure_name = extracted_procedure.lower()

    raw_keywords = extract_section(
        content,
        ["TỪ KHÓA", "TỪ KHOÁ", "TU KHOA"]
    )

    keywords = []

    if raw_keywords:
        keywords = [
            kw.strip().lower()
            for kw in re.split(r"[,;]", raw_keywords)
            if kw.strip()
        ]

    # NEW
    case_description = extract_section(
        content,
        "TRƯỜNG HỢP"
    )

    classification_question = extract_section(
        content,
        "CÂU HỎI PHÂN LOẠI"
    )

    auto_keywords = [
        procedure_name,
        file_name.replace(".txt", "").replace("_", " ").lower(),
        category.replace("_", " ").lower()
    ]

    for kw in auto_keywords:
        if kw and kw not in keywords:
            keywords.append(kw)

    keywords = list(dict.fromkeys(keywords))

    image_paths = [
        m.strip()
        for m in re.findall(r"\[IMG:\s*(.*?)\]", content)
        if m.strip()
    ]
    return {
        "procedure_type": category.lower(),
        "procedure_name": procedure_name,
        "keywords": ", ".join(keywords),
        "case_description": case_description,
        "classification_question": classification_question,
        "source": file_name,
        "source_path": file_path,
        "full_category": category.replace("_", " ").title(),
        "images": ", ".join(image_paths),
        "has_images": len(image_paths) > 0
    }


# =========================================
# INGEST
# =========================================
def ingest_data(force_rebuild=True):

    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL
    )

    all_chunks = []

    if force_rebuild and os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)

    if not os.path.exists(DATA_DIR):
        print(f"❌ Không tìm thấy {DATA_DIR}")
        return

    for category in sorted(os.listdir(DATA_DIR)):

        cat_path = os.path.join(DATA_DIR, category)

        if not os.path.isdir(cat_path):
            continue

        print(f"\n📁 {category}")

        for file in sorted(os.listdir(cat_path)):

            if not file.endswith(".txt"):
                continue

            file_path = os.path.join(cat_path, file)

            try:

                loader = TextLoader(
                    file_path,
                    encoding="utf-8",
                    autodetect_encoding=True
                )

                documents = loader.load()

                if not documents:
                    continue

                raw_content = clean_text(
                    documents[0].page_content
                )

                metadata = extract_metadata_from_text(
                    raw_content,
                    file,
                    category,
                    file_path
                )

                for doc in documents:
                    doc.page_content = clean_text(
                        doc.page_content
                    )

                    doc.metadata.update(metadata)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1200,
                    chunk_overlap=200,
                    separators=[
                        "\n\n\n",
                        "\n\n",
                        "\nTHỦ TỤC:",
                        "\nTỪ KHÓA:",
                        "\nTRƯỜNG HỢP",
                        "\nCÂU HỎI PHÂN LOẠI",
                        "\nTHÀNH PHẦN HỒ SƠ:",
                        "\nTRÌNH TỰ THỰC HIỆN:",
                        "\nTHỜI HẠN:",
                        "\nLỆ PHÍ:",
                        "\nLƯU Ý:",
                        "\n",
                        ". ",
                        " "
                    ],
                    keep_separator=True
                )

                chunks = splitter.split_documents(
                    documents
                )

                for i, chunk in enumerate(chunks):
                    chunk.metadata["chunk_id"] = i + 1
                    chunk.metadata["total_chunks"] = len(chunks)

                all_chunks.extend(chunks)

                print(
                    f"✓ {file} → {len(chunks)} chunks"
                )

            except Exception as e:
                print(f"❌ {file}: {e}")

    if not all_chunks:
        print("❌ Không có dữ liệu")
        return

    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME
    )

    print("\n✅ INGEST HOÀN TẤT")


if __name__ == "__main__":
    ingest_data(force_rebuild=True)