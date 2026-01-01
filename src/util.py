import json
from langchain_core.documents import Document

def group_docs_by_id(docs: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = {}

    for doc in docs:
        pub_id = doc.metadata["source_id"]
        grouped.setdefault(pub_id, []).append(doc)

    return grouped

def load_json(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    return [Document(
        page_content=item["publication_description"],
        metadata= {
        "source_id": item["id"],
        "username": item["username"],
        "license": item["license"],
        "title": item["title"]
    }
    )
    for item in items]


