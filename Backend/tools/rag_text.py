from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pickle
from langchain_google_genai import GoogleGenerativeAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

def _env(name: str, default: Optional[str] = None) -> str:
    return os.getenv(name) or os.getenv(name.lower()) or (default or "")

INDEX_DIR = Path(_env("RAG_INDEX_DIR", str(DATA_DIR / ".faiss_text")))
INDEX_FILE = INDEX_DIR / "index.faiss"
META_FILE = INDEX_DIR / "meta.pkl"
DOCS_DIR = Path(_env("RAG_DOCS_DIR", str(DATA_DIR / "docs")))
DOC_EXTS = {".txt", ".md", ".pdf"}
EMBEDDING_MODEL = _env("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

_INDEX: Optional[faiss.Index] = None
_META: List[Dict[str, Any]] = []

_HAS_PYMUPDF = False
try:
    import fitz
    _HAS_PYMUPDF = True
except Exception:
    _HAS_PYMUPDF = False


def _get_embedder() -> GoogleGenerativeAIEmbeddings:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Defina GEMINI_API_KEY para usar o RAG")
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


def _read_txt_md(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="ignore").strip()


def _read_pdf(path: Path) -> str:
    if not _HAS_PYMUPDF:
        return ""
    try:
        text_parts: List[str] = []
        with fitz.open(str(path)) as doc:
            for page in doc:
                text_parts.append(page.get_text("text"))
        return "\n".join(text_parts).strip()
    except Exception:
        return ""


def carregar_docs(pasta: Optional[str] = None) -> List[Dict[str, str]]:
    base = Path(pasta) if pasta else DOCS_DIR
    docs: List[Dict[str, str]] = []
    if not base.exists():
        print(f"RAG: pasta de docs não existe: {base}")
        return docs

    total_arquivos = 0
    lidos = 0

    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in DOC_EXTS:
            continue
        total_arquivos += 1

        text = ""
        if ext in {".txt", ".md"}:
            text = _read_txt_md(path)
        elif ext == ".pdf":
            text = _read_pdf(path)

        text = (text or "").strip()
        if not text:
            continue

        docs.append(
            {
                "id": str(path.resolve()),
                "title": path.stem,
                "text": text,
            }
        )
        lidos += 1

    print(f"RAG: docs encontrados={total_arquivos}, lidos={lidos}")
    return docs


def dividir_em_trechos(texto: str, tamanho: int = CHUNK_SIZE, sobreposicao: int = CHUNK_OVERLAP) -> List[str]:
    texto = " ".join((texto or "").split())
    if not texto:
        return []
    if len(texto) <= tamanho:
        return [texto]
    trechos: List[str] = []
    inicio = 0
    while inicio < len(texto):
        fim = min(inicio + tamanho, len(texto))
        if fim < len(texto):
            corte = texto.rfind(" ", inicio + tamanho // 2, fim)
            if corte != -1:
                fim = corte
        trechos.append(texto[inicio:fim].strip())
        if fim >= len(texto):
            break
        inicio = max(fim - sobreposicao, inicio + 1)
        espaco = texto.find(" ", inicio)
        if espaco != -1 and espaco < fim:
            inicio = espaco + 1
    return trechos


def _assinatura(docs: List[Dict[str, str]]) -> str:
    h = hashlib.sha256()
    h.update(EMBEDDING_MODEL.encode())
    h.update(f"{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode())
    for item in docs:
        h.update(item["id"].encode())
        h.update(hashlib.sha256(item["text"].encode()).digest())
    return h.hexdigest()


def _save_index(index: faiss.Index, meta: List[Dict[str, Any]], assinatura: str = "") -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with META_FILE.open("wb") as fh:
        pickle.dump({"assinatura": assinatura, "trechos": meta}, fh)


def _load_index() -> Tuple[Optional[faiss.Index], List[Dict[str, Any]], str]:
    if not INDEX_FILE.exists() or not META_FILE.exists():
        return None, [], ""
    index = faiss.read_index(str(INDEX_FILE))
    with META_FILE.open("rb") as fh:
        salvo = pickle.load(fh)
    if not isinstance(salvo, dict):
        return None, [], ""
    return index, salvo.get("trechos", []), salvo.get("assinatura", "")


def build_or_load_index(
    docs: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Optional[faiss.Index], List[Dict[str, Any]]]:
    global _INDEX, _META
    docs = [d for d in (docs or []) if d.get("text")]

    index, meta, assinatura_salva = _load_index()
    if docs and index is not None and assinatura_salva == _assinatura(docs):
        _INDEX, _META = index, meta
        print(f"RAG: indice atualizado, {len(meta)} trechos (sem recalcular)")
        return index, meta

    if docs:
        trechos: List[Dict[str, Any]] = []
        for item in docs:
            for texto in dividir_em_trechos(item["text"]):
                trechos.append({"title": item["title"], "source": item["id"], "text": texto})
        embedder = _get_embedder()
        embeddings = embedder.embed_documents([t["text"] for t in trechos])
        array = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(array)
        novo = faiss.IndexFlatIP(array.shape[1])
        novo.add(array)
        _save_index(novo, trechos, _assinatura(docs))
        _INDEX, _META = novo, trechos
        print(f"RAG: {len(docs)} docs, {len(trechos)} trechos indexados")
        return novo, trechos

    _INDEX, _META = index, meta
    print(f"RAG: indice carregado, {len(meta)} trechos" if index else "RAG: sem docs")
    return index, meta


def _ensure_index() -> bool:
    global _INDEX, _META
    if _INDEX is not None:
        return True
    index, meta, _ = _load_index()
    if not index:
        return False
    _INDEX, _META = index, meta
    return True


def buscar(query: str, k: int = 4) -> List[Dict[str, Any]]:
    if not query or not _ensure_index():
        return []

    embedder = _get_embedder()
    vetor = np.array([embedder.embed_query(query)], dtype="float32")
    faiss.normalize_L2(vetor)
    k_value = min(k, len(_META)) or 1
    scores, indices = _INDEX.search(vetor, k_value)
    resultados: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(_META):
            continue
        meta = _META[idx]
        trecho = " ".join((meta.get("text") or "").split())
        resultados.append(
            {
                "title": meta.get("title", "sem título"),
                "trecho": trecho,
                "score": float(score),
            }
        )
    return resultados


def contexto_curto(query: str, k: int = 4) -> str:
    resultados = buscar(query, k=k)
    if not resultados:
        return ""
    partes = [f"[{item['title']}] {item['trecho']}" for item in resultados]
    return "\n\n".join(partes)
