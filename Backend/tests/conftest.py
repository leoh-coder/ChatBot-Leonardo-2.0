import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/teste.db"
os.environ["GEMINI_API_KEY"] = "chave-de-teste"
os.environ["RAG_DOCS_DIR"] = str(Path(_tmp) / "docs")
os.environ["RAG_INDEX_DIR"] = str(Path(_tmp) / "indice")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

import app as app_module
from db import Base, engine


class _Resposta:
    def __init__(self, content):
        self.content = content


@pytest.fixture()
def client(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    app_module.memory_cache.clear()
    app_module.GLOBAL_MEMORY.clear()

    class _LLM:
        def invoke(self, mensagens):
            return _Resposta("resposta do modelo")

    monkeypatch.setattr(app_module, "llm", _LLM())
    with TestClient(app_module.app) as c:
        yield c


def nova_conversa(client, titulo="teste"):
    return client.post("/conversations", json={"title": titulo}).json()["id"]


def enviar(client, conversa, texto):
    r = client.post("/chat/send", json={"conversation_id": conversa, "text": texto})
    assert r.status_code == 200, r.text
    return r.json()["reply"]
