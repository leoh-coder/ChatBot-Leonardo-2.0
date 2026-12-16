import numpy as np

from tools import rag_text


def test_divide_texto_longo_em_varios_trechos():
    texto = " ".join(f"palavra{i}" for i in range(1200))
    trechos = rag_text.dividir_em_trechos(texto, tamanho=500, sobreposicao=80)
    assert len(trechos) > 5
    assert all(len(t) <= 500 for t in trechos)
    assert set(texto.split()) == {w for t in trechos for w in t.split()}


def test_texto_curto_vira_um_trecho_so():
    assert rag_text.dividir_em_trechos("um texto curto") == ["um texto curto"]
    assert rag_text.dividir_em_trechos("   ") == []


class _Embedder:
    chamadas = 0

    def embed_documents(self, textos):
        _Embedder.chamadas += 1
        return [self._vetor(t) for t in textos]

    def embed_query(self, texto):
        return self._vetor(texto)

    @staticmethod
    def _vetor(texto):
        v = np.zeros(8, dtype="float32")
        for palavra in texto.lower().split():
            v[hash(palavra) % 8] += 1
        return v.tolist()


def test_indice_e_busca_e_nao_recalcula(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_text, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(rag_text, "INDEX_FILE", tmp_path / "index.faiss")
    monkeypatch.setattr(rag_text, "META_FILE", tmp_path / "meta.pkl")
    monkeypatch.setattr(rag_text, "_get_embedder", lambda: _Embedder())
    _Embedder.chamadas = 0
    docs = [{"id": "a", "title": "doc", "text": " ".join(f"termo{i}" for i in range(600))}]

    _, meta = rag_text.build_or_load_index(docs)
    assert len(meta) > 1
    assert _Embedder.chamadas == 1

    rag_text.build_or_load_index(docs)
    assert _Embedder.chamadas == 1

    docs[0]["text"] += " novidade"
    rag_text.build_or_load_index(docs)
    assert _Embedder.chamadas == 2

    achados = rag_text.buscar("termo10", k=2)
    assert len(achados) == 2
    assert all(len(a["trecho"]) <= rag_text.CHUNK_SIZE for a in achados)
