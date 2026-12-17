from conftest import enviar, nova_conversa

import app as app_module


def test_intencao_pergunta_comum_nao_vira_tarefa():
    perguntas = [
        "Quais são as capitais do Nordeste?",
        "Escreva uma função recursiva em Python",
        "Pode criar um poema sobre o mar?",
        "Preciso determinar a derivada de x ao quadrado",
        "Vou de todo jeito amanhã",
    ]
    for p in perguntas:
        assert app_module._detect_intent(p) == "chat", p


def test_intencao_tarefa_e_documento():
    assert app_module._detect_intent("liste minhas tarefas") == "todo"
    assert app_module._detect_intent("adicione a tarefa estudar SQL amanhã") == "todo"
    assert app_module._detect_intent("resuma o e-book") == "doc"
    assert app_module._detect_intent("qual o contexto histórico disso?") == "chat"


def test_titulo_mantem_texto_depois_de_para():
    titulo = app_module._extract_title("adicione a tarefa ligar para o banco terça")
    assert titulo == "ligar para o banco"


def test_titulo_sem_sobras_de_data_e_hora():
    titulo = app_module._extract_title("adicione a tarefa ligar para o banco terça às 10h")
    assert titulo == "ligar para o banco"


def test_titulo_corta_prazo_depois_de_para():
    titulo = app_module._extract_title("adiar a tarefa estudar SQL para amanhã")
    assert titulo == "estudar sql"


def test_criar_e_concluir_tarefa_pelo_chat(client):
    c = nova_conversa(client)
    resposta = enviar(client, c, "crie a tarefa estudar SQL amanhã às 14h")
    assert "estudar sql" in resposta.lower()
    assert "criada" in resposta
    resposta = enviar(client, c, "concluir a tarefa estudar SQL")
    assert "concluída" in resposta
    assert client.get("/todo").json()["items"][0]["status"] == "concluida"


def test_tarefa_concluida_nao_pode_ser_alterada(client):
    tarefa = client.post("/todo", json={"title": "pagar conta"}).json()
    client.patch(f"/todo/{tarefa['id']}", json={"status": "concluida"})
    assert client.patch(f"/todo/{tarefa['id']}", json={"title": "outra"}).status_code == 409
    assert client.delete(f"/todo/{tarefa['id']}").status_code == 409


def test_nome_nao_vaza_entre_conversas(client):
    a = nova_conversa(client, "a")
    b = nova_conversa(client, "b")
    enviar(client, a, "Meu nome é Ana")
    assert "Ana" in enviar(client, a, "qual é meu nome?")
    assert "Ana" not in enviar(client, b, "qual é meu nome?")


def test_nome_volta_do_banco_depois_de_reiniciar(client):
    a = nova_conversa(client)
    enviar(client, a, "Meu nome é Ana")
    app_module.memory_cache.clear()
    app_module.GLOBAL_MEMORY.clear()
    assert "Ana" in enviar(client, a, "qual é meu nome?")


def test_titulo_so_com_espacos_e_recusado(client):
    assert client.post("/conversations", json={"title": "   "}).status_code == 422
    assert client.post("/conversations", json={"title": " ok "}).json()["title"] == "ok"


def test_stats_inclui_em_andamento(client):
    client.post("/todo", json={"title": "x", "status": "em_andamento"})
    c = nova_conversa(client)
    assert "Em andamento: 1" in enviar(client, c, "mostrar gráfico")
