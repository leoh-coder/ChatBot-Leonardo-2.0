# ChatBot-Leonardo 2.0

Segundo projeto da série de chatbots com IA generativa (o primeiro é o ChatBot-Leonardo). Este tem
várias conversas salvas em banco, uma lista de tarefas que se controla escrevendo em português e
perguntas sobre documentos que você coloca na pasta. O backend é FastAPI com PostgreSQL, o chat usa Gemini via LangChain e o
frontend é HTML e JavaScript puro.

## O que faz

- **Chat geral** com o `gemini-2.5-flash`, com memória curta da conversa.
- **Várias conversas**: criar, renomear, apagar e alternar. O histórico fica no PostgreSQL.
- **Tarefas pelo chat**: criar, listar, concluir, editar e apagar. Entende datas como "hoje",
  "amanhã", "terça" e horários como "às 14h". Tarefa concluída não pode mais ser alterada.
- **Gráfico** do status das tarefas, desenhado no frontend com Canvas.
- **Perguntas sobre documentos**: os PDFs, TXT e MD de `Backend/data/docs` são divididos em
  trechos de cerca de 1000 caracteres, indexados com FAISS (embeddings do Gemini) e, a cada
  pergunta sobre documento, os 4 trechos mais parecidos vão como contexto para o modelo.

## Como o chat decide o que fazer

A mensagem vai para a lista de tarefas se tiver a palavra "tarefa", "tarefas" ou "to-do" (ou for
um pedido de gráfico, como "mostrar gráfico"). Vai para o documento se citar "pdf", "e-book",
"documento", "texto", "arquivo" ou "trecho". O resto vai direto para o modelo. Exemplos:

```
adicione a tarefa ligar para o banco terça às 10h
liste minhas tarefas
concluir a tarefa ligar para o banco
resuma o documento
```

A regra é simples de propósito e erra em alguns casos (por exemplo, uma pergunta qualquer que
contenha a palavra "texto" vai para o RAG). Ela não usa o modelo para classificar.

## Como rodar com Docker

Precisa de Docker com o plugin Compose (`docker compose`, com espaço) e de uma chave da API do
Gemini.

```bash
git clone https://github.com/leoh-coder/ChatBot-Leonardo-2.0.git
cd ChatBot-Leonardo-2.0
cp Backend/.env.example Backend/.env     # coloque sua chave em GEMINI_API_KEY
docker compose up --build
```

Frontend em http://127.0.0.1:5500 e API em http://127.0.0.1:8010/ping. Com a chave de exemplo
(`SUA_CHAVE_AQUI`) a API sobe, mas as respostas do chat falham e o RAG fica desligado; veja o log.

## Como rodar sem Docker

Use Python 3.11 (é o do Dockerfile; o `faiss-cpu` fixado no `requirements.txt` não tem pacote para
o 3.13).

```bash
docker run --name chatbot-postgres -e POSTGRES_USER=leonardo -e POSTGRES_PASSWORD=secret123 \
  -e POSTGRES_DB=ChatBot_Leonardo -p 5432:5432 -d postgres:16

cd Backend
cp .env.example .env     # troque o host do DATABASE_URL de "db" para "localhost" e coloque a chave
python3.11 -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8010
```

Em outro terminal, o frontend:

```bash
cd Frontend
python -m http.server 5500
```

## Testes

Os testes usam SQLite e um modelo de mentira, então não precisam de chave nem de Postgres.

```bash
cd Backend
pip install -r requirements-dev.txt
pytest
```

Cobrem a decisão entre chat, tarefa e documento, o título das tarefas, o nome do usuário por
conversa, a validação de títulos, as estatísticas e o RAG (divisão em trechos e cache do índice).
Não há teste com o Gemini de verdade.

## Variáveis do `.env`

| Variável | Para que serve |
|---|---|
| `GEMINI_API_KEY` | chave da API do Gemini (obrigatória) |
| `GEMINI_MODEL` | modelo do chat (`gemini-2.5-flash`) |
| `GEMINI_EMBEDDING_MODEL` | modelo de embeddings (`gemini-embedding-2`) |
| `DATABASE_URL` | conexão com o PostgreSQL |
| `RAG_DOCS_DIR`, `RAG_INDEX_DIR` | pasta dos documentos e do índice FAISS |
| `CORS_ORIGINS` | origens do frontend aceitas pela API, separadas por vírgula |

## Estrutura

```
docker-compose.yml
Backend/
  app.py            rotas, regras do chat e das tarefas
  db.py, models.py  banco
  tools/
    rag_text.py     leitura, divisão em trechos, índice e busca
    todo.py         regras das tarefas
  tests/
  data/docs/        documentos que o RAG lê
Frontend/           index.html, styles.css, app.js
```

## Limitações

- Não tem login e a API não tem autenticação. Serve para uso local; não publique como está.
- A senha do Postgres no `docker-compose.yml` é de desenvolvimento.
- O nome que o usuário diz ("meu nome é ...") é guardado por conversa, em memória, e recuperado
  do histórico do banco quando a API reinicia.
- O RAG foi testado só com um modelo de embeddings de mentira. Ele não foi executado contra a
  API real do Gemini depois da troca para `gemini-embedding-2`. Se a indexação falhar, a API
  continua de pé, sem RAG, e avisa no log.
- A pasta `Backend/data/docs` vem vazia. Coloque PDF, TXT ou MD de sua autoria ou de domínio
  público e reinicie a API; sem documentos o chat e as tarefas funcionam normalmente, só as
  perguntas sobre documento ficam sem contexto.

## Autor

Leonardo Henrique Ramos Ferreira · [GitHub](https://github.com/leoh-coder)
