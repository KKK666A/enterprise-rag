# Standalone backend scripts

The backend contains two small scripts that are useful for learning, but they
are not part of the normal application startup path.

## Normal local flow

Use `init_collection.py` to create the empty `rag_test_v1` collection, then
start the API with Uvicorn. The API's lifespan loads `backend/.env`, creates
the service, checks the collection's vector dimension, and builds the in-memory
BM25 index. Upload documents through `POST /api/documents` or the frontend so
the API can embed, store, and index them together.

## Learning scripts

- `text.py` sends two short, synthetic text strings and one synthetic question
  to the configured embedding service. It only prints vector counts and a
  small prefix of the first vector; it does not write to Milvus.
- `milvus_demo.py` reads `backend/data.txt`, embeds its paragraphs, and
  upserts them into `rag_test_v1`. It assigns IDs starting at 1 and uses
  `upsert`, so running it against an existing collection can replace rows with
  matching IDs. It also does not build the API's BM25 index.

Do not use either learning script as a production ingestion job. For a clean
local demonstration, use a disposable Milvus collection and synthetic content
such as `Example policy text for testing.` rather than confidential documents.
