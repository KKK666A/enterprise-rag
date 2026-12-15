# Release preflight checklist

Use this checklist before making a deployment or publishing a repository snapshot. It is intentionally limited to checks that match the current demo implementation.

## Configuration and data

- [ ] Copy `backend/.env.example` to a local, untracked `backend/.env` and provide `EMBEDDING_API_KEY` and `EMBEDDING_MODEL`.
- [ ] Confirm `EMBEDDING_DIMENSIONS` matches both the embedding service request and the Milvus `vector` field. `backend/init_collection.py` checks an existing collection before changing anything, while `backend/app.py` checks the same dimension during startup.
- [ ] Confirm the configured `MILVUS_URL` and `MILVUS_TOKEN` point to the intended Milvus instance.
- [ ] Confirm the documents being uploaded may be sent to the configured external embedding service. Uploads are limited to UTF-8 TXT files of at most 200 KB; the backend stores their text and source name in Milvus.

## Backend and frontend

- [ ] Initialize the collection with `backend/init_collection.py` before starting the API. The service expects the `rag_test_v1` collection to exist.
- [ ] Run exactly one backend process. The BM25 index is kept in process memory, and the upload/query lock does not coordinate multiple workers.
- [ ] Start the frontend with `npm.cmd run dev` only for local development. Its Vite proxy targets `http://127.0.0.1:8000`; a deployed frontend needs an equivalent reverse-proxy configuration because the Vite proxy is development-only.
- [ ] Run `npm.cmd run build` and confirm the generated `frontend/dist` output is the artifact being served.

## Safety review

- [ ] Inspect `git status` and the staged file list for `.env`, credentials, database data, `frontend/node_modules`, and `frontend/dist` before publishing.
- [ ] Do not use `backend/milvus_demo.py` to populate a collection that already contains data. The normal guarded path is `init_collection.py`, followed by the API upload flow.
- [ ] If an import fails after the write begins, inspect Milvus before retrying. The application reports that a partial write may have occurred; it does not provide a rollback transaction.

These checks do not replace service-specific smoke tests or an evaluation of retrieval quality. They are a repository hygiene and configuration preflight for the current single-process demo.
