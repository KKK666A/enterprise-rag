# Embedding configuration reference

The backend reads embedding settings from `backend/.env`. Start by copying
`backend/.env.example` and fill in the required values:

```powershell
Copy-Item backend/.env.example backend/.env
```

| Variable | Required | Current behavior |
| --- | --- | --- |
| `EMBEDDING_API_KEY` | Yes | Passed to DashScope for every document and query embedding request. |
| `EMBEDDING_BASE_URL` | No | DashScope API root; defaults to `https://dashscope.aliyuncs.com/api/v1`. A trailing slash is removed before use. |
| `EMBEDDING_MODEL` | Yes | Model name passed to the embedding service. |
| `EMBEDDING_DIMENSIONS` | No | Requested vector dimension; defaults to `1152`. |
| `MILVUS_URL` | No | Milvus connection URI; defaults to `http://127.0.0.1:19530`. |
| `MILVUS_TOKEN` | No | Milvus token; defaults to an empty value. |

## Keep the dimension consistent

`EMBEDDING_DIMENSIONS` is used both when creating a new collection and when
requesting embeddings. On startup, the API compares that value with the
existing collection's `vector` field and refuses to start if they differ.
Changing the embedding model or dimension therefore requires a compatible
collection migration before restarting the API; do not mix vectors produced
with different dimensions in the same collection.

The initializer is safe to rerun: it creates the `rag_test_v1` collection only
when it is absent. If the collection already exists, it checks the vector
dimension and leaves existing data unchanged.

## Request behavior and verification

Document embeddings are requested in batches of 10 chunks. A query performs a
single query-embedding request. The embedding client validates that the service
returns one vector per input, preserves the response order using each returned
`index`, and checks every vector's dimension before data is written or searched.

The repository does not include credentials or a local embedding stub, so a
real upload or query requires access to the configured embedding service. The
collection initializer itself does not call the embedding service and can be
used to validate the Milvus-side dimension setting independently:

```powershell
cd backend
.\.venv\Scripts\python.exe init_collection.py
```
