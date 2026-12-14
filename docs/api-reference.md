# API reference

The backend exposes the API under `/api`. During local development, the Vite
server proxies these paths from `http://127.0.0.1:5173` to the FastAPI service
at `http://127.0.0.1:8000`.

## `POST /api/documents`

Upload one document as `multipart/form-data` with a field named `file`.

The service accepts non-empty `.txt` files up to 200 KiB (204,800 bytes),
decodes UTF-8 including an optional UTF-8 BOM, and splits the content into at
most 200 chunks. The filename is used only as source metadata; directory
components are discarded. Existing documents with the same basename are
rejected rather than overwritten.

Example request using a synthetic document:

```bash
curl -F "file=@./sample-policy.txt" http://127.0.0.1:8000/api/documents
```

Successful response (`200`):

```json
{
  "filename": "sample-policy.txt",
  "chunks": 2,
  "total_chunks": 2,
  "message": "..."
}
```

`message` is informational text and may change with the service language.
`chunks` is the number added by this upload; `total_chunks` is the number
currently indexed across all documents.

Common failures return FastAPI's JSON error shape:

| Status | Condition |
| ---: | --- |
| 422 | The required multipart `file` field is missing |
| 400 | Missing/invalid `.txt` filename, filename longer than 200 characters, invalid UTF-8, or empty content |
| 409 | A document with the same basename already exists |
| 413 | File is larger than 200 KiB or produces more than 200 chunks |
| 502 | Embedding or Milvus work failed; the response intentionally omits the underlying exception |

For example, an error has this shape (the detail text is illustrative):

```json
{
  "detail": "document is empty"
}
```

## `POST /api/query`

Send JSON containing a non-blank `question` no longer than 200 characters.
Leading and trailing whitespace is removed before retrieval.

```json
{
  "question": "What is the synthetic sample policy?"
}
```

When the collection contains documents, a successful response has this shape:

```json
{
  "question": "What is the synthetic sample policy?",
  "answer": null,
  "sources": [
    {
      "id": 1,
      "text": "Synthetic policy text.",
      "source": "sample-policy.txt",
      "rrf_score": 0.0325,
      "bm25_rank": 2,
      "vector_rank": 1,
      "bm25_score": 0.4,
      "vector_score": 0.9
    }
  ]
}
```

The service recalls up to 10 results per retrieval route, fuses the BM25 and
vector rankings with reciprocal rank fusion, and returns at most 3 sources.
Missing route-specific ranks or scores are `null`. `answer` is currently
always `null`: this API returns source material and does not generate an LLM
answer.

An empty collection still returns `200`, with `sources: []` and a `message`
explaining that documents should be uploaded first. Blank questions return
`400`; embedding or Milvus failures return `502` with a generic detail.
