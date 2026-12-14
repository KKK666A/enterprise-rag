# HTTP API

The FastAPI backend exposes two JSON-facing operations. The examples below use
synthetic policy text and assume the backend is running at
`http://127.0.0.1:8000`.

## Upload a document

`POST /api/documents` accepts one `multipart/form-data` field named `file`.
The file must be a non-empty UTF-8 (optionally UTF-8 BOM) `.txt` file no larger
than 200 KiB. Its basename may contain at most 200 characters. An upload is
split into chunks of up to 200 characters with a 30-character overlap; requests
that produce more than 200 chunks are rejected. Uploading a filename already
present in the knowledge base returns `409 Conflict` rather than replacing it.

```sh
curl -F "file=@synthetic-policy.txt;type=text/plain" \
  http://127.0.0.1:8000/api/documents
```

A successful response reports the stored filename, the number of new chunks,
and the total number of chunks in the collection:

```json
{
  "filename": "synthetic-policy.txt",
  "chunks": 2,
  "total_chunks": 7,
  "message": "导入成功，BM25 索引已刷新"
}
```

The exact `message` text is intended for display; clients should use the
structured fields for application logic.

## Query documents

`POST /api/query` accepts JSON with a `question` string of 1 to 200 characters.
Leading and trailing whitespace is removed before retrieval, and a
whitespace-only question is rejected.

```sh
curl -H "Content-Type: application/json" \
  -d '{"question":"How many synthetic leave days are available?"}' \
  http://127.0.0.1:8000/api/query
```

The `sources` array is already ordered by reciprocal rank fusion (RRF) and is
limited to three entries. A source can contain route-specific ranks or scores
set to `null` when it was found by only one retrieval route.

```json
{
  "question": "How many synthetic leave days are available?",
  "answer": null,
  "sources": [
    {
      "id": 42,
      "text": "Employees receive five synthetic leave days each year.",
      "source": "synthetic-policy.txt",
      "rrf_score": 0.03278688524590164,
      "bm25_rank": 1,
      "vector_rank": 1,
      "bm25_score": 0.75,
      "vector_score": 0.91
    }
  ]
}
```

When the collection is empty, the endpoint still returns `200 OK`, with
`answer` set to `null`, an empty `sources` array, and a display-oriented
`message`.

Validation failures use FastAPI's normal `4xx` responses. Failures while
calling the embedding service or Milvus are returned as `502 Bad Gateway` with
a generic `detail`; internal provider error text is not exposed.
