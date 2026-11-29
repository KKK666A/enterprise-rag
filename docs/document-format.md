# Preparing documents for upload

The upload endpoint accepts non-empty `.txt` files encoded as UTF-8. A UTF-8
byte-order mark is accepted. The filename is reduced to its final path segment,
must be no longer than 200 characters, and is stored as the source label for
every resulting chunk.

Files are limited to 200 KiB. The limit applies to the uploaded bytes, before
decoding or chunking.

## Paragraphs and chunks

The backend normalizes CRLF and CR line endings to LF, then treats one or more
blank lines (including lines containing only whitespace) as paragraph
boundaries. Leading and trailing whitespace is removed from each paragraph,
and empty paragraphs are discarded.

Each paragraph is split independently into chunks of at most 200 characters.
Adjacent chunks from the same long paragraph overlap by 30 characters; chunks
never overlap across a paragraph boundary. For example, a synthetic
450-character paragraph produces chunks covering character offsets `0:200`,
`170:370`, and `340:450`.

An upload is rejected if this process produces no chunks or more than 200
chunks. Because whitespace is trimmed from each emitted chunk, document
authors should use blank lines for meaningful paragraph boundaries rather than
for visual padding.

## Source names

The service rejects a filename already present in the knowledge base; uploads
do not replace existing documents. Rename the file only when it represents a
distinct source, since that name is shown with retrieval results.
