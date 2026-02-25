from dataclasses import dataclass


@dataclass
class Chunk:
    """A single text chunk extracted from a JSON document.

    Attributes:
        text: The chunk's text content, prefixed with its JSON path for context.
        index: Sequential position of this chunk within the document.
        section_type: The top-level JSON key this chunk was extracted from
                      (e.g., 'products', 'articles'), used for categorization.
    """

    text: str
    index: int
    section_type: str = "content"


def recursive_text_split(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into chunks using a hierarchy of natural separators.

    Tries separators in order of preference: double newline, single newline,
    sentence boundary, word boundary, then character-level. For each separator,
    accumulates parts until the chunk_size is exceeded, then starts a new chunk
    with overlap from the previous chunk's tail to preserve context across splits.

    Args:
        text: The input text to split.
        chunk_size: Maximum character length per chunk (default 1000).
        chunk_overlap: Number of overlapping characters between consecutive chunks (default 200).

    Returns:
        List of text chunks. Returns the original text as a single-element
        list if it's already within chunk_size.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            chunks: list[str] = []
            current = ""

            for part in parts:
                candidate = f"{current}{sep}{part}" if current else part
                if len(candidate) > chunk_size and current:
                    chunks.append(current.strip())
                    # Overlap: keep tail of current chunk
                    overlap_text = current[-chunk_overlap:] if len(current) > chunk_overlap else current
                    current = f"{overlap_text}{sep}{part}"
                else:
                    current = candidate

            if current.strip():
                chunks.append(current.strip())

            return chunks

    # Fallback: hard split by character
    chunks = []
    for i in range(0, len(text), chunk_size - chunk_overlap):
        chunk = text[i : i + chunk_size]
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks


def extract_text_from_json(data: dict | list, path: str = "") -> list[tuple[str, str]]:
    """Recursively walk a JSON structure and extract meaningful text fields.

    Traverses dicts and lists depth-first. Any string value longer than
    20 characters is considered meaningful text. Each extracted string
    is returned with its full JSON path (e.g., 'products[0].description')
    to preserve structural context when the text is later embedded.

    Args:
        data: The parsed JSON data (dict or list) to extract from.
        path: Current JSON path prefix (used internally during recursion).

    Returns:
        List of (json_path, text_content) tuples.
    """
    results: list[tuple[str, str]] = []

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            if isinstance(value, str) and len(value) > 20:
                results.append((current_path, value))
            elif isinstance(value, (dict, list)):
                results.extend(extract_text_from_json(value, current_path))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            current_path = f"{path}[{i}]"
            if isinstance(item, str) and len(item) > 20:
                results.append((current_path, item))
            elif isinstance(item, (dict, list)):
                results.extend(extract_text_from_json(item, current_path))

    return results


def chunk_json_data(
    data: dict | list,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    """Main entry point: convert a parsed JSON object into embeddable text chunks.

    Pipeline:
    1. extract_text_from_json() — recursively pulls out text fields with paths
    2. Prefix each text with its JSON path for structural context
    3. recursive_text_split() — splits long texts into sized chunks with overlap
    4. Assigns each chunk a section_type from the top-level JSON key

    Falls back to serializing the entire JSON as text if no meaningful
    text fields are found (e.g., a JSON of only numbers).

    Args:
        data: Parsed JSON content (dict or list).
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of Chunk objects ready for embedding.
    """
    text_segments = extract_text_from_json(data)

    if not text_segments:
        # Fallback: serialize the entire JSON as text
        import json
        full_text = json.dumps(data, indent=2, default=str)
        text_segments = [("root", full_text)]

    chunks: list[Chunk] = []
    chunk_index = 0

    for path, text in text_segments:
        prefixed_text = f"[{path}]: {text}"
        split_texts = recursive_text_split(prefixed_text, chunk_size, chunk_overlap)

        for split_text in split_texts:
            section_type = path.split(".")[0] if "." in path else path.split("[")[0] if "[" in path else "content"
            chunks.append(Chunk(
                text=split_text,
                index=chunk_index,
                section_type=section_type or "content",
            ))
            chunk_index += 1

    return chunks
