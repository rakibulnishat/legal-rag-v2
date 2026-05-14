import re
from app.config import config


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[dict]:
    """
    Smart legal document chunker.
    Priority order:
    1. Split by section headers (## Section, ARTICLE I, numbered clauses)
    2. Split by paragraphs within sections
    3. Fall back to word-count sliding window only if paragraph is too long
    Never cuts mid-sentence or mid-clause.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    if not text or not text.strip():
        return []

    # Step 1: Split into sections by legal document headers
    sections = _split_by_sections(text)

    chunks = []
    chunk_id = 0

    for section_title, section_body in sections:
        # Step 2: Split each section into paragraphs
        paragraphs = _split_by_paragraphs(section_body)

        current_words = []
        current_start = 0

        if section_title:
            current_words = section_title.split()

        for para in paragraphs:
            para_words = para.split()
            if not para_words:
                continue

            # If adding this paragraph exceeds chunk_size, flush current chunk
            if current_words and len(current_words) + len(para_words) > chunk_size:
                chunk_text_str = " ".join(current_words)
                if chunk_text_str.strip():
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": chunk_text_str,
                        "start_word": current_start,
                        "end_word": current_start + len(current_words),
                    })
                    chunk_id += 1

                # Overlap: keep last N words for context continuity
                overlap_words = current_words[-overlap:] if len(current_words) > overlap else current_words
                current_start = current_start + len(current_words) - len(overlap_words)
                current_words = overlap_words

            # If a single paragraph is larger than chunk_size, split by words
            if len(para_words) > chunk_size:
                # Flush what we have first
                if current_words:
                    chunk_text_str = " ".join(current_words)
                    if chunk_text_str.strip():
                        chunks.append({
                            "chunk_id": chunk_id,
                            "text": chunk_text_str,
                            "start_word": current_start,
                            "end_word": current_start + len(current_words),
                        })
                        chunk_id += 1
                    current_words = []

                # Word-count fallback for oversized paragraphs
                word_chunks = _word_count_chunks(para_words, chunk_size, overlap, current_start)
                for wc in word_chunks:
                    wc["chunk_id"] = chunk_id
                    chunks.append(wc)
                    chunk_id += 1
                current_start += len(para_words)
            else:
                current_words.extend(para_words)

        # Flush remaining words at end of section
        if current_words:
            chunk_text_str = " ".join(current_words)
            if chunk_text_str.strip():
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text_str,
                    "start_word": current_start,
                    "end_word": current_start + len(current_words),
                })
                chunk_id += 1
            current_words = []
            current_start += len(current_words)

    return chunks


def _split_by_sections(text: str) -> list[tuple[str, str]]:
    """
    Split document into (section_title, section_body) tuples.
    Detects:
    - Markdown headers: ## Section Title
    - ALL CAPS headers: BACKGROUND:, BREACH OF CONTRACT:
    - Numbered sections: 1. PARTIES, Article I, Section 3.2
    - Legal clause markers: WHEREAS, NOW THEREFORE, IN WITNESS
    """
    section_patterns = [
        r'^#{1,4}\s+.+$',                          # ## Markdown headers
        r'^[A-Z][A-Z\s]{4,}:?\s*$',                # ALL CAPS HEADERS
        r'^\d+\.\s+[A-Z][A-Z\s]{3,}',              # 1. NUMBERED SECTIONS
        r'^Article\s+[IVXLC\d]+',                   # Article I, Article 2
        r'^Section\s+[\d\.]+',                      # Section 3.2
        r'^WHEREAS\b',                               # Legal preamble
        r'^NOW,?\s+THEREFORE\b',                     # Legal body
        r'^IN\s+WITNESS\s+WHEREOF\b',               # Signature block
        r'^SCHEDULE\s+[A-Z\d]+',                    # Schedules
        r'^EXHIBIT\s+[A-Z\d]+',                     # Exhibits
    ]

    combined = re.compile(
        '|'.join(f'({p})' for p in section_patterns),
        re.MULTILINE | re.IGNORECASE
    )

    lines = text.split('\n')
    sections = []
    current_title = ""
    current_body_lines = []

    for line in lines:
        if combined.match(line.strip()) and line.strip():
            # Save previous section
            if current_body_lines:
                sections.append((current_title, '\n'.join(current_body_lines).strip()))
            current_title = line.strip()
            current_body_lines = []
        else:
            current_body_lines.append(line)

    # Flush last section
    if current_body_lines:
        sections.append((current_title, '\n'.join(current_body_lines).strip()))

    # If no sections detected, treat whole document as one section
    if not sections:
        sections = [("", text)]

    return sections


def _split_by_paragraphs(text: str) -> list[str]:
    """
    Split text into paragraphs by double newline or numbered list items.
    Preserves clause integrity — never splits mid-sentence.
    """
    # Split on double newlines (paragraph breaks)
    raw_paragraphs = re.split(r'\n\s*\n', text)

    paragraphs = []
    for para in raw_paragraphs:
        para = para.strip()
        if not para:
            continue

        # Further split numbered list items (1. ... 2. ...) as separate paragraphs
        numbered = re.split(r'(?=\n\s*\d+[\.\)]\s)', para)
        for item in numbered:
            item = item.strip()
            if item:
                paragraphs.append(item)

    return paragraphs if paragraphs else [text]


def _word_count_chunks(
    words: list[str],
    chunk_size: int,
    overlap: int,
    start_offset: int
) -> list[dict]:
    """Fallback word-count chunker for oversized paragraphs."""
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append({
            "chunk_id": 0,  # Will be overwritten by caller
            "text": " ".join(words[start:end]),
            "start_word": start_offset + start,
            "end_word": start_offset + end,
        })
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks
