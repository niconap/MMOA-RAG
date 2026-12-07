import re

def parse_selection(text, document_count=10):
    blocks = []
    current = []

    for raw in text.splitlines():
        line = raw.strip().replace("**", "").strip("`").strip()
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)
        line = line.rstrip(".,;").strip()

        is_list = re.fullmatch(
            r"Document\s*\d+"
            r"(?:(?:\s*[,;]\s*(?:and\s+)?|\s+and\s+)"
            r"Document\s*\d+)*",
            line,
            flags=re.I,
        )

        if is_list:
            current.extend(
                int(i) for i in re.findall(r"Document\s*(\d+)", line, re.I)
            )
        elif current:
            blocks.append(list(dict.fromkeys(current)))
            current = []

    if current:
        blocks.append(list(dict.fromkeys(current)))

    if not blocks:
        return [], "no_standalone_selection"

    # Multiple differently ordered lists with the same IDs are equivalent.
    if len({tuple(sorted(block)) for block in blocks}) > 1:
        return [], "ambiguous_selection"

    selected = blocks[-1]
    if any(i < 0 or i >= document_count for i in selected):
        return [], "invalid_document_id"

    return selected, "ok"
