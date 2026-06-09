import uuid


def uid(prefix: str = "id") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(filter(None, parts))
    if isinstance(content, dict):
        return content.get("text", str(content))
    return str(content) if content else ""
