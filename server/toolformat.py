from __future__ import annotations

import re

_DSML = "｜DSML｜"
_XML_OPEN = re.compile(r"<function=[^>]*>")

def tool_format(source: str) -> str:
    if not isinstance(source, str) or not source:
        return "none"
    if _DSML in source:
        return "dsml"
    has_call = "<tool_call>" in source
    if has_call and _XML_OPEN.search(source) and "<parameter=" in source:
        return "xml"
    if has_call and ("tools" in source) and ('"name"' in source or "'name'" in source or "| tojson" in source or "|tojson" in source):
        return "json"
    if "tools" not in source and not has_call:
        return "none"
    return "other"

def thinking_tags(source: str) -> dict:
    src = source if isinstance(source, str) else ""
    return {"has_think_tags": "<think>" in src and "</think>" in src,
            "enable_thinking_switch": "enable_thinking" in src,
            "generation_prompt_opens_think": bool(re.search(r"add_generation_prompt.*?<think>", src, re.S))}
