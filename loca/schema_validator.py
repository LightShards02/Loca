"""JSON schema loading, extraction, and validation for LOCA structured output mode.

Used by the agent loop when ``--schema`` is supplied: the LLM response text is
parsed and validated before being returned as ``AgentResult.json_output``.

Three public functions:
- ``load_schema``   — load a schema from a file path or inline JSON string.
- ``extract_json``  — pull a JSON object out of an LLM text response.
- ``validate``      — run jsonschema validation and return error strings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def load_schema(source: str) -> dict:
    """Load a JSON schema from a file path or an inline JSON string.

    Detection order:
    1. If ``source`` names an existing file, read and parse it.
    2. Otherwise parse ``source`` directly as a JSON string.

    Args:
        source: A file path to a ``.json`` file, or a raw JSON object string.

    Returns:
        Parsed schema as a ``dict``.

    Raises:
        ValueError: If the source is neither a readable JSON file nor valid JSON,
                    or if the parsed value is not a JSON object (dict).
    """
    path = Path(source)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in schema file {path}: {exc}") from exc
    else:
        try:
            data = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"--schema value is neither a valid file path nor valid JSON: {exc}"
            ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Schema must be a JSON object, got {type(data).__name__}"
        )
    return data


def extract_json(text: str) -> dict | None:
    """Extract the first JSON object from an LLM text response.

    Handles the common cases where a model wraps its JSON in markdown code
    fences or adds prose before/after the object.

    Extraction order:
    1. JSON inside a `` ```json ... ``` `` or `` ``` ... ``` `` fence.
    2. The entire ``text`` parsed directly.
    3. The first ``{...}`` substring found by regex.

    Args:
        text: Raw text response from the LLM.

    Returns:
        Parsed ``dict``, or ``None`` if no valid JSON object could be found.
    """
    text = text.strip()

    # 1. Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            result = json.loads(candidate)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # 2. Parse the whole text
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # 3. Extract first {...} block
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        try:
            result = json.loads(brace_match.group())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    return None


def validate(data: dict | None, schema: dict) -> list[str]:
    """Validate ``data`` against a JSON schema.

    Uses ``jsonschema.Draft7Validator`` for broad schema compatibility.

    Args:
        data:   Parsed dict to validate. ``None`` means no JSON was found.
        schema: JSON Schema dict.

    Returns:
        Empty list if ``data`` is valid; list of human-readable error strings
        otherwise (one per schema violation).
    """
    import jsonschema  # lazy import — only needed in JSON mode

    if data is None:
        return ["Response did not contain a valid JSON object."]

    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    return [
        f"{'.'.join(str(p) for p in e.path) or '<root>'}: {e.message}"
        for e in errors
    ]
