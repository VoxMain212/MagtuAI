"""Load the repository's versioned runtime contracts."""

import json
from pathlib import Path


class Contracts:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        manifest = json.loads((directory / "manifest.v1.json").read_text(encoding="utf-8"))
        self.paths = manifest["paths"]
        self.version = manifest["contract_version"]
        self.defaults = manifest["defaults"]
        schema = json.loads((directory / "schema.v1.json").read_text(encoding="utf-8"))
        self._definitions = schema["$defs"]

    def validator(self, name):
        from jsonschema import Draft202012Validator, FormatChecker

        return Draft202012Validator(
            self._inline(self._definitions[name]), format_checker=FormatChecker(),
        )

    def _inline(self, node):
        if isinstance(node, dict):
            if "$ref" in node:
                return self._inline(self._definitions[node["$ref"].rsplit("/", 1)[-1]])
            return {key: self._inline(value) for key, value in node.items()}
        if isinstance(node, list):
            return [self._inline(value) for value in node]
        return node
