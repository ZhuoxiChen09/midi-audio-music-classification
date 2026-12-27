"""Convert literal-format submission predictions to a separate JSON file."""

import argparse
import ast
import json
from pathlib import Path


def to_json(source: str) -> str:
    tree = ast.parse(source.lstrip(" \t"), mode="eval")
    if not isinstance(tree.body, ast.Dict):
        raise ValueError("predictions must be a mapping")

    # Check paths and nested labels before literal_eval collapses duplicate keys.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        seen = set()
        for key in node.keys:
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                raise ValueError("prediction keys must be strings")
            if key.value in seen:
                raise ValueError(f"duplicate prediction key on line {key.lineno}")
            seen.add(key.value)

    return json.dumps(ast.literal_eval(tree), allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    try:
        content = to_json(args.source.read_text(encoding="utf-8"))
    except (SyntaxError, TypeError, ValueError) as exc:
        parser.error(f"invalid predictions: {exc}")

    try:
        with args.destination.open("x", encoding="utf-8") as file:
            file.write(content + "\n")
    except FileExistsError:
        parser.error(f"destination already exists: {args.destination}")


if __name__ == "__main__":
    main()
