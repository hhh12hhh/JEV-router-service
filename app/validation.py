from __future__ import annotations

import json
from typing import Any


MAX_QUESTIONS = 64
MAX_CHOICES = 255
MAX_SCORE_LEVELS = 10
MAX_INSTRUCTIONS_CHARS = 20_000
SUPPORTED_TYPES = {"choice", "noul", "score"}


class QuestionValidationError(ValueError):
    pass


def serialized_size(value: Any) -> int:
    return len(
        json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    )


def validate_questions(questions: Any) -> dict[str, dict[str, Any]]:
    """Validate a TypeSafe System One ``questions`` object.

    The gateway accepts the union supported by all three backends: at most 64
    questions, 255 choice labels, 10 score levels.  Backends with narrower
    limits (for example JEV-27B's six score levels) surface their own error as
    a 502 instead of silently truncating.
    """

    if not isinstance(questions, dict) or not questions:
        raise QuestionValidationError("questions must be a non-empty object")
    if len(questions) > MAX_QUESTIONS:
        raise QuestionValidationError(
            f"questions must contain at most {MAX_QUESTIONS} entries"
        )

    normalized: dict[str, dict[str, Any]] = {}
    for raw_name, raw_question in questions.items():
        name = str(raw_name).strip()
        if not name:
            raise QuestionValidationError("question names must not be empty")
        if not isinstance(raw_question, dict):
            raise QuestionValidationError(f"question {name!r} must be an object")

        kind = str(raw_question.get("type", "")).strip().lower()
        if kind not in SUPPORTED_TYPES:
            raise QuestionValidationError(
                f"question {name!r} has unsupported type {kind!r}; "
                f"expected one of {sorted(SUPPORTED_TYPES)}"
            )
        instructions = raw_question.get("instructions")
        if instructions is None:
            instructions = ""
        elif not isinstance(instructions, str):
            instructions = json.dumps(instructions, ensure_ascii=False, default=str)
        instructions = instructions.strip()
        if len(instructions) > MAX_INSTRUCTIONS_CHARS:
            raise QuestionValidationError(
                f"question {name!r} instructions exceed "
                f"{MAX_INSTRUCTIONS_CHARS} characters"
            )
        if not instructions:
            instructions = {
                "choice": "Select the most appropriate option for the state.",
                "score": "Rate the state on the given scale.",
                "noul": "Is this statement true for the state?",
            }[kind]

        question = dict(raw_question)
        question["type"] = kind
        question["instructions"] = instructions

        criteria = question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, dict) or len(criteria) < 1:
                raise QuestionValidationError(
                    f"choice question {name!r} requires at least one criterion"
                )
            if len(criteria) > MAX_CHOICES:
                raise QuestionValidationError(
                    f"choice question {name!r} has more than {MAX_CHOICES} criteria"
                )
            for label, description in criteria.items():
                if not str(label).strip():
                    raise QuestionValidationError(
                        f"choice question {name!r} has an empty criterion name"
                    )
                if description is not None and not isinstance(description, str):
                    raise QuestionValidationError(
                        f"choice question {name!r} criterion {label!r} "
                        "must be a string"
                    )
        elif kind == "score":
            if not isinstance(criteria, list) or len(criteria) < 1:
                raise QuestionValidationError(
                    f"score question {name!r} requires a criteria list with "
                    "at least one level"
                )
            if len(criteria) > MAX_SCORE_LEVELS:
                raise QuestionValidationError(
                    f"score question {name!r} has more than "
                    f"{MAX_SCORE_LEVELS} levels"
                )
            if not all(isinstance(level, str) and level.strip() for level in criteria):
                raise QuestionValidationError(
                    f"score question {name!r} levels must be non-empty strings"
                )

        normalized[name] = question
    return normalized
