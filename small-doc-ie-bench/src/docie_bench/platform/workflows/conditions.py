"""``when`` conditions: a small expression language, parsed, never evaluated
as code.

    {{steps.check.output.verdict}} == allow
    {{steps.extract.output.data.total}} >= 1000 and not {{input.draft}}
    {{input.country}} in [FR, BE, "United Kingdom"]

Grammar (lowest to highest precedence)::

    or      := and ("or" and)*
    and     := not ("and" not)*
    not     := "not" not | compare
    compare := value (("==" | "!=" | "<" | "<=" | ">" | ">=" | "in" | "not in") value)?
    value   := {{ path }} | "string" | 'string' | number | true | false | null
             | bare words | "[" value ("," value)* "]" | "(" or ")"

A condition reads at least one ``{{ path }}``. A reference is one value with
its own type: its content is never parsed, so a step output cannot change the
shape of the condition. Bare words are a string (``allow``, ``purchase order``).

Truthiness: ``null``, ``false``, ``0``, empty strings, lists and objects, and
the strings ``false``, ``no``, ``off``, ``0``, ``null``, ``none`` are false.
``==`` compares numbers with numeric strings and booleans with boolean-like
strings; strings compare exactly after trimming. ``<``-style comparisons need
two numbers.

What counts as a number in a comparison with one: a number, a numeric string
in English or French notation (``1250.5``, ``1,250.00``, ``1 250,00``,
``1.250,00``; ``1,250`` is one thousand two hundred and fifty), and a money-like
object, read through its ``amount`` (else ``value``) field::

    {{steps.extract.output.data.total}} > 10000   # total = {"amount": 1250.0, "currency": "EUR"}

Anything else (another object, a list, text) is not a number: ``==`` is then
false and a ``<``-style comparison fails the step.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class ConditionError(ValueError):
    """The condition is malformed, or its values cannot be compared."""


_REF = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+)*)\s*\}\}")
_STRING = re.compile(r"\"((?:[^\"\\]|\\.)*)\"|'((?:[^'\\]|\\.)*)'")
_OPERATOR = re.compile(r"==|!=|<=|>=|<|>|\(|\)|\[|\]|,")
_WORD = re.compile(r"[^\s()\[\],=!<>'\"{}]+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_GROUP_SPACES = " \u00a0\u202f"
# Written numbers, most specific first: (pattern, thousands separators, decimal mark).
_WRITTEN_NUMBERS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?"), ",", "."),  # 1,250.00
    (re.compile(rf"-?\d{{1,3}}(?:[{_GROUP_SPACES}]\d{{3}})+(?:,\d+)?"), _GROUP_SPACES, ","),
    (re.compile(rf"-?\d{{1,3}}(?:[{_GROUP_SPACES}]\d{{3}})+\.\d+"), _GROUP_SPACES, "."),
    (re.compile(r"-?\d{1,3}(?:\.\d{3})+,\d+"), ".", ","),  # 1.250,00
    (re.compile(r"-?\d+,\d+"), "", ","),  # 1250,00
)
_AMOUNT_KEYS = ("amount", "value")
_KEYWORDS = {"and", "or", "not", "in"}
_CONSTANTS: dict[str, Any] = {"true": True, "false": False, "null": None, "none": None}
_FALSE_STRINGS = {"", "false", "no", "off", "0", "null", "none"}
_TRUE_STRINGS = {"true", "yes", "on", "1"}
_COMPARATORS = {"==", "!=", "<", "<=", ">", ">=", "in", "not in"}
_MAX_CHARS = 2000


@dataclass(frozen=True)
class _Token:
    kind: str  # ref | literal | word | op | keyword
    value: Any


@dataclass(frozen=True)
class Node:
    op: str  # ref | literal | list | not | and | or | a comparator
    args: tuple[Any, ...]


def _tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        if text.startswith("{{", position):
            ref = _REF.match(text, position)
            if ref is None:
                raise ConditionError("malformed {{...}} reference")
            tokens.append(_Token("ref", ref.group(1)))
            position = ref.end()
            continue
        string = _STRING.match(text, position)
        if string is not None:
            raw = string.group(1) if string.group(1) is not None else string.group(2)
            tokens.append(_Token("literal", re.sub(r"\\(.)", r"\1", raw)))
            position = string.end()
            continue
        operator = _OPERATOR.match(text, position)
        if operator is not None:
            tokens.append(_Token("op", operator.group(0)))
            position = operator.end()
            continue
        word = _WORD.match(text, position)
        if word is None:
            raise ConditionError(f"unexpected '{text[position]}' at position {position + 1}")
        raw = word.group(0)
        lowered = raw.lower()
        if lowered in _KEYWORDS:
            tokens.append(_Token("keyword", lowered))
        elif lowered in _CONSTANTS:
            tokens.append(_Token("literal", _CONSTANTS[lowered]))
        elif _NUMBER.fullmatch(raw):
            tokens.append(_Token("literal", float(raw) if "." in raw else int(raw)))
        else:
            tokens.append(_Token("word", raw))
        position = word.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.index = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self, kind: str, value: Any = None) -> bool:
        token = self.peek()
        if token is None or token.kind != kind or (value is not None and token.value != value):
            return False
        self.index += 1
        return True

    def expect(self, value: str) -> None:
        if not self.take("op", value):
            raise ConditionError(f"expected '{value}'")

    def parse(self) -> Node:
        node = self.either()
        token = self.peek()
        if token is not None:
            raise ConditionError(f"unexpected '{token.value}'")
        return node

    def either(self) -> Node:
        node = self.both()
        while self.take("keyword", "or"):
            node = Node("or", (node, self.both()))
        return node

    def both(self) -> Node:
        node = self.negation()
        while self.take("keyword", "and"):
            node = Node("and", (node, self.negation()))
        return node

    def negation(self) -> Node:
        if self.take("keyword", "not"):
            return Node("not", (self.negation(),))
        return self.comparison()

    def comparator(self) -> str | None:
        token = self.peek()
        if token is None:
            return None
        if token.kind == "op" and token.value in _COMPARATORS:
            self.index += 1
            return str(token.value)
        if token.kind == "keyword" and token.value == "in":
            self.index += 1
            return "in"
        following = self.tokens[self.index + 1] if self.index + 1 < len(self.tokens) else None
        if (
            token.kind == "keyword"
            and token.value == "not"
            and following is not None
            and following.kind == "keyword"
            and following.value == "in"
        ):
            self.index += 2
            return "not in"
        return None

    def comparison(self) -> Node:
        left = self.value()
        operator = self.comparator()
        if operator is None:
            return left
        return Node(operator, (left, self.value()))

    def value(self) -> Node:
        token = self.peek()
        if token is None:
            raise ConditionError("a value is missing")
        if token.kind == "ref":
            self.index += 1
            return Node("ref", (token.value,))
        if token.kind == "literal":
            self.index += 1
            return Node("literal", (token.value,))
        if token.kind == "word":
            words: list[str] = []
            while (word := self.peek()) is not None and word.kind == "word":
                words.append(str(word.value))
                self.index += 1
            return Node("literal", (" ".join(words),))
        if self.take("op", "("):
            node = self.either()
            self.expect(")")
            return node
        if self.take("op", "["):
            items: list[Node] = []
            if not self.take("op", "]"):
                items.append(self.value())
                while self.take("op", ","):
                    items.append(self.value())
                self.expect("]")
            return Node("list", tuple(items))
        raise ConditionError(f"unexpected '{token.value}'")


def parse(text: str) -> Node:
    """The condition as a tree; ``ConditionError`` when it is malformed."""
    if not text.strip():
        raise ConditionError("the condition is empty")
    if len(text) > _MAX_CHARS:
        raise ConditionError(f"the condition is longer than {_MAX_CHARS} characters")
    node = _Parser(_tokens(text)).parse()
    if not references(node):
        raise ConditionError(
            "the condition must reference a value, e.g. {{steps.check.output.verdict}} == allow"
        )
    return node


def references(node: Node) -> list[str]:
    """Every ``{{ path }}`` the condition reads."""
    if node.op == "ref":
        return [str(node.args[0])]
    if node.op == "literal":
        return []
    return [path for arg in node.args for path in references(arg)]


def truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in _FALSE_STRINGS
    return bool(value)


def _written_number(text: str) -> float | None:
    text = text.strip()
    if _NUMBER.fullmatch(text):
        return float(text)
    for pattern, thousands, decimal in _WRITTEN_NUMBERS:
        if pattern.fullmatch(text):
            for separator in thousands:
                text = text.replace(separator, "")
            return float(text.replace(decimal, "."))
    return None


def _number(value: Any, *, nested: bool = False) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        return _written_number(value)
    if isinstance(value, dict) and not nested:
        # A money-like object: {"amount": 1250.0, "currency": "EUR"}.
        for key in _AMOUNT_KEYS:
            if key in value:
                return _number(value[key], nested=True)
    return None


def _boolean(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    return None


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        a, b = _boolean(left), _boolean(right)
        return a is not None and a == b
    if isinstance(left, int | float) or isinstance(right, int | float):
        a_number, b_number = _number(left), _number(right)
        return a_number is not None and a_number == b_number
    if isinstance(left, str) and isinstance(right, str):
        return left.strip() == right.strip()
    return bool(left == right)


def _describe(value: Any) -> str:
    return "null" if value is None else f"{type(value).__name__} {str(value)[:40]!r}"


def _contains(container: Any, item: Any) -> bool:
    if isinstance(container, list | tuple):
        return any(_same(item, member) for member in container)
    if isinstance(container, str):
        return isinstance(item, str | int | float) and str(item).strip() in container
    if isinstance(container, dict):
        return isinstance(item, str) and item in container
    raise ConditionError(f"'in' needs a list, a string or an object, got {_describe(container)}")


def _value(node: Node, resolve: Callable[[str], Any]) -> Any:
    if node.op == "ref":
        return resolve(str(node.args[0]))
    if node.op == "literal":
        return node.args[0]
    if node.op == "list":
        return [_value(item, resolve) for item in node.args]
    if node.op == "not":
        return not truthy(_value(node.args[0], resolve))
    if node.op == "and":
        return all(truthy(_value(arg, resolve)) for arg in node.args)
    if node.op == "or":
        return any(truthy(_value(arg, resolve)) for arg in node.args)
    left, right = (_value(arg, resolve) for arg in node.args)
    if node.op == "==":
        return _same(left, right)
    if node.op == "!=":
        return not _same(left, right)
    if node.op == "in":
        return _contains(right, left)
    if node.op == "not in":
        return not _contains(right, left)
    a, b = _number(left), _number(right)
    if a is None or b is None:
        raise ConditionError(
            f"'{node.op}' compares numbers, got {_describe(left)} and {_describe(right)}"
        )
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[node.op]


def evaluate(node: Node, resolve: Callable[[str], Any]) -> bool:
    """Whether the condition holds; ``resolve`` returns a reference's value."""
    return truthy(_value(node, resolve))
