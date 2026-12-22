"""Exact reusable digit-level arithmetic and Unicode primitive facts for NeuroCore.

This is an integer/digit lookup calculator, not a substitute for transformer forward
passes. Unicode properties are stable; trainable tensor values are never cached here.
"""
from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any


def normalize_decimal_digits(text: str) -> str:
    out = []
    for character in text:
        try:
            out.append(str(unicodedata.decimal(character)))
        except (TypeError, ValueError):
            out.append(character)
    return "".join(out)


def grapheme_like_clusters(text: str) -> list[str]:
    """Group combining marks, common viramas and joiners (not full UAX #29)."""
    viramas = {"्", "્", "੍", "்", "్", "್", "്", "්", "္", "्"}
    joiners = {"\u200c", "\u200d"}
    clusters: list[str] = []
    for character in text:
        if not clusters:
            clusters.append(character)
            continue
        previous = clusters[-1][-1]
        if (unicodedata.category(character).startswith("M")
                or character in joiners or previous in joiners
                or previous in viramas or character in viramas):
            clusters[-1] += character
        else:
            clusters.append(character)
    return clusters


def character_primitive(character: str) -> dict[str, Any]:
    if len(character) != 1:
        raise ValueError("character_primitive expects exactly one Unicode code point")
    category = unicodedata.category(character)
    try:
        decimal = unicodedata.decimal(character)
    except (TypeError, ValueError):
        decimal = None
    try:
        numeric = unicodedata.numeric(character)
    except (TypeError, ValueError):
        numeric = None
    return {
        "character": character,
        "codepoint": f"U+{ord(character):04X}",
        "unicode_name": unicodedata.name(character, "UNNAMED"),
        "general_category": category,
        "combining_class": unicodedata.combining(character),
        "decimal_value": decimal,
        "numeric_value": str(numeric) if numeric is not None else None,
        "is_whitespace": character.isspace(),
        "grapheme_like_cluster": grapheme_like_clusters(character),
    }


def build_numeric_primitive_payload() -> dict[str, Any]:
    digits: dict[str, Any] = {}
    pairs: dict[str, Any] = {}
    for left in range(10):
        digits[str(left)] = {
            "square": str(left * left),
            "cube": str(left * left * left),
            "factorial": str(math.factorial(left)),
            "powers_0_to_8": {
                str(power): (None if left == 0 and power == 0 else str(left ** power))
                for power in range(9)
            },
            "reciprocal": None if left == 0 else {"numerator": "1", "denominator": str(left)},
        }
        for right in range(10):
            pairs[f"{left},{right}"] = {
                "addition_with_carry": [
                    {"result_digit": (left + right + carry) % 10,
                     "carry_out": (left + right + carry) // 10}
                    for carry in (0, 1)
                ],
                "subtraction_with_borrow": [
                    {"result_digit": (left - right - borrow) % 10,
                     "borrow_out": int(left - right - borrow < 0)}
                    for borrow in (0, 1)
                ],
                "multiplication": {
                    "product": left * right,
                    "result_digit": (left * right) % 10,
                    "carry_out": (left * right) // 10,
                },
                "division_fraction": None if right == 0 else {
                    "numerator": str(Fraction(left, right).numerator),
                    "denominator": str(Fraction(left, right).denominator),
                },
                "comparison": "less" if left < right else "greater" if left > right else "equal",
            }
    return {
        "schema_version": 1,
        "digits": digits,
        "digit_pairs": pairs,
        "digit_count": 10,
        "pair_count": len(pairs),
        "division_by_zero": "UNDEFINED",
        "arithmetic_domain": "base-10 non-negative integer primitives",
    }


def write_numeric_primitive_payload(directory: str | Path) -> dict[str, Any]:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    payload = build_numeric_primitive_payload()
    target = root / "numeric_primitives.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    return payload


def _normalise_integer(value: str | int) -> str:
    if isinstance(value, bool):
        raise TypeError("boolean is not an integer literal")
    normalized = normalize_decimal_digits(str(value).strip())
    if not re.fullmatch(r"\+?\d+", normalized):
        raise ValueError("only non-negative decimal integer strings are supported")
    return normalized.lstrip("+").lstrip("0") or "0"


class PrimitiveArithmeticTable:
    """Loads exact digit-pair tables and reuses them for large integer calculations."""

    def __init__(self, directory: str | Path, *, cache_limit: int = 2048):
        self.root = Path(directory)
        self.payload = json.loads((self.root / "numeric_primitives.json").read_text(encoding="utf-8"))
        if self.payload.get("pair_count") != 100 or len(self.payload.get("digits", {})) != 10:
            raise ValueError("incomplete numeric primitive table")
        if cache_limit < 1:
            raise ValueError("cache_limit must be positive")
        self.cache_limit = int(cache_limit)
        self.expression_cache: OrderedDict[tuple[str, str, str], dict[str, str]] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def digit_pair(self, left: int, right: int) -> dict[str, Any]:
        if isinstance(left, bool) or isinstance(right, bool) or not 0 <= left <= 9 or not 0 <= right <= 9:
            raise ValueError("digit operands must be integers in 0..9")
        return self.payload["digit_pairs"][f"{left},{right}"]

    def digit_facts(self, digit: str | int) -> dict[str, Any]:
        value = _normalise_integer(digit)
        if len(value) != 1:
            raise ValueError("exactly one decimal digit is required")
        return self.payload["digits"][value]

    def add(self, left: str | int, right: str | int) -> str:
        a, b = _normalise_integer(left), _normalise_integer(right)
        i, j, carry, output = len(a) - 1, len(b) - 1, 0, []
        while i >= 0 or j >= 0 or carry:
            da = int(a[i]) if i >= 0 else 0
            db = int(b[j]) if j >= 0 else 0
            cell = self.digit_pair(da, db)["addition_with_carry"][carry]
            output.append(str(cell["result_digit"]))
            carry = cell["carry_out"]
            i -= 1
            j -= 1
        return "".join(reversed(output)) or "0"

    def subtract(self, left: str | int, right: str | int) -> str:
        a, b = _normalise_integer(left), _normalise_integer(right)
        negative = (len(a), a) < (len(b), b)
        large, small = (b, a) if negative else (a, b)
        i, j, borrow, output = len(large) - 1, len(small) - 1, 0, []
        while i >= 0:
            da = int(large[i])
            db = int(small[j]) if j >= 0 else 0
            cell = self.digit_pair(da, db)["subtraction_with_borrow"][borrow]
            output.append(str(cell["result_digit"]))
            borrow = cell["borrow_out"]
            i -= 1
            j -= 1
        if borrow:
            raise AssertionError("subtraction ended with an unresolved borrow")
        magnitude = "".join(reversed(output)).lstrip("0") or "0"
        return ("-" if negative and magnitude != "0" else "") + magnitude

    def multiply(self, left: str | int, right: str | int) -> str:
        a, b = _normalise_integer(left), _normalise_integer(right)
        if a == "0" or b == "0":
            return "0"
        da, db = [int(x) for x in a], [int(x) for x in b]
        accum = [0] * (len(da) + len(db))
        for i, x in enumerate(reversed(da)):
            for j, y in enumerate(reversed(db)):
                accum[i + j] += self.digit_pair(x, y)["multiplication"]["product"]
        for position in range(len(accum) - 1, 0, -1):
            carry, accum[position] = divmod(accum[position], 10)
            accum[position - 1] += carry
        return "".join(str(value) for value in accum).lstrip("0") or "0"

    def divide_digit_pair(self, left: int, right: int) -> str:
        cell = self.digit_pair(left, right)["division_fraction"]
        if cell is None:
            raise ZeroDivisionError("division by zero is undefined")
        return cell["numerator"] if cell["denominator"] == "1" else (
            f'{cell["numerator"]}/{cell["denominator"]}'
        )

    def calculate(self, left: str | int, operator: str, right: str | int) -> dict[str, str]:
        a, b = _normalise_integer(left), _normalise_integer(right)
        key = (a, operator, b)
        cached = self.expression_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            self.expression_cache.move_to_end(key)
            return dict(cached)
        self.cache_misses += 1
        if operator == "+":
            result = self.add(a, b)
            method = "digit_pair_addition_with_carry"
        elif operator in {"-", "−"}:
            result = self.subtract(a, b)
            method = "digit_pair_subtraction_with_borrow"
        elif operator in {"*", "×"}:
            result = self.multiply(a, b)
            method = "digit_pair_multiplication"
        elif operator in {"/", "÷"}:
            if int(b) == 0:
                raise ZeroDivisionError("division by zero is undefined")
            fraction = Fraction(int(a), int(b))
            result = str(fraction.numerator) if fraction.denominator == 1 else (
                f"{fraction.numerator}/{fraction.denominator}"
            )
            method = "exact_reduced_integer_ratio"
        else:
            raise ValueError("supported operations are +, -, *, ×, /, ÷")
        output = {"left": a, "operator": operator, "right": b, "result": result, "method": method}
        self.expression_cache[key] = output
        self.expression_cache.move_to_end(key)
        while len(self.expression_cache) > self.cache_limit:
            self.expression_cache.popitem(last=False)
        return dict(output)

    def stats(self) -> dict[str, int]:
        return {
            "digit_count": 10,
            "digit_pair_count": 100,
            "expression_cache_entries": len(self.expression_cache),
            "expression_cache_hits": self.cache_hits,
            "expression_cache_misses": self.cache_misses,
        }


class ChatTokenizationCache:
    """Bounded cache for immutable tokenizer IDs; never stores tensors or model states."""
    def __init__(self, max_entries: int = 4096):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[str, tuple[list[int], list[int]]] = OrderedDict()
        self._tokenizer_identity_cache: dict[int, tuple[Any, str]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _flat_ids(value: Any) -> list[int]:
        if isinstance(value, dict):
            value = value.get("input_ids")
        if hasattr(value, "detach") and hasattr(value, "tolist"):
            value = value.detach().cpu().tolist()
        if value and isinstance(value[0], (list, tuple)):
            if len(value) != 1:
                raise ValueError("chat tokenization cache supports one sequence")
            value = value[0]
        if value is None:
            raise ValueError("chat template returned no input IDs")
        return [int(item) for item in value]

    def _identity(self, tokenizer: Any) -> str:
        object_id = id(tokenizer)
        cached = self._tokenizer_identity_cache.get(object_id)
        if cached is not None and cached[0] is tokenizer:
            return cached[1]
        vocab = tokenizer.get_vocab()
        pairs = sorted(
            ((str(token), int(token_id)) for token, token_id in vocab.items()),
            key=lambda item: (item[1], item[0]),
        )
        canonical = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))
        template = getattr(tokenizer, "chat_template", None)
        identity = hashlib.sha256(
            (hashlib.sha256(canonical.encode("utf-8")).hexdigest()
             + hashlib.sha256(str(template).encode("utf-8")).hexdigest()).encode("ascii")
        ).hexdigest()
        self._tokenizer_identity_cache[object_id] = (tokenizer, identity)
        if len(self._tokenizer_identity_cache) > 8:
            self._tokenizer_identity_cache.pop(next(iter(self._tokenizer_identity_cache)))
        return identity

    def get_or_encode(
        self, tokenizer: Any, prompt: str, response: str, *, max_sequence_length: int
    ) -> tuple[list[int], list[int]]:
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise TypeError("prompt and response must be strings")
        identity = self._identity(tokenizer)
        key_payload = {
            "tokenizer_identity": identity,
            "prompt": prompt,
            "response": response,
            "max_sequence_length": int(max_sequence_length),
        }
        key = hashlib.sha256(
            json.dumps(key_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            return list(cached[0]), list(cached[1])

        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("chat tokenization cache requires the pinned chat template")
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        full = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            tokenize=True,
            add_generation_prompt=False,
        )
        prefix_ids = self._flat_ids(prefix)
        input_ids = self._flat_ids(full)
        if not prefix_ids or len(input_ids) <= len(prefix_ids):
            raise ValueError("chat template returned an empty prefix/completion")
        if input_ids[:len(prefix_ids)] != prefix_ids:
            raise ValueError("chat template prefix is not stable")
        self.misses += 1
        self._entries[key] = (list(prefix_ids), list(input_ids))
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return prefix_ids, input_ids

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "max_entries": self.max_entries,
            "stores_model_activations": 0,
            "stores_embedding_tensors": 0,
        }
