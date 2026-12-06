"""Validation of [args].extra items: JSON kwargs values and flag safety."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("WRAPPER_API_KEY", "test-key")

import main  # noqa: E402

SCHEMA = {"--chat-template-kwargs", "--repeat-penalty"}


def test_extra_accepts_json_kwargs_value():
    assert main._validate_args(
        {"extra": ["--chat-template-kwargs", '{"enable_thinking": false}']}, "test", SCHEMA)


def test_extra_rejects_non_json_garbage():
    assert not main._validate_args(
        {"extra": ["--chat-template-kwargs", "{enable_thinking: false"]}, "test", SCHEMA)


def test_extra_rejects_unknown_flag():
    assert not main._validate_args({"extra": ["--evil-flag", "x"]}, "test", SCHEMA)


def test_extra_rejects_json_string_smuggling_a_flag():
    assert not main._validate_args({"extra": ['"--evil"']}, "test", set())


def test_extra_still_accepts_plain_values():
    assert main._validate_args(
        {"extra": ["--repeat-penalty", "1.12", "--jinja", "q4_0"]}, "test", SCHEMA | {"--jinja"})
