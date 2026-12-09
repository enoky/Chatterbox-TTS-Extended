"""Replacement entries ("name=>respelling") change whole words only, keeping possessives and quotes."""
from pathlib import Path
import ast
import re


def _load(*names):
    file_path = Path(__file__).resolve().parents[1] / "tts_extended" / "text_processing.py"
    module_ast = ast.parse(file_path.read_text(encoding="utf-8"))
    nodes = [node for node in module_ast.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file_path), "exec"), namespace)
    return [namespace[name] for name in names]


parse_sound_word_field, smart_remove_sound_words = _load("parse_sound_word_field", "smart_remove_sound_words")


def replace(text, field):
    return smart_remove_sound_words(text, parse_sound_word_field(field))


def test_a_short_name_never_changes_inside_another_word():
    assert replace("Peter's book tells the Myth of Er.", "Er=>air") == "Peter's book tells the Myth of air."


def test_possessives_keep_their_apostrophe():
    assert replace("Er's choice came first.", "Er=>air") == "air's choice came first."
    assert replace("Iamblichus’ letters survive.", "Iamblichus=>eye-am-blih-kus") == "eye-am-blih-kus’ letters survive."


def test_a_closing_quote_stays_a_quote():
    assert replace("He called the god 'Thoth' at dawn.", "Thoth=>toth") == "He called the god 'toth' at dawn."


def test_case_is_ignored_and_several_entries_apply():
    field = "Iamblichus=>eye-am-blih-kus\nPoimandres=>poy-man-dreez"
    assert replace("IAMBLICHUS read the Poimandres.", field) == "eye-am-blih-kus read the poy-man-dreez."
