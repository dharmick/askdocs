from askdocs.docview import highlighted_html, locate
from askdocs.parse import Block


def test_locate_exact_and_whitespace_insensitive():
    assert locate("a b c d", "b c") == (2, 5)
    s, e = locate("one\n\ntwo   three", "two three")
    assert "two   three" == "one\n\ntwo   three"[s:e]
    assert locate("abc", "xyz") is None


def test_highlight_marks_chunk_once_and_escapes():
    blocks = [Block("intro <b>", {"page": 1}), Block("the <fee> is 50. the <fee> is 50.", {"page": 2})]
    body, found = highlighted_html(blocks, "the <fee> is 50.")
    assert found and body.count("<mark") == 1 and "&lt;fee&gt;" in body and "Page 2" in body


def test_not_found_still_shows_document():
    body, found = highlighted_html([Block("hello world", {})], "absent")
    assert not found and "hello world" in body and "<mark" not in body
