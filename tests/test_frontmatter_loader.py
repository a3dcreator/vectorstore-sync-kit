from vectorstore_sync_kit.markdown_chunk import load_markdown_chunk


def test_load_markdown_without_frontmatter(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("hello\nworld\n", encoding="utf-8")
    doc = load_markdown_chunk(p)
    assert doc.frontmatter == {}
    assert "hello" in doc.body


def test_load_markdown_with_frontmatter(tmp_path):
    p = tmp_path / "b.md"
    p.write_text(
        "---\n"
        "title: Test\n"
        "tags:\n"
        "  - a\n"
        "  - b\n"
        "---\n"
        "\n"
        "# Body\n",
        encoding="utf-8",
    )
    doc = load_markdown_chunk(p)
    assert doc.frontmatter["title"] == "Test"
    assert doc.frontmatter["tags"] == ["a", "b"]
    assert doc.body.lstrip().startswith("# Body")

