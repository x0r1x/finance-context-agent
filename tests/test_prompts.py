from finance_context_agent.prompts import system_prompt


def test_the_instruction_is_one_russian_prompt() -> None:
    text = system_prompt()
    assert text.startswith("Ты finance-context-agent")
    assert "data_quality" in text
    assert "read_cells" in text
    assert "calculate" in text
    assert "не «такой строки нет»" in text
    assert "Масштаб" in text
    assert "book_brief" in text
    assert "list_books" in text
    assert "чем могу помочь" in text
    assert "своими словами" in text
    assert "можешь перечислить файлы" not in text
    assert "Вне рамок не считай" in text
