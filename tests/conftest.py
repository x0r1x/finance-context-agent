import os
from collections.abc import Iterator

import pytest

os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
# Роутер в продукте включён по умолчанию (фаза 6). Тесты, которые строят граф без своих
# настроек, — тесты пути правил по словам (фазы 4–5): для них флаг выключен явно здесь.
# Тесты роутера задают ``router_enabled=True`` сами; значение по умолчанию проверяют
# test_settings.py и test_router.py, очищая переменную.
os.environ["ROUTER_ENABLED"] = "false"


@pytest.fixture(autouse=True, scope="session")
def _tests_ignore_the_dotenv() -> Iterator[None]:
    """``Settings()`` в тестах не читает ``.env`` разработчика.

    Иначе локальный ``RANKER_PICK_FLOOR`` или ``RANKER_TIMEOUT_SEC`` молча меняет результат
    тестов, которые строят граф без своих настроек. Тест, которому нужен ``.env``, возвращает
    файл сам: ``monkeypatch.setitem(Settings.model_config, "env_file", ".env")``.
    """
    from finance_context_agent.settings import Settings

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(Settings.model_config, "env_file", None)
        yield
