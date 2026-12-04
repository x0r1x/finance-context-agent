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


@pytest.fixture(autouse=True)
def _the_more_loop_asked_exactly_what_the_test_planned() -> Iterator[None]:
    """Код спросил у ``FakeRanker`` ровно запланированное: ни больше, ни меньше.

    Лишний вызов цикла роняет ``FakeRanker`` на месте (пустая очередь и израсходованное сверх
    плана «больше нет» — не молчаливое согласие), а любой запланированный и не спрошенный ответ
    (``push``, ``push_metric``, ``push_answers``, шаги цикла) — здесь, в конце теста: иначе тест
    молча закрепляет вызовы, которых код не делает.
    """
    from tests.fakes import FakeRanker

    FakeRanker.instances.clear()
    yield
    unused = [ranker.unused() for ranker in FakeRanker.instances]
    FakeRanker.instances.clear()
    assert not any(unused), f"запланированные ответы FakeRanker не спрошены: {unused}"
