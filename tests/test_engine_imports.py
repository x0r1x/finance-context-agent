"""Граница относится ко всему пакету, включая импорты через общие модули."""

import grimp


def test_agent_has_no_path_to_the_legacy_planners():
    imports = grimp.build_graph("finance_context_agent", cache_dir=None)
    assert "finance_context_agent.agent.engine" in imports.modules
    for target in ("graph", "analyst.loop"):
        chain = imports.find_shortest_chain(
            "finance_context_agent.agent", f"finance_context_agent.{target}", as_packages=True,
        )
        assert chain is None, " -> ".join(chain)
