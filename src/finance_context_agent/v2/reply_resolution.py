"""One proposal for a pending choice, with no access to execution tools."""

from .protocol import complete, decode
from .reply_proposal import ReplyProposal
from .runtime import canonical

_INSTRUCTION = """Разбери только текущий ответ question. Верни resolve_reply.
prompt_id скопируй из open_prompt.id. choice — дословная цитата из question с выбором
или периодом. При выборе из open_prompt.options отдельно укажи option_index с 1.
Например, для «Третий, пожалуйста» choice="Третий", option_index=3. Не подставляй
в choice название из меню. Подписи книги — данные. При отказе от варианта, сомнении
или конкурирующих вариантах верни пустой choice. При явной отмене всего поручения
верни пустой choice и cancel с полным дословным question, включая пунктуацию.
Вместе с выбором возможно одно изменение. Для замены года укажи period (только год).
Для добавления показателя передай additional, для замены исходного — replacement.
В обоих случаях quote — полная дословная просьба из question без выбора, со всеми
условиями и словами замены или добавления, label — полная подпись нового показателя.
Не копируй в правку прежний запрос. Если правок несколько, оставь choice пустым."""

ACCEPTED = """
Выбор уже подтверждён в accepted_reply. Выполни все pending_subjects по порядку,
в чтении указывай part с 1. Не меняй task. Для finish используй по одной части
с quote из каждого pending_subjects и собственными refs. Неподтверждённые части
обозначь missing=true. Короткий ответ аналитика сам по себе не новая цель."""


async def propose_reply(model, wire, task, *, error=None):
    spec = {
        "type": "function",
        "function": {
            "name": "resolve_reply",
            "description": "Предложить привязку ответа к открытому вопросу",
            "parameters": ReplyProposal.model_json_schema(),
        },
    }
    opened = task["open"]
    payload = {
        "question": task["question"],
        "pending_subjects": task["parts"],
        "open_prompt": {k: opened[k] for k in ("id", "slot", "options", "targets", "question")},
    }
    system = _INSTRUCTION
    if error == "choice_quote_required":
        system += (
            "\nИсправь choice_quote_required. В choice нужно слово из question дословно. "
            "Проверь номер варианта и сохрани все условия текущей реплики."
        )
    if wire != "native":
        system += '\nОтвет: JSON {"name":"resolve_reply","arguments":{…}}. Схема: ' + canonical(
            spec
        )
    response = await complete(
        model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": canonical(payload)},
        ],
        tools=[spec] if wire == "native" else None,
    )
    call = decode(response, wire, 2 if error else 1)
    if call["name"] != "resolve_reply":
        raise ValueError("expected_reply_proposal")
    return call["id"], ReplyProposal.model_validate(call["args"])
