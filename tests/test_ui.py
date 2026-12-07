from pathlib import Path
from uuid import UUID
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.ui import timeline
from src.ui.timeline import pick_image, replacement_urls
from src.ui.views import comment_html


POST = {
    "author_name": "readDonaldDump", "text": "БеБеБеБеБе",
    "created_at": "2026-12-05T10:13:00+00:00",
}


@pytest.fixture
def page(monkeypatch):
    # AppTest drives Python widgets; Chrome exercises the audio renderer itself.
    monkeypatch.setattr('src.ui.timeline.moderation_effect', Mock())
    rows = []
    submitted = []

    class Reply:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def get(self, url, **kwargs):
        if url.endswith("/post"):
            return Reply(POST)

        if '/analytics/' in url or '/training/' in url or '/models/' in url:
            routes = {
                '/analytics/versions': [], '/analytics/volume': [], '/analytics/scores': [],
                '/analytics/overview': dict(total=0, pending=0, errors=0, toxic_ratio=None),
                '/analytics/training-data': dict(train=10, initial=10, received=0, remaining=10, validation=2, test=2),
                '/training/runs': [], '/models/metrics': {'selected': 'initial'},
            }
            return Reply(next(value for path, value in routes.items() if url.endswith(path)))
        params = kwargs["params"]
        keys = [row["comment_id"] for row in rows]
        start = keys.index(params["before"]) + 1 if params["before"] else 0
        end = start + params["limit"]
        return Reply({"items": rows[start:end], "next_cursor": keys[end - 1] if end < len(keys) else None})

    def post(self, url, json, **kwargs):
        submitted.append(json)
        return Reply({})

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(requests.Session, "post", post)
    script = Path(__file__).resolve().parents[1] / "src/ui/app.py"
    app = AppTest.from_file(str(script)).run()
    assert not app.exception
    return app, rows, submitted


def send(app, text):
    app.text_area(key="draft").input(text)
    next(button for button in app.button if button.label == "Ответить").click()
    app.run()
    assert not app.exception


def html(app):
    return "\n".join(block.proto.body for block in app.get("html"))


def test_optimistic_comment_reconciles_with_saved_result(page):
    app, rows, submitted = page
    send(app, "  Мой новый комментарий  ")

    sent, = submitted
    UUID(sent["comment_id"])
    assert sent["text"] == "Мой новый комментарий"
    assert "Отправка…" in html(app)

    app.run()
    assert "Проверяется" in html(app)
    saved = dict(app.session_state.outbox[sent["comment_id"]], status="processed", is_toxic=True)
    rows.append(saved)
    app.run()
    rendered = html(app)
    assert not app.session_state.outbox
    assert "Мой новый комментарий" not in rendered
    assert 'class="comment"' in rendered
    assert 'class="state">Токсичный' not in rendered
    assert timeline.moderation_effect.call_args.kwargs["data"] == {sent["comment_id"]: sent["text"]}
    assert 'class="pixel-cloud"' in rendered
    assert 'alt="Изображение вместо токсичного комментария"' in rendered
    app.run()
    assert timeline.moderation_effect.call_args.kwargs["data"] == {}
    assert 'class="pixel-cloud"' not in html(app)


def test_failed_submission_retries_with_same_uuid(page, monkeypatch):
    app, _, submitted = page

    def fail(self, url, json, **kwargs):
        submitted.append(json)
        raise requests.ConnectionError()

    monkeypatch.setattr(requests.Session, "post", fail)
    send(app, "Связь пропала")
    app.run()
    assert "Не отправлен" in html(app)

    next(button for button in app.button if button.label == "Повторить отправку").click()
    app.run()
    assert not app.exception
    assert submitted[0] == submitted[1]


def test_blank_input_and_analytics(page):
    app, _, submitted = page
    send(app, "   ")
    assert not submitted
    assert any("Введите текст" in el.value for el in app.caption)

    app.button(key="nav-Аналитика").click().run()
    assert not app.exception
    assert any("Обучение ещё не запускалось" in el.value for el in app.caption)
    assert any(el.label == "Обучение" and el.value == "10" for el in app.metric)
    assert not app.text_area


def test_comment_text_escaped_and_expandable():
    text = "<script>bad()</script>" + "длинный " * 90 + "конец"
    item = {"comment_id": "id", "text": text, "source": "simulator", "author_name": "<Барсук>",
            "created_at": POST["created_at"], "status": "error", "is_toxic": None}
    collapsed = comment_html(item)
    assert "конец" not in collapsed
    assert "<script>" not in collapsed and "&lt;script&gt;" in collapsed
    assert "Ошибка проверки" in collapsed
    assert "конец" in comment_html(item, expanded=True)


def test_history_requested_on_scroll_and_preserved_while_head_moves(page):
    app, rows, _ = page
    common = {"source": "simulator", "author_name": "Сонный Барсук",
              "created_at": POST["created_at"], "status": "processed", "is_toxic": False}
    for i in range(120):
        rows.append(dict(common, comment_id=str(i), text=f"Ответ №{i}."))
    rows[70]["text"] = "А" * 520 + "Конец длинного комментария"
    rows[85].update(text="Токсичный текст из архива", is_toxic=True)
    app.run()
    assert len(app.session_state.timeline.rows) == 50
    assert "Ответ №50." not in html(app)

    # New replies push the oldest loaded row out until the reader reaches the bottom.
    rows.insert(0, dict(common, comment_id="live1", text="Первый новый ответ"))
    app.run()
    assert len(app.session_state.timeline.rows) == 50
    assert "Ответ №49." not in html(app)
    app.session_state["requested_cursor"] = app.session_state.timeline.cursor
    app.run()
    assert len(app.session_state.timeline.rows) == 100
    assert "Ответ №49." in html(app) and "Ответ №0." in html(app)
    assert "Токсичный текст из архива" not in html(app) and 'class="pixel-cloud"' not in html(app)
    assert timeline.moderation_effect.call_args.kwargs["data"] == {}

    app.button(key="more-70").click().run()
    rows[:0] = [dict(common, comment_id=key, text="Очередной ответ", is_toxic=True)
                for key in ("live2", "live3")]
    app.run()
    assert "Конец длинного комментария" in html(app)
    assert 'class="pixel-cloud"' in html(app)
    assert timeline.moderation_effect.call_args.kwargs["data"] == {"live2": "Очередной ответ", "live3": "Очередной ответ"}
    app.session_state["requested_cursor"] = app.session_state.timeline.cursor
    app.run()
    assert len(app.session_state.timeline.rows) == len(rows) == 123
    assert not app.session_state.timeline.cursor
    assert 'class="pixel-cloud"' not in html(app)
    assert not app.exception


def test_images_stable_and_file_names_url_encoded(tmp_path):
    assert replacement_urls(tmp_path) == ['/app/static/moderated.webp']
    for filename in ['мем один.PNG', 'another.webp', 'ignore.txt']:
        (tmp_path / filename).touch()
    urls = replacement_urls(tmp_path)
    assert len(urls) == 2
    assert all(' ' not in url and 'мем' not in url for url in urls)
    assert pick_image('some-uuid', urls) == pick_image('some-uuid', replacement_urls(tmp_path))
