import os
from datetime import datetime, timezone
from uuid import uuid4

import requests
import streamlit as st

from src.ui.timeline import Timeline, pick_image, moderation_effect, replacement_urls, scroll_end
from src.ui.views import ACCOUNT, ADMIN_NAME, ADMIN_PHOTO, ASSETS, BRAND, NETWORK, comment_html, post_html, side_html

API = os.getenv("API_BASE_URL", "http://api:8000").rstrip("/")
http = requests.Session()
http.trust_env = False  # API находится во внутренней сети Compose.
state = st.session_state


def get(path, **params):
    response = http.get(f"{API}{path}", params=params, timeout=4)
    response.raise_for_status()
    return response.json()


def submit_draft():
    text = state.draft.strip()
    if not text:
        state.warning = "Введите текст комментария."
        return

    comment_id = str(uuid4())
    state.outbox[comment_id] = {
        "comment_id": comment_id, "text": text, "author_name": ADMIN_NAME,
        "source": "manual", "status": "sending", "is_toxic": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state.draft = ""
    state.warning = ""


def deliver(comment):
    payload = {"comment_id": comment["comment_id"], "text": comment["text"]}
    try:
        response = http.post(f"{API}/comments", json=payload, timeout=8)
        response.raise_for_status()
        comment["status"] = "pending"
    except requests.RequestException:
        comment["status"] = "send_error"


def render_comment(comment, animate, images):
    key = comment["comment_id"]
    toxic = comment["status"] == "processed" and comment["is_toxic"]
    expanded = key in state.expanded
    with st.container(key=f"reply-{key}"):
        st.html(comment_html(comment, expanded, pick_image(key, images), animate))
        if not toxic and len(comment["text"]) > 500:
            st.button("Свернуть" if expanded else "Показать полностью", key=f"more-{key}",
                      type="tertiary", on_click=state.expanded.symmetric_difference_update, args=({key},))

        if comment["status"] == "send_error":
            st.button("Повторить отправку", key=f"retry-{key}", on_click=comment.update,
                      args=({"status": "sending"},))


def request_history():
    state.requested_cursor = state.feed_bottom.older


@st.fragment(run_every=1)
def feed():
    st.html('<h2 class="section-title">Комментарии</h2>')
    timeline = state.timeline
    sending = [comment for comment in state.outbox.values() if comment["status"] == "sending"]
    cursor = state.pop("requested_cursor", None)
    fresh = set()
    try:
        if cursor:
            timeline.older(get, cursor)
        if not sending:
            fresh = timeline.refresh(get)
            for comment in timeline.rows:
                state.outbox.pop(comment["comment_id"], None)
    except requests.RequestException:
        st.caption("Не удалось обновить ленту. Повторяем подключение…")

    items = list(reversed(state.outbox.values())) + timeline.rows
    if not items:
        st.html('<div class="empty"><strong>Пока тихо</strong><p>Оставьте первый комментарий.</p></div>')

    images = replacement_urls()
    animate = fresh | state.pending
    flagged_now = {
        c["comment_id"]: c["text"][:500] for c in items
        if c["comment_id"] in animate and c["status"] == "processed" and c["is_toxic"]
    }
    moderation_effect(key="moderation_effect", data=flagged_now)
    for comment in items:
        render_comment(comment, comment["comment_id"] in flagged_now, images)
    state.pending = {c["comment_id"] for c in items if c["status"] in ("pending", "sending")}

    if timeline.cursor:
        scroll_end(key="feed_bottom", data=timeline.cursor, on_older_change=request_history)

    for comment in sending:
        deliver(comment)


def composer():
    with st.form("compose", border=False):
        st.html(f'<div class="composer-author">{ADMIN_PHOTO}<b>{ADMIN_NAME}</b><small>вы</small></div>')
        st.text_area("Комментарий", key="draft", placeholder="Напишите ответ…",
                     label_visibility="collapsed", max_chars=10_000, height=80)
        if state.warning:
            st.caption(state.warning)
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.form_submit_button("Ответить", type="primary", on_click=submit_draft)


def main():
    st.set_page_config(page_title=f"{NETWORK} · Обсуждение", page_icon=str(ASSETS / "static/mark.png"), layout="wide")
    st.html(ASSETS / "style.css")
    state.setdefault("outbox", {})
    state.setdefault("timeline", Timeline())
    state.setdefault("pending", set())
    state.setdefault("expanded", set())
    state.setdefault("warning", "")
    state.setdefault("section", "Лента")

    nav, center, right = st.columns([0.85, 2.65, 1.1], gap="small")
    with nav, st.container(key="rail"):
        st.html(BRAND)
        for title, icon in [("Лента", ":material/forum:"), ("Аналитика", ":material/bar_chart:")]:
            if st.button(title, icon=icon, key=f"nav-{title}", width="stretch",
                         type="secondary" if state.section == title else "tertiary"):
                state.section = title
                st.rerun()
        st.html(ACCOUNT)

    with center, st.container(key="timeline"):
        if state.section == "Аналитика":
            st.html('<h1 class="page-title">Аналитика</h1><div class="empty">'
                    '<strong>Аналитика появится позже</strong><p>Здесь будут графики модерации комментариев.</p></div>')
            return

        st.html('<h1 class="page-title">Обсуждение</h1>')
        try:
            if "post" not in state:
                state.post = get("/post")
            post = state.post
        except requests.RequestException:
            st.warning("Не удалось загрузить пост.")
            if st.button("Попробовать ещё раз"):
                st.rerun()
            return

        st.html(post_html(post))
        composer()
        feed()

    with right, st.container(key="context"):
        st.html(side_html(post["author_name"]))


main()
