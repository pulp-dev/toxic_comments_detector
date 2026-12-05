from base64 import b64encode
from datetime import datetime
from html import escape
from pathlib import Path
from zlib import crc32
from zoneinfo import ZoneInfo

ASSETS = Path(__file__).parent
AVATAR = "data:image/webp;base64," + b64encode((ASSETS / "dump.webp").read_bytes()).decode()
MOSCOW = ZoneInfo("Europe/Moscow")
COLORS = ("#523959", "#354e42", "#594431", "#334964", "#593a43", "#474065")

NETWORK = "BEST SOCIAL NETWORK EVER"
ADMIN_NAME = "Админ"
ADMIN_AVATAR = "/app/static/admin.png"
ADMIN_PHOTO = f'<img class="avatar me" src="{ADMIN_AVATAR}" alt="">'

BRAND = f"""<div class="brand"><img class="brand-mark" src="/app/static/mark.png" alt="">
<strong>{NETWORK}</strong></div>"""
ACCOUNT = f"""<div class="profile">{ADMIN_PHOTO}<div><strong>{ADMIN_NAME}</strong>
<small>Ваш профиль</small></div></div>"""


def timestamp(value, *, full=False):
    moment = datetime.fromisoformat(value).astimezone(MOSCOW)
    return moment.strftime("%d.%m.%Y · %H:%M МСК" if full else "%d.%m · %H:%M")


def post_html(post):
    return f"""
    <article class="post">
      <div class="profile"><img class="avatar big" src="{AVATAR}" alt="Аватар">
        <div><strong>{escape(post['author_name'])}</strong><small>@{escape(post['author_name'])}</small></div></div>
      <p class="post-text">{escape(post['text'])}</p>
      <time>{timestamp(post['created_at'], full=True)}</time>
    </article>"""


def side_html(author):
    return f"""
    <aside class="aside-card"><div class="cover"></div><div class="about">
      <img class="avatar portrait" src="{AVATAR}" alt=""><small>Автор поста</small>
      <strong>{escape(author)}</strong><small>@{escape(author)}</small>
    </div></aside>"""


def comment_html(item, expanded=False, image="/app/static/moderated.webp", animate=False):
    own = item["source"] == "manual"
    name = ADMIN_NAME if own else item["author_name"]
    initials = "".join(word[0] for word in name.split()[:2])
    color = COLORS[crc32(name.encode()) % len(COLORS)]
    avatar = ADMIN_PHOTO if own else f'<span class="avatar" style="background:{color}">{escape(initials)}</span>'
    status = item["status"]
    toxic = status == "processed" and item["is_toxic"]
    labels = {"pending": "Проверяется", "sending": "Отправка…",
              "send_error": "Не отправлен", "error": "Ошибка проверки"}
    label = labels.get(status)
    badge = f'<span class="state">{label}</span>' if label else ""

    if toxic:
        pixels = '<canvas class="pixel-cloud" aria-hidden="true"></canvas>' if animate else ''
        loading = 'eager' if animate else 'lazy'
        message = (f'<div class="replacement">{pixels}<img loading="{loading}" src="{escape(image)}" '
                   'alt="Изображение вместо токсичного комментария"></div>')
    else:
        text = item["text"]
        if len(text) > 500 and not expanded:
            text = text[:500] + "…"
        message = f'<div class="message">{escape(text)}</div>'

    return f"""
    <article class="comment" data-comment-id="{escape(item['comment_id'])}">
      {avatar}
      <div class="body"><div class="byline"><b>{escape(name)}</b>
      {'<small>вы</small>' if own else ''}<time>{timestamp(item['created_at'])}</time></div>
      {message}{badge}</div>
    </article>"""
