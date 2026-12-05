"""The live first page and the history explicitly opened by this reader."""

from pathlib import Path
from urllib.parse import quote
from zlib import crc32

import streamlit as st

PAGE_SIZE = 50
STATIC = Path(__file__).with_name('static')


class Timeline:
    def __init__(self):
        self.rows = []
        self.cursor = None
        self.history_open = False
        self.loaded = False

    def older(self, get, cursor):
        if not cursor or cursor != self.cursor:
            return
        page = get('/comments', limit=PAGE_SIZE, before=cursor)
        self.rows.extend(page['items'])
        self.cursor = page['next_cursor']
        self.history_open = True

    def refresh(self, get):
        page = get('/comments', limit=PAGE_SIZE, before=None)
        head = page['items']
        head_ids = {row['comment_id'] for row in head}

        # Rows prepended during a live session may already have been scored by the worker.
        fresh = set()
        if self.loaded and not self.rows:
            fresh = head_ids
        elif self.rows and self.rows[0]['comment_id'] in head_ids:
            for row in head:
                if row['comment_id'] == self.rows[0]['comment_id']:
                    break
                fresh.add(row['comment_id'])

        if self.history_open and any(row['comment_id'] in head_ids for row in self.rows):
            # Live inserts shift the page boundary. Keep everything already read below it.
            history = [row for row in self.rows if row['comment_id'] not in head_ids]
            self.rows = head + history
            for i, row in enumerate(history, len(head)):
                if row['status'] == 'pending':
                    self.rows[i] = get('/comments/' + row['comment_id'])
        else:
            self.rows = head
            self.cursor = page['next_cursor']
            self.history_open = False

        self.loaded = True
        return fresh


def replacement_urls(directory=STATIC / 'replacements'):
    extensions = {'.png', '.jpg', '.jpeg', '.webp', '.gif'}
    images = [f'/app/static/replacements/{quote(file.name)}' for file in sorted(directory.glob('*'))
              if file.is_file() and file.suffix.lower() in extensions]
    return images or ['/app/static/moderated.webp']


def pick_image(comment_id, urls):
    return urls[crc32(str(comment_id).encode()) % len(urls)]


# A native component inside the page can observe when the reader reaches its end.
# Its button also supports keyboard navigation and retrying a failed history request.
scroll_end = st.components.v2.component(
    'feed_scroll_end', isolate_styles=False,
    html='<button type="button" class="feed-sentinel">Загрузить ещё</button>',
    js="""
    export default function ({parentElement, data, setTriggerValue}) {
        const button = parentElement.querySelector('button');
        const load = () => setTriggerValue('older', data);
        button.onclick = load;
        const observer = new IntersectionObserver(([entry]) => {
            if (entry.isIntersecting && button.dataset.requested !== data) {
                button.dataset.requested = data;
                load();
            }
        });
        observer.observe(button);
        return () => observer.disconnect();
    }
    """,
)


moderation_effect = st.components.v2.component(
    'moderation_effect',
    js=Path(__file__).with_name('moderation.js').read_text(encoding='utf-8'),
)
