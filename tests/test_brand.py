from src.ui.views import ACCOUNT, ADMIN_AVATAR, BRAND, comment_html


def test_previous_manual_messages_show_the_current_profile():
    item = {
        'comment_id': 'historical-comment', 'text': 'Привет!', 'source': 'manual', 'author_name': 'Старое имя',
        'created_at': '2026-12-05T00:00:00+00:00', 'status': 'processed', 'is_toxic': False,
    }
    for fragment in [ACCOUNT, comment_html(item)]:
        assert 'Админ' in fragment and ADMIN_AVATAR in fragment
        assert 'Старое имя' not in fragment

    simulated = comment_html(dict(item, author_name='Сонный Барсук', source='simulator'))
    assert 'Сонный Барсук' in simulated and ADMIN_AVATAR not in simulated
    assert 'BEST SOCIAL NETWORK EVER' in BRAND
