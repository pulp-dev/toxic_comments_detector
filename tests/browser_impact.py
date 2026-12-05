"""Run explicitly with Playwright and Chrome: pytest tests/browser_impact.py"""
import base64
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright


UI = Path(__file__).resolve().parents[1] / 'src/ui'


@pytest.fixture(scope='module')
def browser():
    with sync_playwright() as playwright:
        with playwright.chromium.launch(channel='chrome') as chrome:
            yield chrome


@pytest.mark.parametrize('width, motion', [(1440, 'no-preference'), (390, 'no-preference'), (390, 'reduce')])
def test_meme_lands_at_its_comment(browser, width, motion):
    page = browser.new_page(viewport={'width': width, 'height': 850}, reduced_motion=motion)
    picture = base64.b64encode((UI / 'static/replacements/02-smirk.png').read_bytes()).decode()
    page.set_content(f"""
        <section class="st-key-timeline" style="padding-top: 450px">
          <article data-comment-id="123"><div class="replacement">
            <canvas class="pixel-cloud"></canvas><img src="data:image/png;base64,{picture}">
          </div></article>
        </section>""")
    page.add_style_tag(path=UI / 'style.css')
    module = base64.b64encode((UI / 'moderation.js').read_bytes()).decode()
    page.evaluate("""async url => {
        const {default: render} = await import(url);
        const context = new AudioContext();
        await context.suspend();
        window.moderationSound = {context, previous: new Set()};
        window.trace = {largest: 0, impacts: 0};
        const target = document.querySelector('.replacement img');
        const animate = Element.prototype.animate;
        Element.prototype.animate = function(...args) {
            const animation = animate.apply(this, args);
            if (this.matches('.st-key-timeline')) {
                trace.impacts++;
                window.shake = animation;
            }
            return animation;
        };
        function sample() {
            const flyer = document.querySelector('body > .flying-meme');
            if (flyer && Number(getComputedStyle(flyer).opacity) > .5) {
                const ratio = flyer.getBoundingClientRect().width / document.querySelector('.replacement img').offsetWidth;
                trace.largest = Math.max(trace.largest, ratio);
            }
            requestAnimationFrame(sample);
        }
        sample();
        await target.decode();
        render({data: {'123': 'Реплика'}});
    }""", 'data:text/javascript;base64,' + module)

    if motion == 'reduce':
        page.wait_for_timeout(850)
        assert page.evaluate('trace') == {'largest': 0, 'impacts': 0}
    else:
        if width == 390:
            page.wait_for_function('trace.largest > 2.5')
            page.locator('.replacement img').evaluate("img => img.replaceWith(img.cloneNode())")
        page.wait_for_function('trace.impacts === 1', timeout=5000)
        assert page.evaluate('trace.largest') > 2.5
        offsets = page.evaluate("""async () => {
            await shake.finished;
            return shake.effect.getKeyframes().map(frame => new DOMMatrix(frame.transform).m42);
        }""")
        assert max(offsets) - min(offsets) >= 25
        assert sum(a * b < 0 for a, b in zip(offsets, offsets[1:])) >= 4
        assert page.locator('.st-key-timeline').evaluate("el => getComputedStyle(el).transform") == 'none'
    assert page.locator('.flying-meme').count() == 0
    assert page.locator('.replacement img').evaluate("img => getComputedStyle(img).opacity") == '1'
    page.close()


@pytest.mark.parametrize('gesture', ['click', 'type'])
def test_interacting_with_comment_field_unlocks_sound(browser, gesture):
    page = browser.new_page()
    page.route('**/moderation.js', lambda route: route.fulfill(path=UI / 'moderation.js', content_type='text/javascript'))
    page.route('**/faaah.mp3', lambda route: route.fulfill(path=UI / 'static/sounds/faaah.mp3'))
    page.route('https://feed.test/', lambda route: route.fulfill(content_type='text/html', body="""
        <textarea aria-label="Комментарий" autofocus></textarea>
        <script type="module">
          import render from '/moderation.js';
          render({data: {}});
        </script>"""))
    page.goto('https://feed.test/')
    page.evaluate("() => moderationSound.context.suspend()")

    if gesture == 'click':
        page.get_by_role('textbox').click()
    else:
        page.get_by_role('textbox').press('a')
    page.wait_for_function("moderationSound.context.state === 'running'", timeout=5000)
    assert page.evaluate("moderationSound.clip.then(clip => clip.duration)") > 0
    page.close()
