// One audio context per tab. Streamlit calls this renderer again when the feed updates.
export default function ({data}) {
    if (!window.moderationSound) {
        const context = new AudioContext();
        const clip = fetch('/app/static/sounds/faaah.mp3')
            .then(response => response.arrayBuffer())
            .then(bytes => context.decodeAudioData(bytes));
        window.moderationSound = {
            context, clip, nextStart: 0, previous: new Set(), muted: false,
        };
        installSoundNotice(window.moderationSound);
    }
    const player = window.moderationSound;

    for (const [id, text] of Object.entries(data)) {
        if (!player.previous.has(id)) animateComment(id, text, player);
    }
    player.previous = new Set(Object.keys(data));
}

function installSoundNotice(player) {
    const {context} = player;
    const notice = document.createElement('aside');
    notice.className = 'sound-notice';
    notice.setAttribute('aria-label', 'Звук модерации');
    notice.innerHTML = `
        <span>ВКЛЮЧИ ЗВУК!</span>
        <div>
            <button type="button" class="sound-enable">Включить звук</button>
            <button type="button" class="sound-later">Не сейчас</button>
        </div>`;
    const update = () => {
        notice.hidden = player.muted || !['suspended', 'interrupted'].includes(context.state);
    };
    const unlock = () => {
        if (!player.muted && !notice.hidden) {
            context.resume().catch(error => console.warn('Could not resume moderation audio', error));
        }
    };
    notice.querySelector('.sound-enable').onclick = unlock;
    notice.querySelector('.sound-later').onclick = () => {
        player.muted = true;
        update();
    };
    context.addEventListener('statechange', update);
    update();
    document.body.append(notice);

    document.addEventListener('click', event => {
        if (!notice.contains(event.target)) unlock();
    }, true);
    document.addEventListener('keydown', event => {
        if (event.target.matches?.('textarea, input, [contenteditable="true"]')) unlock();
    }, true);
}


// Streamlit updates the component and the comment cards separately in the same feed refresh.
function animateComment(id, text, player) {
    const deadline = performance.now() + 800;
    function findCard() {
        const canvas = document.querySelector(`[data-comment-id="${CSS.escape(id)}"] .pixel-cloud`);
        if (!canvas && performance.now() < deadline) {
            requestAnimationFrame(findCard);
            return;
        }
        if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) {
            playImpact(player);
            return;
        }
        const image = canvas.nextElementSibling;
        image.decode().then(() => throwMeme(image, canvas, text, player), () => playImpact(player));
    }
    findCard();
}

function throwMeme(image, canvas, text, player) {
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const box = image.getBoundingClientRect();
    if (reducedMotion.matches || !box.width || box.bottom <= 0 || box.top >= innerHeight) {
        playImpact(player);
        return;
    }

    // The flying copy can cross the edges of the feed. The original reserves its landing spot.
    const flyer = image.cloneNode();
    flyer.className = 'flying-meme';
    flyer.alt = '';
    flyer.setAttribute('aria-hidden', 'true');
    document.body.append(flyer);
    image.style.opacity = '0';
    scatter(canvas, text);

    const id = image.closest('[data-comment-id]').dataset.commentId;
    const selector = `[data-comment-id="${CSS.escape(id)}"] .replacement img`;
    const zoom = Math.max(3, Math.min(innerWidth / box.width, innerHeight / box.height) * .95);
    const start = performance.now();
    function frame(now) {
        const progress = Math.min(1, Math.max(0, (now - start - 75) / 480));
        // A Streamlit refresh can replace the target while the copy is in flight.
        if (!image.isConnected) {
            const replacement = document.querySelector(selector);
            if (replacement) {
                image = replacement;
                image.style.opacity = '0';
            }
        }
        const target = image.getBoundingClientRect();
        const visible = image.isConnected && target.bottom > 0 && target.top < innerHeight;
        if (progress < 1 && visible && !reducedMotion.matches) {
            // Perspective projection brings a close-up at the lens down to the size of the card.
            const depth = 1 - progress * progress;
            const scale = 1 / (1 - depth * (1 - 1 / zoom));
            const x = target.left + (innerWidth * .59 - target.width / 2 - target.left) * depth;
            const y = target.top + (innerHeight * .40 - target.height / 2 - target.top) * depth;
            flyer.style.width = target.width + 'px';
            flyer.style.height = target.height + 'px';
            flyer.style.opacity = Math.min(1, progress * 8);
            flyer.style.transform = `translate(${x}px, ${y}px) scale(${scale})
                perspective(800px) rotateY(${-28 * depth}deg) rotateZ(${-14 * depth}deg)`;
            requestAnimationFrame(frame);
            return;
        }

        flyer.remove();
        image.style.opacity = '';
        playImpact(player);
        if (visible && !reducedMotion.matches) {
            image.animate([
                {transform: 'scale(1.15, .8)'}, {transform: 'scale(.96, 1.06)'}, {transform: 'none'},
            ], {duration: 190, easing: 'ease-out'});
            image.closest('.st-key-timeline')?.animate({
                transform: [
                    'translate(-14px, 18px)', 'translate(12px, -13px)',
                    'translate(-9px, 9px)', 'translate(6px, -6px)',
                    'translate(-4px, 4px)', 'translate(2px, -2px)',
                    'translate(-1px, 1px)', 'none',
                ],
            }, {duration: 460, easing: 'ease-out'});
        }
    }
    frame(start);
}

function scatter(canvas, text) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    canvas.width = width;
    canvas.height = height;
    if (!width || !height) return;

    // Sample the ink of the actual glyphs so particles begin in the shape of the comment.
    const ctx = canvas.getContext('2d');
    ctx.font = `15px ${getComputedStyle(canvas).fontFamily}`;
    ctx.fillStyle = getComputedStyle(canvas).color;
    let line = '', y = 16;
    for (const letter of text) {
        if (letter === '\n' || ctx.measureText(line + letter).width > width) {
            ctx.fillText(line, 0, y);
            line = '';
            y += 22;
            if (y > height) break;
        }
        if (letter !== '\n') line += letter;
    }
    ctx.fillText(line, 0, y);

    const ink = ctx.getImageData(0, 0, width, height).data;
    const grains = [];
    for (let y = 0; y < height; y += 2) {
        for (let x = 0; x < width; x += 2) {
            if (ink[(y * width + x) * 4 + 3] > 32) {
                grains.push([x, y, (Math.random() - .4) * 100, (Math.random() - .65) * 80]);
            }
        }
    }
    const start = performance.now();
    function draw(now) {
        if (!canvas.isConnected) return;
        const t = Math.min(1, Math.max(0, (now - start - 55) / 395));
        ctx.clearRect(0, 0, width, height);
        ctx.globalAlpha = 1 - t;
        for (const [x, y, dx, dy] of grains) {
            ctx.fillRect(x + dx * t, y + dy * t + 60 * t * t, 2, 2);
        }
        if (t < 1) requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
}

function playImpact(player) {
    const ctx = player.context;
    if (player.muted || ctx.state !== 'running') return;
    const impact = ctx.currentTime;

    // A short bass hit lands with each image, even when two voice clips queue together.
    const thud = ctx.createOscillator();
    const volume = ctx.createGain();
    thud.frequency.setValueAtTime(105, impact);
    thud.frequency.exponentialRampToValueAtTime(42, impact + .14);
    volume.gain.setValueAtTime(.001, impact);
    volume.gain.exponentialRampToValueAtTime(.28, impact + .008);
    volume.gain.exponentialRampToValueAtTime(.001, impact + .16);
    thud.connect(volume).connect(ctx.destination);
    thud.start(impact);
    thud.stop(impact + .17);

    player.clip.then(clip => {
        const sound = ctx.createBufferSource();
        sound.buffer = clip;
        sound.connect(ctx.destination);
        const start = Math.max(ctx.currentTime, impact, player.nextStart);
        sound.start(start);
        player.nextStart = start + clip.duration;
    });
}
