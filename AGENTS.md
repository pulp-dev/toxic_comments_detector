# Repository Guidelines

## Project Structure

The FastAPI service in `src/api/` and the dataset simulator in `src/simulator/` publish to Kafka’s `comments.created` topic. The worker in `src/worker/` scores each comment and publishes to `comments.scored`. The writer in `src/storage/` consumes both topics and updates one PostgreSQL row per `comment_id`. Shared event and Kafka code lives in `src/events.py` and `src/bus.py`.

The Streamlit feed lives in `src/ui/`. Edit `views.py` for card markup, `style.css` for layout, and `moderation.js` for animation and audio. Images and sound belong in `src/ui/static/`. Bootstrap downloads pinned assets into the Git-ignored `dataset/` and `model_registry/` directories. Update asset revisions and checksums in `src/assets.py`.

## Local Development

Run these commands from the repository root.

- `docker compose up -d --build` builds and starts the stack. The first run needs internet access to fetch the model and dataset. Open the [feed](http://localhost:8501) or [API docs](http://localhost:8000/docs).
- `docker compose logs -f worker writer` follows inference and persistence logs.
- `docker compose down` stops the stack and preserves the Kafka and PostgreSQL volumes.

## Coding Style

Use four-space indentation, `snake_case` for Python modules and functions, `PascalCase` for classes, and `camelCase` for JavaScript functions. Match formatting to the surrounding module. Keep related logic together and pin new Python dependencies in the relevant file under `requirements/`.

## Testing

Run `docker compose --profile test run --build --rm tests` for pytest with PostgreSQL and the real model. Name tests `tests/test_<area>.py` and functions `test_<behavior>`. The suite runs without a percentage coverage gate. When changing persistence, test duplicate deliveries and a score arriving before its original comment.

For animation or sound changes, run `python -m pytest tests/browser_impact.py` with Playwright and Chrome installed. For end-to-end checks, use the separate `smoke-*` Compose project described in the [README](README.md#тесты).

## Commits and Pull Requests

For the repository’s first commits, use short imperative subjects such as `Preserve scores on Kafka redelivery`. In a pull request, describe the behavior change, list the tests run, and link any related issue. Include a screenshot or short recording for visible feed changes.
