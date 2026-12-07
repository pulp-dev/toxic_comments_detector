import logging
import os

from src.assets import prepare_assets
from src.bus import create_topics
from src.storage.repository import Repository


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    Repository(os.environ["DATABASE_URL"]).create_schema()
    create_topics()
    prepare_assets()
    from src.training.setup import prepare_training
    prepare_training()
    logging.info("Topics, database and local assets are ready")
