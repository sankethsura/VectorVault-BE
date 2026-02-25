"""RQ Worker entry point.

Run with: python -m worker.worker
"""

import sys
import os
import logging

from redis import Redis
from rq import Worker, Queue

# Ensure the backend directory is in the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Start the RQ worker process that listens for ingestion jobs.

    Connects to Redis and begins polling the 'ingestion' queue for
    new jobs. When a job arrives (enqueued by document_service.upload_document),
    it calls worker.ingestion_pipeline.process_document() to execute
    the full parsing → chunking → embedding → Pinecone upsert pipeline.

    Run with: python -m worker.worker
    Designed to run as a separate process/container alongside the API.
    """
    redis_conn = Redis.from_url(settings.REDIS_URL)
    queues = [Queue("ingestion", connection=redis_conn)]

    logger.info("Starting VectorVault ingestion worker...")
    logger.info(f"Listening on queues: {[q.name for q in queues]}")
    logger.info(f"Redis: {settings.REDIS_URL}")

    worker = Worker(queues, connection=redis_conn)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    main()
