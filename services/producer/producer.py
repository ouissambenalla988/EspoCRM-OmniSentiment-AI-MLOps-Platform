"""
Producer : lit les reviews Amazon depuis un CSV et les envoie aleatoirement vers Kafka.
"""
import os
import csv
import json
import time
import random
import logging
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PRODUCER] %(message)s")
log = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "amazon-reviews")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
DELAY_SECONDS = int(os.getenv("DELAY_SECONDS", "5"))
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "0"))
DATA_DIR = "/app/data"


def wait_for_kafka(max_retries=30, delay=5):
    for i in range(max_retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
            )
            log.info("Connecte a Kafka (%s)", KAFKA_BROKER)
            return producer
        except NoBrokersAvailable:
            log.warning("Kafka indisponible, tentative %d/%d...", i + 1, max_retries)
            time.sleep(delay)
    raise RuntimeError("Impossible de se connecter a Kafka")


def find_data_file():
    """Trouve le fichier de donnees (CSV ou JSON) dans /app/data/."""
    for ext in (".csv", ".json"):
        for f in os.listdir(DATA_DIR):
            if f.endswith(ext):
                return os.path.join(DATA_DIR, f), ext
    return None, None


def load_csv(filepath):
    """Charge les reviews depuis un CSV Amazon."""
    reviews = []
    with open(filepath, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        log.info("Colonnes CSV detectees: %s", columns)

        for i, row in enumerate(reader):
            text = row.get("text", "").strip()
            if not text or len(text) < 20:
                continue
            reviews.append({
                "review_id": row.get("review_id") or row.get("asin", f"CSV_{i:05d}") + f"_{i}",
                "product_id": row.get("parent_asin") or row.get("product_id") or row.get("asin", ""),
                "product_title": row.get("title") or row.get("product_title", ""),
                "rating": int(float(row.get("rating", 3))),
                "text": text,
            })
    return reviews


def load_json(filepath):
    """Charge les reviews depuis un JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        data = [data]
    reviews = []
    for i, row in enumerate(data):
        text = (row.get("text") or "").strip()
        if not text or len(text) < 20:
            continue
        reviews.append({
            "review_id": row.get("review_id", f"JSON_{i:05d}"),
            "product_id": row.get("parent_asin") or row.get("product_id", ""),
            "product_title": row.get("title") or row.get("product_title", ""),
            "rating": int(float(row.get("rating", 3))),
            "text": text,
        })
    return reviews


def run():
    filepath, ext = find_data_file()
    if filepath is None:
        log.error("Aucun fichier .csv ou .json trouve dans %s", DATA_DIR)
        log.error("Placez votre fichier amazon_reviews.csv dans le dossier data/")
        return

    log.info("Fichier detecte: %s", filepath)
    if ext == ".csv":
        reviews = load_csv(filepath)
    else:
        reviews = load_json(filepath)

    if not reviews:
        log.error("Aucune review valide dans %s", filepath)
        return

    log.info("Charge %d reviews depuis %s", len(reviews), os.path.basename(filepath))
    producer = wait_for_kafka()

    max_info = f", max={MAX_MESSAGES}" if MAX_MESSAGES > 0 else ", illimite"
    log.info("Demarrage du producer (batch=%d, delay=%ds%s)", BATCH_SIZE, DELAY_SECONDS, max_info)
    total_sent = 0

    while True:
        batch = random.sample(reviews, min(BATCH_SIZE, len(reviews)))

        for review in batch:
            message = {
                **review,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            producer.send(KAFKA_TOPIC, key=review["review_id"], value=message)
            total_sent += 1

        producer.flush()
        log.info("Batch envoye: %d reviews aleatoires (total: %d)", len(batch), total_sent)

        if MAX_MESSAGES > 0 and total_sent >= MAX_MESSAGES:
            log.info("Limite atteinte (%d messages). Arret du producer.", MAX_MESSAGES)
            break

        time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    run()
