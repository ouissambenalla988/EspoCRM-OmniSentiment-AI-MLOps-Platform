"""
Consumer : lit les reviews depuis Kafka, appelle FastAPI ABSA,
cree des tickets EspoCRM pour les aspects negatifs.
"""
import os
import json
import time
import logging
import requests
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable
from prometheus_client import Counter, Histogram, start_http_server

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CONSUMER] %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "amazon-reviews")
KAFKA_GROUP_ID = os.getenv("KAFKA_GROUP_ID", "omnisentiment-consumer")
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://fastapi-absa:8000")
ESPOCRM_URL = os.getenv("ESPOCRM_URL", "http://espocrm:80")
ESPOCRM_API_KEY = os.getenv("ESPOCRM_API_KEY", "")
METRICS_PORT = int(os.getenv("METRICS_PORT", "8081"))

# ── Prometheus metrics ────────────────────────────────────────────
messages_consumed = Counter("kafka_messages_consumed_total", "Total messages consommes depuis Kafka")
messages_errored = Counter("kafka_messages_error_total", "Total erreurs de traitement")
tickets_created = Counter("espocrm_tickets_created_total", "Nombre de tickets crees dans EspoCRM")
processing_time = Histogram(
    "kafka_message_processing_seconds",
    "Temps de traitement par message",
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30],
)


# ── ABSA client ──────────────────────────────────────────────────
def analyze_review(review):
    url = f"{FASTAPI_URL}/analyze"
    try:
        resp = requests.post(url, json={
            "text": review["text"],
            "review_id": review.get("review_id", ""),
            "product_id": review.get("product_id", ""),
            "product_title": review.get("product_title", ""),
        }, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        aspects = data.get("aspects", [])
        log.info("ABSA terminee pour %s: %d aspects", review.get("review_id"), len(aspects))
        return data
    except Exception as e:
        log.error("Erreur appel FastAPI pour %s: %s", review.get("review_id"), e)
        return None


# ── EspoCRM client ───────────────────────────────────────────────
def determine_priority(negatives):
    max_conf = negatives[0]["confidence"]
    count = len(negatives)
    if max_conf >= 0.9 and count >= 3:
        return "Urgent"
    if max_conf >= 0.85 or count >= 2:
        return "High"
    if max_conf >= 0.7:
        return "Normal"
    return "Low"


def create_negative_tickets(absa):
    if not absa or not absa.get("aspects"):
        return

    negatives = sorted(
        [a for a in absa["aspects"] if a.get("sentiment") == "negative"],
        key=lambda a: a.get("confidence", 0),
        reverse=True,
    )

    if not negatives:
        log.info("Aucun aspect negatif pour review %s — pas de ticket", absa.get("review_id"))
        return

    log.info("Review %s: %d aspects negatifs, creation ticket EspoCRM...",
             absa.get("review_id"), len(negatives))

    desc = f"**Review ID:** {absa.get('review_id', '')}\n"
    desc += f"**Produit:** {absa.get('product_title', '')} ({absa.get('product_id', '')})\n"
    desc += f"**Texte:** {absa.get('text', '')}\n\n"
    desc += "**Aspects negatifs (du pire au moins pire):**\n"
    for i, neg in enumerate(negatives, 1):
        conf_pct = neg.get("confidence", 0) * 100
        desc += f'{i}. **{neg["aspect"]}** — confiance: {conf_pct:.2f}% — "{neg.get("sentence", "")}"\n'

    priority = determine_priority(negatives)
    product = absa.get("product_title") or absa.get("product_id") or "?"
    case_name = f"[ABSA] Avis negatif — {product} — {negatives[0]['aspect']}"

    case_data = {
        "name": case_name,
        "status": "New",
        "priority": priority,
        "description": desc,
    }

    try:
        resp = requests.post(
            f"{ESPOCRM_URL}/api/v1/Case",
            json=case_data,
            headers={"Content-Type": "application/json", "X-Api-Key": ESPOCRM_API_KEY},
            timeout=15,
        )
        if resp.ok:
            tickets_created.inc()
            log.info("Ticket EspoCRM cree (priorite: %s) pour review %s",
                     priority, absa.get("review_id"))
        else:
            log.error("EspoCRM reponse %s: %s", resp.status_code, resp.text[:200])
    except Exception as e:
        log.error("Erreur creation ticket EspoCRM pour %s: %s", absa.get("review_id"), e)


# ── Kafka consumer ───────────────────────────────────────────────
def wait_for_kafka(max_retries=30, delay=5):
    for i in range(max_retries):
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC,
                bootstrap_servers=KAFKA_BROKER,
                group_id=KAFKA_GROUP_ID,
                value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                auto_offset_reset="latest",
                enable_auto_commit=True,
            )
            log.info("Connecte a Kafka (%s), abonne au topic '%s'", KAFKA_BROKER, KAFKA_TOPIC)
            return consumer
        except NoBrokersAvailable:
            log.warning("Kafka indisponible, tentative %d/%d...", i + 1, max_retries)
            time.sleep(delay)
    raise RuntimeError("Impossible de se connecter a Kafka")


def run():
    log.info("Demarrage metrics Prometheus sur :%d", METRICS_PORT)
    start_http_server(METRICS_PORT)

    consumer = wait_for_kafka()
    log.info("En attente de messages...")

    for message in consumer:
        messages_consumed.inc()
        start = time.time()

        try:
            review = message.value
            text_preview = (review.get("text", "") or "")[:60]
            log.info('Review recue: %s — "%s..."', review.get("review_id"), text_preview)

            absa = analyze_review(review)
            if absa:
                create_negative_tickets(absa)
        except Exception as e:
            messages_errored.inc()
            log.error("Erreur traitement message: %s", e)
        finally:
            elapsed = time.time() - start
            processing_time.observe(elapsed)


if __name__ == "__main__":
    run()
