import os

from prometheus_client import Counter, Gauge, Histogram, start_http_server

INFERENCE = Histogram('comment_inference_seconds', 'Время оценки', buckets=(.01, .05, .1, .25, .5, 1, 2, 5, 10, 30))
DELIVERY = Histogram('comment_delivery_seconds', 'Время доставки')
WRITES = Histogram('comment_write_seconds', 'Время записи')
RESULTS = Counter('comment_results_total', 'Результаты', ['status'])
ERRORS = Counter('comment_errors_total', 'Ошибки', ['stage'])
DB_RESULTS = Counter('comment_writes_total', 'Записи', ['result'])
SCORES = Histogram('comment_score', 'Скоры', buckets=tuple(i / 20 for i in range(21)))
LAST_SUCCESS = Gauge('comment_last_success_seconds', 'Последний результат')
SWITCH = Gauge('comment_model_switch_seconds', 'Смена модели')


def start_metrics_server():
    start_http_server(int(os.getenv('METRICS_PORT', '9100')))


def record_model_switch():
    SWITCH.set_to_current_time()
