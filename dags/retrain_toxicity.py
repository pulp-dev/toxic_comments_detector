import os
import time
from datetime import datetime, timedelta

import requests
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context


@dag(dag_id='retrain_toxicity', description='Дообучение',
     schedule=os.getenv('TRAINING_SCHEDULE') or '*/10 * * * *',
     start_date=datetime(2026, 1, 1), catchup=False, max_active_runs=1,
     default_args={'retries': 0, 'retry_delay': timedelta(minutes=1)},
     tags=['Обучение'])
def retrain_toxicity():
    @task(task_id='train_and_evaluate')
    def train_and_evaluate():
        run_id = get_current_context()['run_id']
        response = requests.post('http://trainer:8002/runs', json={'run_id': run_id}, timeout=15)
        response.raise_for_status()
        key = response.json()['run_id']
        while True:
            response = requests.get('http://trainer:8002/runs/' + key, timeout=15)
            response.raise_for_status()
            state = response.json()
            if not state['active']:
                record = state['run']
                if not record or record['status'] in ('running', 'failed'):
                    raise RuntimeError(record['reason'] if record else 'Запуск прерван')
                return {'run_id': key, 'status': record['status']}
            time.sleep(5)

    train_and_evaluate()


retrain_toxicity()
