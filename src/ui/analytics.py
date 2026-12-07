import pandas as pd
import requests
import streamlit as st


STATUS = {'running': 'Обучается', 'published': 'Опубликован', 'rejected': 'Отклонён',
          'failed': 'Ошибка', 'skipped': 'Пропущен', 'cancelled': 'Остановлен', 'timed_out': 'Лимит времени'}


def render_overview(get, filters):
    summary = get('/analytics/overview', **filters)
    columns = st.columns(3)
    columns[0].metric('Комментарии', summary['total'])
    columns[1].metric('В очереди', summary['pending'])
    ratio = summary['toxic_ratio']
    columns[2].metric('Токсичные', f'{ratio:.1%}' if ratio is not None else '-')
    st.caption(f"Ошибки: {summary['errors']}")


def render_flow_charts(get, filters):
    st.subheader('Поток')
    rows = get('/analytics/volume', **filters)
    if rows:
        frame = pd.DataFrame(rows).rename(columns={'time': 'Время', 'count': 'Все', 'toxic': 'Токсичные'})
        frame['Время'] = pd.to_datetime(frame['Время'])
        st.line_chart(frame, x='Время', y=['Все', 'Токсичные'])
    else:
        st.caption('Нет данных')
    st.subheader('Скоры')
    rows = get('/analytics/scores', **filters)
    if rows:
        frame = pd.DataFrame(rows).rename(columns={'score': 'Скор', 'count': 'Комментарии'})
        frame['Скор'] = frame['Скор'].astype(float)
        st.bar_chart(frame, x='Скор', y='Комментарии')
    else:
        st.caption('Нет данных')


def render_training_data_status(get):
    st.subheader('Данные')
    data = get('/analytics/training-data')
    columns = st.columns(3)
    for column, label, key in zip(columns, ('Обучение', 'Получено', 'Резерв'), ('train', 'received', 'remaining')):
        column.metric(label, data[key])
    st.caption(f"Начальные: {data['initial']} · Валидация: {data['validation']} · Тест: {data['test']}")


def render_model_comparison(details):
    evaluations = details['evaluations']
    if evaluations:
        st.subheader('Качество')
        rows = []
        for item in evaluations:
            metrics = item['metrics']
            rows.append({'Модель': item['version'], 'Примеры': metrics['count'], 'F1': metrics['f1'],
                         'Точность': metrics['precision'], 'Полнота': metrics['recall'],
                         'ROC-AUC': metrics['roc_auc'], 'PR-AUC': metrics['pr_auc'], 'Ошибка': metrics['loss']})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption('Одна фиксированная валидационная выборка')


def render_training_history(get):
    st.subheader('Запуски')
    runs = get('/training/runs')
    if not runs:
        st.caption('Обучение ещё не запускалось')
        return
    rows = [{'Запуск': row['run_id'], 'Начало': row['started_at'],
             'Статус': STATUS.get(row['status'], row['status']), 'Этап': row.get('stage') or '-', 'Причина': row['reason'] or '-'} for row in runs]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    run_id = st.selectbox('Запуск', [row['run_id'] for row in runs])
    render_model_comparison(get('/training/runs/' + run_id))


def render_analytics(get):
    st.title('Аналитика')
    if st.button('Обновить'):
        st.rerun()
    try:
        hours = st.selectbox('Период', [1, 6, 24, 168], index=2, format_func=lambda value: f'{value} ч')
        source = st.selectbox('Источник', ['Все', 'Симулятор', 'Вручную'])
        version = st.selectbox('Модель', ['Все'] + get('/analytics/versions'))
        filters = dict(hours=hours)
        if source != 'Все':
            filters['source'] = 'simulator' if source == 'Симулятор' else 'manual'
        if version != 'Все':
            filters['version'] = version
        render_overview(get, filters)
        render_flow_charts(get, filters)
        render_training_data_status(get)
        quality = get('/models/metrics')
        st.caption('Выбрана модель: ' + quality['selected'])
        active = [item for item in quality['items'] if item['version'] == quality['selected']]
        if active:
            metrics = active[0]['metrics']
            columns = st.columns(3)
            for column, key, label in zip(columns, ('f1', 'precision', 'recall'), ('F1', 'Точность', 'Полнота')):
                column.metric(label, f'{metrics[key]:.6f}')
            st.caption(f"Валидация: {metrics['count']}")
        render_training_history(get)
    except requests.RequestException:
        st.warning('Не удалось загрузить данные')
