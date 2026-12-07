import logging
import time


class Progress:
    def __init__(self, stage, total):
        self.stage = stage
        self.total = total
        self.started = time.monotonic()
        self.last_report = self.started
        logging.info('%s: начало, всего %s', stage, total)

    def update(self, completed):
        now = time.monotonic()
        if completed != 1 and completed != self.total and now - self.last_report < 30:
            return
        elapsed = now - self.started
        remaining = elapsed / completed * (self.total - completed) if completed else 0
        logging.info('%s: %s/%s, прошло %.1f мин, осталось ≈ %.1f мин',
                     self.stage, completed, self.total, elapsed / 60, remaining / 60)
        self.last_report = now
