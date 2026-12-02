"""The step helpers for the timer case rows (tests/timer_cases.py and the tests/timer_rows_*.py files)."""


def S(user, args, expect, talk=None):
    return {"user": user, "args": args, "expect": expect, "talk": talk}


SET = lambda at, day, label="x": {"action": "set", "at": at, "day": day, "label": label}  # noqa: E731
DUR = lambda d, label="x": {"action": "set", "duration": d, "label": label}  # noqa: E731
CAN = lambda label: {"action": "cancel", "label": label}  # noqa: E731
