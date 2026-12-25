import asyncio


def put_latest(queue: asyncio.Queue, item) -> None:
    """Put `item` without blocking, dropping the oldest entry if the queue is full."""
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(item)
