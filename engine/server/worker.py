"""Engine thread <-> async server bridge (M4).

The engine loop runs in a dedicated thread while FastAPI endpoints are async.
Streaming tokens are delivered through per-request queues using
``asyncio.loop.call_soon_threadsafe``; cancellation sets a flag that the
scheduler observes and frees KV blocks + adapter references.

TODO(M4): implement after the engine loop is stable.
"""
