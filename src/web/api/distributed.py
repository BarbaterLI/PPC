import asyncio
import contextlib
import logging
import threading
from typing import Any

from flask import Blueprint, request

from src.web.api.schema import error_response, success_response

logger = logging.getLogger(__name__)

distributed_bp = Blueprint("distributed", __name__, url_prefix="/api/distributed")

_scheduler = None
_scheduler_lock = threading.Lock()
_scheduler_loop = None
_scheduler_thread = None
_scheduler_loop_ready = threading.Event()

_executor = None
_executor_lock = threading.Lock()

_node_service = None
_node_service_lock = threading.Lock()
_node_service_loop = None
_node_service_thread = None


def _get_scheduler():
    return _scheduler


def _ensure_executor(
    tts_backend: str | None = None,
    tts_proxy: str | None = None,
):
    """确保 executor 已初始化（创建 ``MasterUnit`` + ``NodePool``）。

    使用 :func:`_submit_to_loop` 启动 executor 后返回实例。注意：
    因为 web API 是同步 Flask，executor 的所有调用都通过
    ``_submit_to_loop`` 投递到 :data:`_scheduler_loop` 上。

    Args:
        tts_backend: 可选的 TTS backend 覆盖（透传给 ``DistributedTTSExecutor``）。
        tts_proxy: 可选的 TTS proxy 覆盖（透传给 ``DistributedTTSExecutor``）。
    """
    global _executor
    # Validate that existing executor's bound loop is still alive before reusing it.
    if _executor is not None and _scheduler_loop is not None and not _scheduler_loop.is_closed():
        return _executor
    # Executor is stale or missing — reset and rebuild.
    if _executor is not None:
        _executor = None
    if _scheduler_loop is None or _scheduler_loop.is_closed():
        raise RuntimeError("Scheduler loop not running; cannot start executor")
    with _executor_lock:
        if _executor is not None:
            return _executor
        from src.config.manager_core import get_default_manager
        from src.distributed.executor_adapter import DistributedTTSExecutor

        mgr = get_default_manager()
        config = mgr.get_config()

        executor = DistributedTTSExecutor(
            config,
            local_fallback=True,
            tts_backend=tts_backend,
            tts_proxy=tts_proxy,
        )
        _submit_to_loop(executor.initialize(), _scheduler_loop, timeout=30)
        _executor = executor
        return _executor


def _submit_to_loop(coro, loop, timeout=30):
    if loop is None or loop.is_closed():
        raise RuntimeError("Event loop is not available")
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=timeout)


def _run_scheduler_loop():
    global _scheduler_loop
    _scheduler_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_scheduler_loop)
    _scheduler_loop_ready.set()
    try:
        _scheduler_loop.run_forever()
    finally:
        _scheduler_loop.close()


def _cleanup_scheduler_loop():
    global _scheduler_loop, _scheduler_thread
    if _scheduler_loop and not _scheduler_loop.is_closed():
        _scheduler_loop.call_soon_threadsafe(_scheduler_loop.stop)
    _scheduler_loop = None
    _scheduler_thread = None


@distributed_bp.route("/status", methods=["GET"])
def get_cluster_status():
    try:
        scheduler = _get_scheduler()
        node_service_running = _node_service is not None
        if scheduler is None:
            return success_response(
                {
                    "running": False,
                    "node_service_running": node_service_running,
                    "nodes": {"total": 0, "active": 0},
                    "tasks": {"total": 0, "completed": 0, "failed": 0, "pending": 0},
                }
            )

        stats = scheduler.get_stats()
        node_pool_stats = stats.get("node_pool", {})

        return success_response(
            {
                "running": True,
                "node_service_running": node_service_running,
                "nodes": {
                    "total": node_pool_stats.get("total_nodes", 0),
                    "active": node_pool_stats.get("active_nodes", 0),
                },
                "tasks": {
                    "total": stats.get("total_tasks", 0),
                    "completed": stats.get("completed_tasks", 0),
                    "failed": stats.get("failed_tasks", 0),
                    "pending": stats.get("pending_tasks", 0),
                },
            }
        )
    except Exception as e:
        logger.exception("Failed to get cluster status")
        return error_response(str(e), code="CLUSTER_STATUS_ERROR", status_code=500)


@distributed_bp.route("/nodes", methods=["GET"])
def get_nodes():
    try:
        scheduler = _get_scheduler()
        if scheduler is None:
            return success_response([])

        nodes = scheduler.node_pool.get_all_nodes()
        return success_response([n.to_dict() for n in nodes])
    except Exception as e:
        logger.exception("Failed to get nodes")
        return error_response(str(e), code="NODES_GET_ERROR", status_code=500)


@distributed_bp.route("/nodes", methods=["POST"])
def add_node():
    try:
        from src.config.manager_core import get_default_manager

        data = request.get_json() or {}
        host = data.get("host")
        port = data.get("port")
        # 默认并发来自 config.distributed.node_max_concurrency，请求参数可覆盖
        max_concurrency = data.get("max_concurrency") or get_default_manager().get_config().distributed.node_max_concurrency
        node_id = data.get("node_id")

        if not host or not port:
            return error_response("host and port are required", code="MISSING_PARAMS", status_code=400)

        scheduler = _get_scheduler()
        if scheduler is None:
            return error_response("Scheduler not running", code="SCHEDULER_NOT_RUNNING", status_code=400)

        node = _submit_to_loop(
            scheduler.add_node(host, int(port), node_id, int(max_concurrency)),
            _scheduler_loop,
        )

        return success_response(node.to_dict(), status_code=201)
    except Exception as e:
        logger.exception("Failed to add node")
        return error_response(str(e), code="NODE_ADD_ERROR", status_code=500)


@distributed_bp.route("/nodes/<node_id>", methods=["DELETE"])
def remove_node(node_id: str):
    try:
        scheduler = _get_scheduler()
        if scheduler is None:
            return error_response("Scheduler not running", code="SCHEDULER_NOT_RUNNING", status_code=400)

        removed = _submit_to_loop(scheduler.remove_node(node_id), _scheduler_loop)

        if not removed:
            return error_response("Node not found", code="NOT_FOUND", status_code=404)

        return success_response({"removed": True})
    except Exception as e:
        logger.exception("Failed to remove node")
        return error_response(str(e), code="NODE_REMOVE_ERROR", status_code=500)


@distributed_bp.route("/nodes/<node_id>/drain", methods=["POST"])
def drain_node(node_id: str):
    try:
        scheduler = _get_scheduler()
        if scheduler is None:
            return error_response("Scheduler not running", code="SCHEDULER_NOT_RUNNING", status_code=400)

        node = scheduler.node_pool.get_node(node_id)
        if node is None:
            return error_response("Node not found", code="NOT_FOUND", status_code=404)

        from src.distributed.node_pool import NodeStatus

        node.status = NodeStatus.DRAINING

        return success_response(node.to_dict())
    except Exception as e:
        logger.exception("Failed to drain node")
        return error_response(str(e), code="NODE_DRAIN_ERROR", status_code=500)


@distributed_bp.route("/nodes/<node_id>/activate", methods=["POST"])
def activate_node(node_id: str):
    try:
        scheduler = _get_scheduler()
        if scheduler is None:
            return error_response("Scheduler not running", code="SCHEDULER_NOT_RUNNING", status_code=400)

        node = scheduler.node_pool.get_node(node_id)
        if node is None:
            return error_response("Node not found", code="NOT_FOUND", status_code=404)

        from src.distributed.node_pool import NodeStatus

        node.status = NodeStatus.ACTIVE

        return success_response(node.to_dict())
    except Exception as e:
        logger.exception("Failed to activate node")
        return error_response(str(e), code="NODE_ACTIVATE_ERROR", status_code=500)


@distributed_bp.route("/metrics", methods=["GET"])
def get_metrics():
    try:
        scheduler = _get_scheduler()

        active_count = 0
        if scheduler:
            pool_stats = scheduler.get_stats().get("node_pool", {})
            active_count = pool_stats.get("active_nodes", 0)

        # 采集器已下线 —— 仅返回最小占位
        return success_response(
            {
                "cluster": {
                    "active_nodes": active_count,
                    "uptime_seconds": 0,
                },
                "nodes": {},
            }
        )
    except Exception as e:
        logger.exception("Failed to get metrics")
        return error_response(str(e), code="METRICS_ERROR", status_code=500)


@distributed_bp.route("/tasks", methods=["GET"])
def get_tasks():
    try:
        scheduler = _get_scheduler()
        if scheduler is None:
            return success_response([])

        tasks = scheduler.get_all_tasks()
        return success_response([t.to_dict() for t in tasks.values()])
    except Exception as e:
        logger.exception("Failed to get tasks")
        return error_response(str(e), code="TASKS_GET_ERROR", status_code=500)


@distributed_bp.route("/start", methods=["POST"])
def start_scheduler():
    global _scheduler, _scheduler_loop, _scheduler_thread
    try:
        with _scheduler_lock:
            if _scheduler is not None:
                return error_response("Scheduler already running", code="ALREADY_RUNNING", status_code=400)

            from src.config.manager_core import get_default_manager
            from src.distributed.scheduler import DistributedScheduler

            data = request.get_json() or {}
            strategy = data.get("strategy", "round_robin")
            local_execution = data.get("local_execution", True)

            mgr = get_default_manager()
            config = mgr.get_config()

            _scheduler = DistributedScheduler(
                config,
                load_balance_strategy=strategy,
                local_execution=local_execution,
            )

            _scheduler_loop_ready.clear()
            _scheduler_thread = threading.Thread(target=_run_scheduler_loop, daemon=True)
            _scheduler_thread.start()

            if not _scheduler_loop_ready.wait(timeout=5):
                raise RuntimeError("Scheduler event loop failed to start")

            _submit_to_loop(_scheduler.start(), _scheduler_loop)

        return success_response({"status": "started"})
    except Exception as e:
        logger.exception("Failed to start scheduler")
        _scheduler = None
        _cleanup_scheduler_loop()
        return error_response(str(e), code="SCHEDULER_START_ERROR", status_code=500)


@distributed_bp.route("/stop", methods=["POST"])
def stop_scheduler():
    global _scheduler, _executor
    try:
        with _scheduler_lock:
            if _scheduler is None:
                return error_response("Scheduler not running", code="NOT_RUNNING", status_code=400)

            try:
                _submit_to_loop(_scheduler.stop(), _scheduler_loop, timeout=30)
            except Exception as e:
                logger.warning("Scheduler stop raised error (forced shutdown): %s", e)

            _scheduler = None

        # Invalidate the executor BEFORE tearing down the loop so that any
        # concurrent caller observing a stale executor doesn't try to submit
        # to a closed loop.
        with _executor_lock:
            _executor = None

        _cleanup_scheduler_loop()

        return success_response({"status": "stopped"})
    except Exception as e:
        logger.exception("Failed to stop scheduler")
        _scheduler = None
        _cleanup_scheduler_loop()
        return error_response(str(e), code="SCHEDULER_STOP_ERROR", status_code=500)


@distributed_bp.route("/node-service/start", methods=["POST"])
def start_node_service():
    global _node_service, _node_service_loop, _node_service_thread
    try:
        with _node_service_lock:
            if _node_service is not None:
                return error_response("Node service already running", code="ALREADY_RUNNING", status_code=400)

            from src.config.manager_core import get_default_manager
            from src.distributed.node_server import TTSNodeService

            data = request.get_json() or {}
            # 默认只绑定回环地址：未配置 PPC_API_TOKEN 时绑定 0.0.0.0 会被
            # ensure_safe_listen_binding 拒绝（避免暴露无鉴权服务）。需要对外
            # 提供节点服务时显式传 host 并配置 PPC_API_TOKEN。
            host = data.get("host", "127.0.0.1")
            port = data.get("port", 8080)

            mgr = get_default_manager()
            config = mgr.get_config()
            # 默认并发来自 config.distributed.node_max_concurrency，请求参数可覆盖
            max_concurrency = data.get("max_concurrency") or config.distributed.node_max_concurrency

            service = TTSNodeService(config, host, int(port), int(max_concurrency))
            loop = asyncio.new_event_loop()
            _node_service = service
            _node_service_loop = loop

        start_result: dict[str, Any] = {}
        node_service_ready = threading.Event()

        def _clear_service_globals() -> None:
            global _node_service, _node_service_loop, _node_service_thread
            with _node_service_lock:
                if _node_service is service:
                    _node_service = None
                    _node_service_loop = None
                    _node_service_thread = None

        # P2-12: 线程闭包必须持有**局部** loop/service 引用。旧实现直接读全局
        # ``_node_service_loop``，stop 先把它置 None，finally 的判空恒为假，
        # loop.close() 永不执行 → 每次 start/stop 泄漏一个事件循环及其 selector。
        def _run_service():
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(service.start())
                start_result["ok"] = True
                node_service_ready.set()
                loop.run_forever()
            except Exception as e:
                logger.warning("Node service failed: %s", e)
                start_result["error"] = str(e)
                node_service_ready.set()
                # 启动中途失败（已绑定端口/已启动子单元）时回收已占用资源
                if not loop.is_closed() and not loop.is_running():
                    with contextlib.suppress(Exception):
                        loop.run_until_complete(service.stop())
            finally:
                if not loop.is_closed():
                    loop.close()
                # 启动失败或运行期异常退出都恢复「未运行」状态，避免接口
                # 仍显示 running、又因 _node_service 非空拒绝再次启动
                _clear_service_globals()

        service_thread = threading.Thread(target=_run_service, daemon=True)
        with _node_service_lock:
            _node_service_thread = service_thread
        service_thread.start()

        ready = node_service_ready.wait(timeout=10)
        error = "启动超时（10 秒内未就绪）" if not ready else start_result.get("error")

        if error:
            if loop.is_running():
                with contextlib.suppress(Exception):
                    _submit_to_loop(service.stop(), loop, timeout=5)
                with contextlib.suppress(Exception):
                    loop.call_soon_threadsafe(loop.stop)
            service_thread.join(timeout=10)
            _clear_service_globals()
            if not loop.is_closed():
                with contextlib.suppress(Exception):
                    loop.close()
            logger.error("节点服务启动失败: %s", error)
            return error_response(f"节点服务启动失败: {error}", code="NODE_SERVICE_START_ERROR", status_code=500)

        return success_response({"status": "started", "host": host, "port": port})
    except Exception as e:
        logger.exception("Failed to start node service")
        with _node_service_lock:
            failed_loop = _node_service_loop
            _node_service = None
            _node_service_loop = None
            _node_service_thread = None
        # 线程未接管时在此关闭 loop，避免启动异常路径泄漏事件循环。
        if failed_loop is not None and not failed_loop.is_closed() and not failed_loop.is_running():
            with contextlib.suppress(Exception):
                failed_loop.close()
        return error_response(str(e), code="NODE_SERVICE_START_ERROR", status_code=500)


@distributed_bp.route("/node-service/stop", methods=["POST"])
def stop_node_service():
    global _node_service, _node_service_loop, _node_service_thread
    try:
        with _node_service_lock:
            if _node_service is None:
                return error_response("Node service not running", code="NOT_RUNNING", status_code=400)

            # P2-12: 先把引用取到局部再置空全局。旧实现先置空导致
            # ``_run_service`` 的 finally 看不到 loop，永远不会 close()。
            service = _node_service
            loop = _node_service_loop
            thread = _node_service_thread
            _node_service = None
            _node_service_loop = None
            _node_service_thread = None

        # 先停服务协程，再停 loop，最后等线程退出并关闭 loop，避免
        # "Event loop is closed" 噪声（顺序不能颠倒）。
        if loop is not None and not loop.is_closed():
            try:
                _submit_to_loop(service.stop(), loop, timeout=10)
            except Exception as e:
                logger.warning("Node service stop raised error (forced shutdown): %s", e)

            if loop.is_running():
                loop.call_soon_threadsafe(loop.stop)

        if thread is not None and thread.is_alive():
            thread.join(timeout=10)

        return success_response({"status": "stopped"})
    except Exception as e:
        logger.exception("Failed to stop node service")
        with _node_service_lock:
            _node_service = None
            _node_service_loop = None
            _node_service_thread = None
        return error_response(str(e), code="NODE_SERVICE_STOP_ERROR", status_code=500)
