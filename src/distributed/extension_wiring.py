"""分布式调度器的扩展接线（负载均衡 / 健康检查 / 任务调度 / 指标导出 / 执行器）。

背景
----
``ExtensionType`` 里 5 个分布式相关类型（``LOAD_BALANCE_STRATEGY`` /
``HEALTH_CHECK_STRATEGY`` / ``TASK_SCHEDULING_STRATEGY`` / ``METRICS_EXPORTER`` /
``EXECUTOR``）自始没有任何生产消费者——扩展加载成功后永远不生效。其中
``LoadBalancer`` 其实早已支持注入自定义策略（``custom_strategy``），只是没人把
扩展喂给它。

本模块把这些类型接到 :class:`~src.distributed.scheduler.DistributedScheduler`
上。**没有任何对应扩展时，所有接线点都是空操作**，调度行为与接线前完全一致；
扩展抛异常一律降级回内置实现并记 warning，不让扩展拖垮调度。

依赖方向：distributed 位于 extensions 之上，这里在函数体内延迟导入。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def _active(name: str) -> list[Any]:
    """取指定类型的已启用扩展（无扩展/扩展系统关闭时为空列表）。"""
    try:
        from ..extensions.active import aget_active_extensions, get_extension_type

        ext_type = get_extension_type(name)
        if ext_type is None:
            return []
        return await aget_active_extensions(ext_type)
    except Exception as exc:  # noqa: BLE001 - 扩展问题不阻断调度
        logger.warning("读取 %s 扩展失败: %s", name, exc)
        return []


async def _ainvoke(ext: Any, func: Any, *args: Any) -> Any:
    """异步调用扩展能力并触发 before_execute / after_execute 钩子。"""
    try:
        from ..extensions.active import ainvoke_with_hooks

        return await ainvoke_with_hooks(ext, func, *args)
    except ImportError:  # 扩展框架不可用时直接调用
        result = func(*args)
        if hasattr(result, "__await__"):
            result = await result
        return result


def _name_of(ext: Any) -> str:
    try:
        return str(ext.get_name())
    except Exception:  # noqa: BLE001
        return str(getattr(getattr(ext, "metadata", None), "name", type(ext).__name__))


async def apply_distributed_extensions(scheduler: Any) -> None:
    """把分布式类扩展接到 scheduler 上（幂等，无扩展时零改动）。

    调用方：``DistributedScheduler.start()`` 在自身初始化完成后调用一次。
    """
    if getattr(scheduler, "_extensions_wired", False):
        return
    try:
        scheduler._extensions_wired = True
    except Exception:  # noqa: BLE001
        return

    await _wire_load_balance(scheduler)
    await _wire_health_check(scheduler)
    await _wire_task_scheduling(scheduler)
    await _wire_metrics(scheduler)
    await _wire_executor(scheduler)


async def _wire_load_balance(scheduler: Any) -> None:
    """LOAD_BALANCE_STRATEGY → LoadBalancer.custom_strategy。

    调用方显式传入 ``custom_lb_strategy`` 时不覆盖（构造参数优先于扩展）。
    """
    if getattr(scheduler, "_custom_lb_strategy", None) is not None:
        return
    strategies = await _active("load_balance_strategy")
    if not strategies:
        return
    if len(strategies) > 1:
        names = [_name_of(s) for s in strategies]
        logger.warning("发现多个负载均衡策略扩展 %s，仅使用 %s", names, names[0])
    strategy = strategies[0]
    try:
        scheduler._load_balancer.set_custom_strategy(strategy)
        logger.info("已启用负载均衡策略扩展: %s", _name_of(strategy))
    except Exception as exc:  # noqa: BLE001
        logger.warning("启用负载均衡策略扩展失败，沿用内置策略: %s", exc)


async def _wire_health_check(scheduler: Any) -> None:
    """HEALTH_CHECK_STRATEGY → NodePool 健康检查覆盖。"""
    strategies = await _active("health_check_strategy")
    if not strategies:
        return
    strategy = strategies[0]
    try:
        node_pool = scheduler._node_pool
        checker = getattr(node_pool, "_health_checker", None) or getattr(node_pool, "health_checker", None)
        if checker is None:
            logger.warning("节点池没有健康检查器入口，HEALTH_CHECK_STRATEGY 扩展未生效")
            return
        checker.set_custom_strategy(strategy)
        logger.info("已启用健康检查策略扩展: %s", _name_of(strategy))
    except Exception as exc:  # noqa: BLE001
        logger.warning("启用健康检查策略扩展失败，沿用内置检查: %s", exc)


async def _wire_task_scheduling(scheduler: Any) -> None:
    """TASK_SCHEDULING_STRATEGY → 记录到 scheduler，供选节点时优先使用。"""
    strategies = await _active("task_scheduling_strategy")
    if not strategies:
        return
    strategy = strategies[0]
    try:
        scheduler._task_scheduling_strategy = strategy
        logger.info("已启用任务调度策略扩展: %s", _name_of(strategy))
    except Exception as exc:  # noqa: BLE001
        logger.warning("记录任务调度策略扩展失败: %s", exc)


async def _wire_metrics(scheduler: Any) -> None:
    """METRICS_EXPORTER → 记录到 scheduler，供 get_stats() 时导出。"""
    exporters = await _active("metrics_exporter")
    if not exporters:
        return
    try:
        scheduler._metrics_exporters = list(exporters)
        logger.info("已启用 %d 个指标导出器扩展", len(exporters))
    except Exception as exc:  # noqa: BLE001
        logger.warning("记录指标导出器扩展失败: %s", exc)


async def _wire_executor(scheduler: Any) -> None:
    """EXECUTOR → 记录到 scheduler，本地执行时优先委托给它。"""
    executors = await _active("executor")
    if not executors:
        return
    executor = executors[0]
    try:
        scheduler._executor_extension = executor
        logger.info("已启用执行器扩展: %s", _name_of(executor))
    except Exception as exc:  # noqa: BLE001
        logger.warning("记录执行器扩展失败: %s", exc)


async def export_metrics(scheduler: Any, stats: dict[str, Any]) -> None:
    """把统计交给所有 METRICS_EXPORTER 扩展导出（单个失败不影响其余）。"""
    exporters = getattr(scheduler, "_metrics_exporters", None)
    if not exporters:
        return
    for exporter in exporters:
        try:
            ok = await _ainvoke(exporter, exporter.export_metrics, stats)
        except Exception as exc:  # noqa: BLE001
            logger.warning("指标导出器 %s 导出失败: %s", _name_of(exporter), exc)
            continue
        if not ok:
            logger.warning("指标导出器 %s 返回失败", _name_of(exporter))


__all__ = ["apply_distributed_extensions", "export_metrics"]
