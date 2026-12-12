"""节点健康检查组件（自 NodePool 拆分）。

:class:`HealthChecker` 无状态：节点表 / 失败计数 / 锁等共享状态
由调用方（:class:`NodePool`）在每次 :meth:`check_all` 时传入，
单节点检查函数同样以参数注入（便于测试替换）。
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from aiohttp import ClientSession

from src.distributed.node_pool import NodeInfo, NodeStatus

logger = logging.getLogger(__name__)


class HealthChecker:
    """节点健康检查：并发探测 + 失败计数 + 状态迁移。"""

    def __init__(self, unhealthy_threshold: int = 3) -> None:
        self._unhealthy_threshold = unhealthy_threshold
        # HEALTH_CHECK_STRATEGY 扩展注入点；为 None 时走内置 HTTP 探测。
        self._custom_strategy: Any | None = None

    def set_custom_strategy(self, strategy: Any | None) -> None:
        """注入自定义健康检查策略（``HealthCheckStrategy`` 扩展接口）。

        传入 None 恢复内置探测。扩展抛异常时回退内置探测，不让扩展把节点
        误判成全挂。
        """
        self._custom_strategy = strategy

    async def check_node(self, node: NodeInfo, session: ClientSession | None) -> bool:
        """检查单个节点的健康状态"""
        if self._custom_strategy is not None:
            try:
                return bool(await self._custom_strategy.check_node_health(node))
            except Exception as e:  # noqa: BLE001 - 扩展异常时回退内置探测
                logger.warning("健康检查策略扩展失败，回退内置探测 %s: %s", node.node_id, e)
        if session is None:
            return False
        try:
            url = f"{node.base_url}/api/v1/health"
            async with session.get(url) as response:
                if response.status != 200:
                    return False

                data = await response.json()
                stats = data.get("stats", {})
                node.current_concurrency = stats.get("current_concurrency", 0)
                node.total_requests = stats.get("total_requests", 0)
                node.successful_requests = stats.get("successful_requests", 0)
                node.failed_requests = stats.get("failed_requests", 0)
                node.avg_response_time = stats.get("avg_duration_seconds", 0.0)
                return True
        except Exception as e:
            logger.debug("节点健康检查失败 %s: %s", node.node_id, e)
            return False

    async def check_all(
        self,
        *,
        nodes: dict[str, NodeInfo],
        nodes_lock: asyncio.Lock,
        health_lock: asyncio.Lock,
        failure_counts: dict[str, int],
        check_node_health: Callable[[NodeInfo], Awaitable[bool]],
        on_status_changed: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        """检查所有节点健康状态（并发执行）"""

        async with nodes_lock:
            node_ids_to_check = list(nodes.keys())

        async def check_single_node(node_id: str):
            try:
                async with nodes_lock:
                    node = nodes.get(node_id)
                    if not node:
                        return None

                is_healthy = await check_node_health(node)
                old_status = node.status

                async with health_lock:
                    if node.status == NodeStatus.DRAINING:
                        # 管理态（remove_node 正在摘除该节点）：健康检查只更新
                        # last_health_check，不改写状态。否则存活节点被打回
                        # ACTIVE → is_available 为真 → 摘除期间调度器继续派活、
                        # current_concurrency 降不下去，drain 循环被拖到超时。
                        pass
                    elif is_healthy:
                        node.status = NodeStatus.ACTIVE
                        failure_counts[node_id] = 0
                    else:
                        failure_counts[node_id] = failure_counts.get(node_id, 0) + 1
                        if failure_counts[node_id] >= self._unhealthy_threshold:
                            node.status = NodeStatus.UNHEALTHY

                    node.last_health_check = datetime.now(UTC)

                if old_status != node.status and on_status_changed is not None:
                    await on_status_changed(node, old_status, node.status)

            except Exception as e:
                logger.warning("节点健康检查异常 %s: %s", node_id, e)
                async with health_lock:
                    node = nodes.get(node_id)
                    if node:
                        failure_counts[node_id] = failure_counts.get(node_id, 0) + 1
                        if failure_counts[node_id] >= self._unhealthy_threshold:
                            node.status = NodeStatus.UNHEALTHY
                return e

            return None

        results = await asyncio.gather(*[check_single_node(nid) for nid in node_ids_to_check], return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.warning("健康检查任务返回异常: %s", result)
