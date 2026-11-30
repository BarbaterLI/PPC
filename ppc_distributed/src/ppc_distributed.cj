package ppc_distributed

/*
 * 分布式 master/node（对齐 Python src/distributed/）：
 *  - core.cj    任务队列 / 节点池健康状态机 / 负载均衡 / 调度器
 *  - server.cj  节点 HTTP 服务（convert/synthesize/health/stats/configure）
 *  - master.cj  主控 HTTP 服务（convert 分发/health/stats/workers 注册）
 */