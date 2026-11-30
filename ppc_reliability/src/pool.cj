package ppc_reliability

/*
 * 固定并发工作池 —— asyncio 并发语义的仓颉对齐件（M0 原型）。
 *
 * 对应 Python: asyncio.Semaphore / N 个 worker 协程消费任务队列。
 * 仓颉映射：LinkedBlockingQueue（有界通道语义）+ N 个 spawn 线程。
 */

import std.collection.ArrayList
import std.collection.concurrent.LinkedBlockingQueue
import std.sync.AtomicInt64

public class WorkerPool {
    private let queue = LinkedBlockingQueue<?() -> Unit>()
    private let workers = ArrayList<Future<Unit>>()
    private let pending = AtomicInt64(0)
    private let closed = AtomicInt64(0)
    private let size: Int64

    public init(size: Int64) {
        this.size = size
        for (_ in 0..size) {
            this.workers.add(spawn {
                this.workerLoop()
            })
        }
    }

    private func workerLoop(): Unit {
        while (true) {
            match (this.queue.remove()) { // 阻塞获取
                case Some(f) =>
                    try {
                        f()
                    } catch (e: Exception) {
                        // 任务异常不击穿 worker
                    }
                    this.pending.fetchSub(1)
                case None =>
                    break // 毒丸：退出
            }
        }
    }

    // 提交任务（立即返回）
    public func submit(job: () -> Unit): Unit {
        if (this.closed.load() != 0) {
            throw IllegalStateException("pool closed")
        }
        this.pending.fetchAdd(1)
        this.queue.add(Some(job))
    }

    // 等待全部任务完成
    public func waitAll(): Unit {
        while (this.pending.load() != 0) {
            sleep(Duration.millisecond)
        }
    }

    // 关闭池（等待任务清空后投递毒丸，并等待 worker 退出）
    public func close(): Unit {
        this.waitAll()
        this.closed.store(1)
        for (_ in 0..this.size) {
            this.queue.add(None)
        }
        for (w in this.workers) {
            w.get()
        }
    }
}
