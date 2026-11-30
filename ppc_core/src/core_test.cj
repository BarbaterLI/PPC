package ppc_core

import std.collection.ArrayList
import std.collection.HashMap
import std.sync.ReentrantMutex
import std.sync.SyncCounter
import std.unittest.*
import std.unittest.testmacro

@Test
func testResultOk(): Unit {
    let r = Ok<Int64>(42)
    @Assert(r.isOk(), true)
    @Assert(r.isErr(), false)
    @Assert(r.getOrThrow(), 42)
    @Assert(r.getOrDefault(0), 42)
    match (r.errMsg()) {
        case None => ()
        case Some(_) => @Assert(false, true)
    }
}

@Test
func testResultErr(): Unit {
    let r = Err<Int64>(ConfigException("bad schema"))
    @Assert(r.isOk(), false)
    @Assert(r.getOrDefault(7), 7)
    match (r.errMsg()) {
        case Some(m) => @Assert(m.contains("bad schema"), true)
        case None => @Assert(false, true)
    }
    var threw = false
    try {
        let _ = r.getOrThrow()
    } catch (e: ConfigException) {
        threw = true
    }
    @Assert(threw, true)
}

@Test
func testResultMapAndRecover(): Unit {
    let ok: Result<Int64> = Ok(10)
    let mapped = ok.map({ v => v * 2 })
    @Assert(mapped.getOrThrow(), 20)
    let err: Result<Int64> = Err(AudioException("probe failed"))
    let recovered = err.recover({ e => -1 })
    @Assert(recovered.getOrThrow(), -1)
    let mappedErr = err.map({ v => v + 1 })
    @Assert(mappedErr.isErr(), true)
}

@Test
func testRunCatching(): Unit {
    let ok = runCatching({ => "value" })
    @Assert(ok.getOrThrow(), "value")
    let err = runCatching({ => throw TtsException("no audio") })
    @Assert(err.isErr(), true)
}

@Test
func testExceptionHierarchy(): Unit {
    let e = ConfigException("字段非法").withContext("field", "tts.concurrency")
    @Assert(e.code, "CONFIG.INVALID")
    match (e.context.get("field")) {
        case Some(v) => @Assert(v, "tts.concurrency")
        case None => @Assert(false, true)
    }
    // 子类可被基类捕获
    var caught = false
    try {
        throw e
    } catch (pe: PpcException) {
        caught = true
        @Assert(pe.code, "CONFIG.INVALID")
    }
    @Assert(caught, true)
    // 各域错误码默认值
    @Assert(TtsException("x").code, "TTS.FAILED")
    @Assert(NetworkException("x").code, "NET.FAILED")
    @Assert(AudioException("x").code, "AUDIO.FAILED")
    @Assert(TextException("x").code, "TEXT.FAILED")
    @Assert(ExecutorException("x").code, "EXEC.FAILED")
    @Assert(ExtensionException("x").code, "EXT.FAILED")
}

@Test
func testEventBusExactTopic(): Unit {
    let bus = EventBus()
    let received = ArrayList<String>()
    bus.subscribe("tts.segment.done", { ev => received.add(ev.topic); true })
    let delivered = bus.publish("tts.segment.done")
    @Assert(delivered, 1)
    @Assert(received.size, 1)
    @Assert(received[0], "tts.segment.done")
    // 无关主题不投递
    let delivered2 = bus.publish("other.topic")
    @Assert(delivered2, 0)
    @Assert(received.size, 1)
}

@Test
func testEventBusMultipleSubscribers(): Unit {
    let bus = EventBus()
    let counter = SyncCounter(0)
    bus.subscribe("evt", { ev => counter.dec(); true })
    bus.subscribe("evt", { ev => counter.dec(); true })
    bus.subscribe("evt", { ev => counter.dec(); true })
    let delivered = bus.publish("evt")
    @Assert(delivered, 3)
    counter.waitUntilZero()
}

@Test
func testEventBusWildcard(): Unit {
    let bus = EventBus()
    let received = ArrayList<String>()
    bus.subscribe("tts.*", { ev => received.add(ev.topic); true })
    bus.publish("tts.segment")
    bus.publish("tts.error")
    bus.publish("audio.merge")
    @Assert(received.size, 2)
    @Assert(received[0], "tts.segment")
    @Assert(received[1], "tts.error")
}

// 捕获盒（单值）
class SeqBox {
    let mutex = ReentrantMutex()
    var seq = -1
    var value = ""
    func set(s: Int64, v: String): Unit {
        this.mutex.lock()
        try {
            this.seq = s
            this.value = v
        } finally {
            this.mutex.unlock()
        }
    }
}

@Test
func testEventBusPayloadAndSeq(): Unit {
    let bus = EventBus()
    let box = SeqBox()
    bus.subscribe("progress", { ev =>
        match (ev.data.get("pct")) {
            case Some(v) => box.set(ev.seq, v)
            case None => box.set(ev.seq, "")
        }
        true
    })
    bus.publish("progress")
    let data = HashMap<String, String>()
    data.add("pct", "50")
    bus.publish("progress", data: data)
    @Assert(box.value, "50")
    @Assert(box.seq, 1)
    @Assert(bus.publishedCountValue(), 2)
}

// 线程安全计数盒（闭包捕获用）
class CounterBox {
    let mutex = ReentrantMutex()
    var n = 0
    func inc(): Unit {
        this.mutex.lock()
        try {
            this.n += 1
        } finally {
            this.mutex.unlock()
        }
    }
}

@Test
func testEventBusHandlerIsolation(): Unit {
    // 单个订阅者抛异常不中断其余订阅者，且计入失败
    let bus = EventBus()
    let good = CounterBox()
    bus.subscribe("evt", { ev => throw IllegalStateException("handler bug") })
    bus.subscribe("evt", { ev => good.inc(); true })
    let delivered = bus.publish("evt")
    @Assert(good.n, 1)
    @Assert(delivered, 1) // 抛异常的不计投递
    @Assert(bus.handlerFailuresValue(), 1)
}
