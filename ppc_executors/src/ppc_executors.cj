package ppc_executors

/*
 * ppc_executors：转换执行器（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/（4,163 行）。
 * 模块：
 *  - base.cj         执行结果/配置/合成抽象（SynthFunc 注入）
 *  - checkpoint.cj   断点续传（任务/段级 + JSON 持久化）
 *  - quarantine.cj   失败隔离（延迟窗口防风暴）
 *  - tts_executor.cj TTS 主链路（分段→合成→拼接→SRT→断点→隔离）
 *  - merger.cj       音频合并（章节书签优先，降级常规拼接）
 *  - batcher.cj      章节切分/目录批处理/汇总
 */
