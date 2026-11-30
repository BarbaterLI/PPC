package ppc_executors

/*
 * 音频合并器（M3 / T3.6）。
 *
 * 对齐 Python: src/executors/merger.py。
 *  - merge：优先章节书签合并（mergeChaptersToBook，双栈章节信息），
 *    降级常规拼接（concatMp3Files）——fallback 原则
 *  - MergeResult：输出/时长/降级原因
 */

import std.collection.ArrayList
import ppc_audio.BookChapter
import ppc_audio.BookMeta
import ppc_audio.concatMp3Files
import ppc_audio.mergeChaptersToBook
import ppc_audio.BookResult

public struct MergeResult {
    public let success: Bool
    public let outputPath: Option<String>
    public let durationSec: Float64
    public let chapterCount: Int64
    public let degraded: Option<String>

    public init(success: Bool, outputPath!: Option<String> = None, durationSec!: Float64 = 0.0,
        chapterCount!: Int64 = 0, degraded!: Option<String> = None) {
        this.success = success
        this.outputPath = outputPath
        this.durationSec = durationSec
        this.chapterCount = chapterCount
        this.degraded = degraded
    }
}

public class AudioMerger {
    public init() {}

    /*
     * 合并音频文件为整书：
     *   1. 章节书签路径（带标题/时长双栈标记）
     *   2. 失败/降级 → 常规零解码拼接
     */
    public func merge(files: Array<String>, outputPath: String,
        titles!: Option<ArrayList<String>> = None, silenceMs!: Int64 = 0): MergeResult {
        // 常规拼接兜底（fallback）
        let plain = {
            =>
            let r = concatMp3Files(files, outputPath, silenceMs: silenceMs)
            if (r.success) {
                MergeResult(true, outputPath: Some(outputPath))
            } else {
                MergeResult(false)
            }
        }
        // 无标题 → 直接常规合并
        match (titles) {
            case None => return plain()
            case Some(ts) =>
                if (ts.size == 0 || ts.size != files.size) {
                    return plain()
                }
        }
        // 章节书签路径
        let titleList = titles.getOrThrow()
        let chapters = ArrayList<BookChapter>()
        for (i in 0..files.size) {
            chapters.add(BookChapter(titleList[i], files[i]))
        }
        let book = mergeChaptersToBook(chapters, outputPath, silenceMs: silenceMs)
        if (book.success) {
            return MergeResult(true, outputPath: Some(outputPath),
                durationSec: book.durationSeconds, chapterCount: book.chapterCount)
        }
        // 降级 → 常规拼接
        let p = plain()
        match (book.degradedReason) {
            case Some(r) => return MergeResult(p.success, outputPath: p.outputPath,
                durationSec: p.durationSec, degraded: Some(r))
            case None => return p
        }
    }
}
