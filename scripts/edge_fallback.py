#!/usr/bin/env python3
"""PPC EdgeTTS Python 回退引擎（fallback 原则）。

当仓颉 stdx WebSocket 客户端被 EdgeTTS 服务端指纹风控拒绝（403）时，
EdgeTtsClient 自动回退到本脚本（走 Python edge-tts，aiohttp 指纹可通过）。

用法:
    python3 edge_fallback.py --voice zh-CN-YunxiNeural --rate +60% \
        [--volume +0%] [--pitch +0Hz] --text-file in.txt --out out.mp3

退出码: 0 成功；2 参数错误；3 合成失败；4 网络失败
"""
import argparse
import asyncio
import sys

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-voices", action="store_true", help="输出全部音色 JSON（ShortName/Gender/Locale）")
    ap.add_argument("--voice", default="")
    ap.add_argument("--rate", default="+0%")
    ap.add_argument("--volume", default="+0%")
    ap.add_argument("--pitch", default="+0Hz")
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.list_voices:
        import json

        async def listv() -> list:
            import edge_tts
            return await edge_tts.list_voices()

        try:
            voices = asyncio.run(listv())
        except Exception as e:  # noqa: BLE001
            print(f"list voices failed: {e}", file=sys.stderr)
            return 4
        out = [
            {"ShortName": v["ShortName"], "Gender": v.get("Gender", ""), "Locale": v.get("Locale", "")}
            for v in voices
        ]
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if not args.voice:
        print("--voice required (or --list-voices)", file=sys.stderr)
        return 2

    try:
        with open(args.text_file, "rb") as f:
            text = f.read().decode("utf-8")
    except OSError as e:
        print(f"read text failed: {e}", file=sys.stderr)
        return 2

    async def run() -> None:
        import edge_tts
        com = edge_tts.Communicate(
            text,
            args.voice,
            rate=args.rate,
            volume=args.volume,
            pitch=args.pitch,
        )
        await com.save(args.out)

    try:
        asyncio.run(run())
    except Exception as e:  # noqa: BLE001
        print(f"synthesis failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 3 if "audio" in str(e).lower() else 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
