---
title: "扩展开发教程上线：给你的 PPC 装上新能力"
date: 2026-12-09
tags: [教程, 扩展]
excerpt: "三篇走完全链路：ppc ext create 起步、写一个 ppc.tts.v1 后端、过安全扫描把扩展发出去。"
---

一直有人问「怎么给 PPC 加个功能」。除了改源码，正经答案是 **`.ppcext` 扩展体系**——现在官方教程上线了，三篇走完全链路：

## 教程地图

1. **[第一个扩展](/docs/extensions)**：`ppc ext create` 一条命令出骨架；manifest.yml 十二个字段逐个讲；八种权限怎么声明；怎么挂 CLI 子命令（fanqie 的 7 个命令就是模板）
2. **[写一个 TTS 后端](/docs/ext-tts)**：`ppc.tts.v1` 协议六件套；一份 80 行的最小实现把 OpenAI 兼容服务接进来；错误三分类（NetworkError / TransientError / PermanentError）为什么决定重试行为
3. **[沙箱、安全与发布](/docs/ext-ref)**：安装期静态扫描的禁令清单（eval / exec / pickle / shell=True）；沙箱 strict / warn / allow 三档；单源打包——目录是唯一事实源，zip 由 `build_ext_zip.py` 重建

## 为什么值得学

- **零注册代码**：`tts_backend` 型扩展被加载器自动注册进后端注册表，卸载自动反注册
- **宿主保证兼容**：插件走 `src/cli/extension_api.py` 公共接缝（`console` / `ColorTokens` / `get_icon`），宿主重构不破坏插件
- **仓库里有三个真模板**：fanqie（工具集成 + WebUI 页面）、balcon（外部 exe 集成）、blb2txt（34 种电子书格式）——都是能跑的生产代码

## 从哪开始

```bash
ppc ext create my_extension    # 骨架 + 打包一步到位
ppc ext install ./my_extension.ppcext.zip
ppc ext list                   # 看到它就算入门了
```

做出东西了？开 PR 把链接加进 README，或者发 Issue 展示。下一个想被「扩展」出来的能力是什么，欢迎[许愿](https://github.com/BarbaterLI/PPC/issues)。
