name: Bug 报告
description: 报告 PPC 的一个问题（崩溃 / 转换异常 / 音质问题等）
labels: [bug]
body:
  - type: markdown
    attributes:
      value: |
        感谢反馈！请先搜索已有 issue 避免重复提交。
        填写前可运行 `ppc doctor` 采集环境信息（脱敏后贴出）。

  - type: dropdown
    id: product-line
    attributes:
      label: 产品线
      options:
        - 仓颉版（ppc-cangjie dist 包）
        - Python 版（pip / Nuitka 构建）
        - 两者都有
    validations:
      required: true

  - type: input
    id: version
    attributes:
      label: 版本号
      description: 仓颉版运行 `ppc version`；Python 版 `ppc --version`
      placeholder: "v12.0.1-cj-pre2 或 12.0.1"
    validations:
      required: true

  - type: textarea
    id: what-happened
    attributes:
      label: 问题描述
      description: 发生了什么？期望是什么？
      placeholder: |
        1. 运行了 `ppc convert input.txt out.mp3`
        2. 输出报错 / 输出文件为空 / 音频在第 N 分钟截断
        3. 期望正常产出完整 MP3
    validations:
      required: true

  - type: textarea
    id: logs
    attributes:
      label: 相关日志 / 截图
      description: 命令完整输出（含 --json 结构化输出更佳）。涉及个人内容的请自行脱敏。
      render: shell

  - type: textarea
    id: env
    attributes:
      label: 环境信息
      description: OS / 内核 / 语音引擎（EdgeTTS / Windows TTS）/ 是否离线环境
      placeholder: "Ubuntu 22.04 x64 / EdgeTTS 在线 / 无代理"

  - type: checkboxes
    id: checks
    attributes:
      label: 提交前检查
      options:
        - label: 我已搜索过已有 issue（含关闭的）
          required: true
        - label: 我已尝试 `ppc doctor` 且其输出有助于定位（或说明为何无法运行）
          required: false
