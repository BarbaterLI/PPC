name: 功能建议
description: 提出一个新功能或改进建议
labels: [enhancement]
body:
  - type: markdown
    attributes:
      value: |
        欢迎建议！PPC 有两条产品线（仓颉版 / Python 版），
        如建议只适用于某一条，请在下面对应位置勾选说明。

  - type: textarea
    id: problem
    attributes:
      label: 你遇到的问题 / 场景
      description: 这个功能解决什么痛点？（比直接描述方案更重要）
      placeholder: "批量转换 500 章小说时，希望……"
    validations:
      required: true

  - type: textarea
    id: solution
    attributes:
      label: 期望的方案
      description: 命令行形态 / 配置项 / 行为描述
      placeholder: "新增 `ppc convert --voice-loop a,b,c`，每章轮换音色"

  - type: dropdown
    id: line
    attributes:
      label: 适用产品线
      options:
        - 两条线都要
        - 仅仓颉版
        - 仅 Python 版
        - 不确定
    validations:
      required: true

  - type: checkboxes
    id: alternative
    attributes:
      label: 你是否考虑过替代方案
      options:
        - label: 我搜索过文档与已有 issue，确认无同类建议
          required: true
