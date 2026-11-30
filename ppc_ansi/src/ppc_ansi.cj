package ppc_ansi

/*
 * ppc_ansi：终端渲染与进度显示（M1 / T1.4）。
 *
 * 对齐 Python: src/cli/design/ 全部模块（tokens/atoms/layouts）+ panels.py + simple_progress.py。
 * 模块：
 *  - tokens.cj   设计令牌 / TTY 探测 fallback 链 / ANSI 生成 / 显示宽度
 *  - atoms.cj    Message / Panel / Table / KeyValueList 原子（toPlain/toAnsi 双出口）
 *  - progress.cj 进度条 + SimpleProgressHandler（渲染与统计解耦）
 *  - layouts.cj  Welcome/CommandHelp/TaskDashboard/CompletionReport/ConfigPreview/Error/Step 布局
 *  - panels.cj   ErrorSuggestions + 业务面板构造器
 */
