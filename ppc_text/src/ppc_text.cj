package ppc_text

/*
 * ppc_text —— 文本管线门面（M3）。
 *
 * 模块一览：
 *  - segmenter.cj      分段器（四策略 + OOV/控制字符过滤）
 *  - normalizer.cj     归一化（内置变换 + 规则链）
 *  - speaker_turns.cj  说话人轮次切分
 *  - cast.cj           多角色配音角色表
 *  - prosody.cj        角色级韵律合成
 *  - merge_planner.cj  token 预算 + 合并计划
 *  - annotate.cj       标记渲染/剥离、指纹
 *  - llm.cj            OpenAI 兼容客户端 + AI 标注/分配/候选召回
 */
