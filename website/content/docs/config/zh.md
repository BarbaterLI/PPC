---
title: "配置说明"
order: 3
desc: "config.yml 十大段精讲：tts 合成参数、预设、超时模式与 WebUI 鉴权。"
---

> `config.yml` 首次运行自动生成，全部带注释；注释随写回保留（ruamel 往返序列化）。本文只讲高频键，完整键名以生成文件为准。

## 十大顶层段

```yaml
core:           # 核心路径与行为
tts:            # 合成参数（本页主角）
split:          # 章节分割规则
batch:          # 批量归档
performance:    # 工作池/IO 性能
network:        # 网络与代理
reliability:    # 熔断/重试/隔离区
distributed:    # master/node 分布式
fanqie:         # fanqie 扩展配置
extensions:     # 扩展全局行为（沙箱级别等）
output:         # 输出格式
```

## tts 段高频键

```yaml
tts:
  preset: balanced          # speed | balanced | quality | custom
  voice: zh-CN-YunxiNeural  # 语音模型
  concurrency: 8            # 并发请求数（1-64）
  retries: 3                # 失败重试次数
  rate: +0%                 # 全局语速（cast.yml 角色值是相对此值的偏移）
  pitch: +0Hz               # 全局音调（同上）
  max_segment_length: 2500  # 最大分段字符数
  min_segment_length: 100
  segment_silence_ms: 100   # 段间静音
  segment_bitrate: 48k      # 合并输出比特率（与 Edge TTS 源一致）
  rate_limit: 100           # 每秒请求数
  backend_plugin: ""        # ppc.tts.v1 后端；空 = 内置 edge_tts
  cast_file: ""             # 多角色配音表路径
  merge_cut: ...            # 角色池合并（见多角色配音页）
  llm_assign: ...           # LLM 分配发声人
  annotate: ...             # AI 引号级标注
```

## 超时四模式

```yaml
tts:
  timeout: 120          # 秒；0 = 自动推导
  timeout_mode: auto    # fixed | auto | adaptive | synthetic
```

| 模式 | 逻辑 |
| --- | --- |
| `fixed` | 固定值 |
| `auto` | 按历史统计推导（默认） |
| `adaptive` | P95/均值加权 + 文本复杂度加成 |
| `synthetic` | fixed 基线 + adaptive 历史 + 启发式调控（超时自动放大 1.25×，P90 收缩触发 0.8×） |

## 预设

`--preset speed|balanced|quality|custom` 等价于配置里的 `tts.preset`，四档覆盖并发 / 分段 / 重试组合，custom 全手动。

## 旧版本迁移

大版本升级时 `src/config/migration.py` 自动迁移（如 11 → 12：剥离 12.x 移除的死段 `features`/`webhook`/`rate_limit`、补 `_migrated_from` 元数据）并给出迁移摘要。新增键（如 `tts.backend_plugin`）自动取默认值，旧配置无缝升级。

## WebUI 鉴权

```bash
export PPC_API_TOKEN=your-token   # 或 ppc webui --api-token
```

设置后 WebUI 的 `/api/*` 全部要求 `Authorization: Bearer <token>`。

## 角色级配置去哪了

多角色的 `voice` / `rate` / `pitch` / `volume` / `aliases` 写在独立的 `cast.yml`（不放主配置），写法见[多角色配音](/docs/voices)。注意：**cast 里的 rate/pitch/volume 是相对全局值的偏移**——`tts.rate: +10%` + 角色 `+15%` = 最终 `+25%`。

## 校验行为

配置校验失败直接报错并指出位置，不静默忽略：`rate: 快`（值非法）、`speed:`（键名拼错）、缺 `voice` 都过不了。
