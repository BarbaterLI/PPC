/**
 * 站点内容数据层 —— 全站文案与数据的唯一入口（改这里即可换内容）
 * 语言：zh（默认，/ ）与 en（/en）
 */

export type Lang = 'zh' | 'en'

export const site = {
  name: 'PPC',
  mascot: 'BynaC',
  repo: 'https://github.com/BarbaterLI/PPC',
  repoIssues: 'https://github.com/BarbaterLI/PPC/issues',
  repoReleases: 'https://github.com/BarbaterLI/PPC/releases',
  license: 'Apache-2.0',
  version: 'v12.0.1',
  commits: '79',
  tests: '180',
  loc: '50K+',
  stack: 'Python · Vue',
  year: 2026,
  /** 正式域名：GitHub Pages 项目页（影响 sitemap / robots / RSS / canonical 链接） */
  siteUrl: 'https://barbaterli.github.io/PPC'
}

export const nav: Record<Lang, { home: string; docs: string; blog: string; showcase: string; download: string; about: string }> = {
  zh: { home: '首页', docs: '文档', blog: '博客', showcase: '展示', download: '下载', about: '关于' },
  en: { home: 'Home', docs: 'Docs', blog: 'Blog', showcase: 'Showcase', download: 'Download', about: 'About' }
}

export const dict = {
  zh: {
    _title: 'PPC · 把小说变成有声书',
    _desc: 'PPC_NEXT 是批量 TTS 有声书生产工具：内置 Edge TTS，章节分割、断点续传、多角色配音、整书 MP3 输出与 .ppcext 扩展体系。',
    hero_ribbon: '开源工具 · APACHE-2.0',
    hero_title: ['把厚厚一本小说，', '变成一整部有声书'],
    hero_title_hl: '一整部有声书',
    hero_sub: 'PPC_NEXT 是批量 TTS 有声书生产工具——内置 Edge TTS（熔断/限流/静默重试风控自适应），多角色配音、整书章节时间轴、分布式执行与 .ppcext 插件扩展。BynaC 已经戴好耳机，等你开工。',
    hero_cta1: 'GitHub 看源码', hero_cta2: '阅读文档 →',
    hero_bubble: 'BynaC 为你朗读～', hero_badge: '官方站点',
    stat1: '当前版本', stat2: '测试文件', stat3: '开源协议', stat4: '源码规模',
    feat_ribbon: '核心能力', feat_title: '为什么选 PPC', feat_en: 'FEATURES',
    f1_t: '批量合成', f1_d: '并发工作池 + 渐进预热 + 段级缓存/Journal 崩溃续传，睡一觉醒来有声书出炉，进度一点不丢。',
    f2_t: '智能切章', f2_d: '标点驱动智能分段，自定义规则支持行内标题；blb2txt 扩展支持 34 种电子书格式抽取。',
    f3_t: '多引擎可插拔', f3_d: 'ppc.tts.v1 后端协议 + 惰性注册表：内置 openai_http 可接 OpenAI/Kokoro/GPT-SoVITS/F5-TTS，扩展可注册新后端。',
    f4_t: '角色分配音色', f4_d: 'cast.yml 说话人轮次级切换，角色级语速/音调/音量偏移；--merge-cut 角色池合并省 83% 请求，LLM 自动分配发声人。',
    f5_t: '整书成品', f5_d: '--book 输出单文件 MP3，ID3v2.4 CTOC/CHAP 章节时间轴可跳章；同构 MP3 零解码合并快约 180 倍，可顺带出 SRT 字幕。',
    f6_t: '自诊断与守护', f6_d: '熔断器/自适应超时/隔离区重试，ppc doctor 14 项自检，ppc bench 性能基线，WebUI SSE 实时进度。',
    pipe_ribbon: '工作流程', pipe_title: '四步出炉', pipe_en: 'PIPELINE',
    p1_t: '准备文本', p1_d: 'ppc split 切章，或用 blb2txt / fanqie 扩展取正文。',
    p2_t: '配置分角色', p2_d: 'ppc ai assign 生成 cast.yml，LLM 引号级标注说话人。',
    p3_t: '批量合成', p3_d: 'ppc convert --cast --merge-cut，断点续传随时停。',
    p4_t: '导出有声书', p4_d: '--book 整书 MP3 + SRT 字幕，章节可跳。',
    stk_ribbon: '吉祥物', stk_title: 'BynaC 表情贴纸', stk_en: 'MASCOT STICKERS',
    s1: '录音中', s2: '听书中', s3: '读小说', s4: '完稿啦',
    blog_ribbon: '最新动态', blog_title: '来自博客', blog_en: 'BLOG',
    read_more: '阅读全文 →', all_posts: '查看全部文章 →',
    cta_t: '准备好让 BynaC 把这本书读给你听了吗？',
    cta_d: '克隆仓库、装好依赖，三分钟跑通你的第一本有声书。',
    cta_b1: 'GitHub 获取', cta_b2: '查看文档',
    foot_desc: '批量 TTS 有声书生产工具 · 官方站点',
    foot_h1: '资源', foot_h2: '站点', foot_h3: '关于',
    foot_l1: '文档中心', foot_l2: '博客文章', foot_l3: '作品展示',
    foot_l4: '扩展开发教程', foot_l5: 'CLI 命令速查',
    foot_note: 'BynaC 陪你朗读 · 元气 Q 版 × 贴纸拼贴设计'
  },
  en: {
    _title: 'PPC · Turn novels into audiobooks',
    _desc: 'PPC_NEXT is a batch TTS audiobook factory: built-in Edge TTS, chapter splitting, resumable runs, multi-voice casting, whole-book MP3 output and the .ppcext plugin ecosystem.',
    hero_ribbon: 'OPEN SOURCE · APACHE-2.0',
    hero_title: ['Turn thick novels into', 'complete audiobooks'],
    hero_title_hl: 'complete audiobooks',
    hero_sub: 'PPC_NEXT is a batch TTS audiobook factory — built-in Edge TTS (circuit breaking / rate limiting / silent retry), multi-voice casting, whole-book chapter timelines, distributed execution and the .ppcext plugin ecosystem. BynaC has her headphones on, ready when you are.',
    hero_cta1: 'View on GitHub', hero_cta2: 'Read the Docs →',
    hero_bubble: 'BynaC reads for you~', hero_badge: 'OFFICIAL SITE',
    stat1: 'Current release', stat2: 'Test files', stat3: 'License', stat4: 'Source size',
    feat_ribbon: 'CORE FEATURES', feat_title: 'Why PPC', feat_en: 'FEATURES',
    f1_t: 'Batch synthesis', f1_d: 'Worker pool + ramp-up + segment cache / journal crash recovery. Queue the book overnight, lose zero progress.',
    f2_t: 'Smart splitting', f2_d: 'Punctuation-driven segmentation with custom rules; the blb2txt extension extracts 34 e-book formats.',
    f3_t: 'Pluggable backends', f3_d: 'The ppc.tts.v1 protocol + lazy registry: built-in openai_http connects OpenAI / Kokoro / GPT-SoVITS / F5-TTS; extensions register new backends.',
    f4_t: 'Voice casting', f4_d: 'cast.yml switches voices per speaker turn with per-role rate/pitch/volume; --merge-cut pooling saves 83% of requests; LLM auto-assigns voices.',
    f5_t: 'Whole-book output', f5_d: '--book emits a single MP3 with an ID3v2.4 CTOC/CHAP skippable timeline; same-structure MP3 merges ~180x faster zero-decode; optional SRT.',
    f6_t: 'Self-diagnostics', f6_d: 'Circuit breaker / adaptive timeouts / quarantine retries; ppc doctor runs 14 checks; ppc bench baselines; WebUI SSE live progress.',
    pipe_ribbon: 'PIPELINE', pipe_title: 'Four steps to done', pipe_en: 'PIPELINE',
    p1_t: 'Prepare text', p1_d: 'ppc split for chapters; blb2txt / fanqie extensions extract text.',
    p2_t: 'Cast voices', p2_d: 'ppc ai assign generates cast.yml; quote-level annotation.',
    p3_t: 'Batch synthesis', p3_d: 'ppc convert --cast --merge-cut; resume anytime.',
    p4_t: 'Export audiobook', p4_d: '--book whole-book MP3 + SRT, chapters skippable.',
    stk_ribbon: 'MASCOT', stk_title: 'BynaC Stickers', stk_en: 'MASCOT STICKERS',
    s1: 'Recording', s2: 'Listening', s3: 'Reading', s4: 'Shipped!',
    blog_ribbon: 'NEWS', blog_title: 'From the blog', blog_en: 'BLOG',
    read_more: 'Read more →', all_posts: 'View all posts →',
    cta_t: 'Ready to let BynaC read this book to you?',
    cta_d: 'Clone the repo, install deps, and ship your first audiobook in three minutes.',
    cta_b1: 'Get it on GitHub', cta_b2: 'Open the docs',
    foot_desc: 'Batch TTS audiobook production tool · Official site',
    foot_h1: 'Resources', foot_h2: 'Site', foot_h3: 'About',
    foot_l1: 'Documentation', foot_l2: 'Blog', foot_l3: 'Showcase',
    foot_l4: 'Extension tutorial', foot_l5: 'CLI reference',
    foot_note: 'BynaC reads along · Kawaii sticker-collage design'
  }
} as const

/* ===== 博客页 ===== */
export const blogPage = {
  zh: { title: '博客', desc: '发布日志、教程与实战记录——PPC 的一切更新都会写在这里。', search: '搜索文章…', all: '全部', empty: '没有匹配的文章，换个关键词试试～', tag: '标签', contents: '本文目录' },
  en: { title: 'Blog', desc: 'Release notes, tutorials and field notes — everything about PPC lands here.', search: 'Search posts…', all: 'All', empty: 'No matching posts. Try another keyword~', tag: 'Tags', contents: 'On this page' }
}

/* ===== 文档页 ===== */
export const docsPage = {
  zh: { title: '文档中心', desc: '从安装配置到批量生产，跟着 BynaC 一步步把小说变成有声书。', contents: '本页目录', nav: '文档导航', back: '← 返回文档中心' },
  en: { title: 'Documentation', desc: 'From install to batch production — follow BynaC and turn your first novel into an audiobook.', contents: 'On this page', nav: 'Docs navigation', back: '← Back to docs' }
}

/* ===== 展示页 ===== */
export const showcasePage = {
  zh: {
    title: '作品展示', desc: '听听不同的音色与角色配置在 PPC 里的实际效果（示例音为本地合成演示，正式音色以你所接入的 TTS 引擎为准）。',
    demo: '示例音', params: '参数', engine: '引擎', voice: '音色', rate: '语速', pitch: '音调',
    narrator: '旁白 · 平稳叙事', heroine: '女主角 · 明亮活泼', elder: '长者 · 低沉稳重',
    tip: '想在展示页放自己的作品？欢迎在 GitHub Issues 提交样例。'
  },
  en: {
    title: 'Showcase', desc: 'Hear how different voices and character setups sound in PPC (samples are local synthesized demos; final voices depend on your TTS engine).',
    demo: 'Sample', params: 'Params', engine: 'Engine', voice: 'Voice', rate: 'Rate', pitch: 'Pitch',
    narrator: 'Narrator · steady storytelling', heroine: 'Heroine · bright and lively', elder: 'Elder · deep and calm',
    tip: 'Want your work featured? Submit a sample via GitHub Issues.'
  }
}

/* ===== 下载页 ===== */
export const downloadPage = {
  zh: {
    title: '下载中心', desc: '获取最新版本，查看更新历史。历史版本请前往 GitHub Releases。',
    latest: '最新版本', file: '文件 / 链接', date: '发布日期', note: '说明', get: '获取',
    notes: '更新日志', viewAll: '在 GitHub 查看全部版本 →',
    rcNote: '候选版（rc）：功能冻结，修复打磨中，欢迎试用反馈。'
  },
  en: {
    title: 'Download', desc: 'Get the latest release and browse the changelog. Older versions live on GitHub Releases.',
    latest: 'Latest release', file: 'File / link', date: 'Date', note: 'Note', get: 'Get',
    notes: 'Changelog', viewAll: 'View all releases on GitHub →',
    rcNote: 'Release candidate: feature-frozen, polishing fixes — feedback welcome.'
  }
}

/* ===== 关于页 ===== */
export const aboutPage = {
  zh: {
    title: '关于 PPC 与 BynaC', desc: '一个把长篇小说变成有声书的开放工具，和一位戴耳麦的吉祥物。',
    what: 'PPC（批量 TTS 有声书生产工具）把"小说 → 有声书"拆成四步流水线：导入、解析、合成、导出。它不绑定某一家 TTS 引擎，而是把引擎做成可插拔模块——你可以为每个角色挑最合适的音色，让整本书听起来像一部广播剧。',
    mascot: 'BynaC 是本项目的吉祥物：青蓝渐变长发、黄绿瞳、雪花发饰，永远戴着那副带麦克风臂的黑色耳麦——毕竟她的日常工作就是"朗读"。你会在站点的每个角落遇见她：首页主视觉、贴纸、404 页，甚至文档的空状态。',
    roadmap: '路线图', roadmap_items: ['稳定版 v12.0.0（脱离 rc）', '更多 TTS 引擎适配', '角色音色自动推荐', '双语文档补全'],
    contrib: '贡献指南', contrib_desc: 'PPC 采用 Apache-2.0 协议开源。无论是修一个错别字、补一段文档，还是接入一个新引擎，都非常欢迎：Fork 仓库 → 建分支 → 提 PR。反馈问题请走 GitHub Issues。'
  },
  en: {
    title: 'About PPC & BynaC', desc: 'An open tool that turns long novels into audiobooks — and a headset-wearing mascot.',
    what: 'PPC breaks "novel → audiobook" into a four-step pipeline: import, parse, synthesize, export. It never locks you to a single TTS engine — engines are pluggable modules, so you can pick the best voice per character and make the whole book sound like a radio drama.',
    mascot: 'BynaC is the project mascot: teal-gradient hair, yellow-green eyes, snowflake ornaments, and that black headset with a boom mic — reading aloud is literally her day job. You will meet her everywhere: the homepage hero, stickers, the 404 page, even empty states in the docs.',
    roadmap: 'Roadmap', roadmap_items: ['Stable v12.0.0 (out of rc)', 'More TTS engine adapters', 'Auto voice-casting suggestions', 'Complete bilingual docs'],
    contrib: 'Contributing', contrib_desc: 'PPC is open source under Apache-2.0. Typo fixes, doc improvements, new engine adapters — all welcome: fork the repo, create a branch, open a PR. Bug reports go to GitHub Issues.'
  }
}

/* ===== 404 ===== */
export const notFoundPage = {
  zh: { code: '404', sub: 'BynaC 在这一页迷路了', desc: '页面不存在或已被移动。让 BynaC 带你回到有声音的地方吧。', home: '回到首页', blog: '去逛博客' },
  en: { code: '404', sub: 'BynaC got lost on this page', desc: 'The page does not exist or has moved. Let BynaC walk you back.', home: 'Back home', blog: 'Browse the blog' }
}
