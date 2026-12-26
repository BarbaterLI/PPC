<#
.SYNOPSIS
    用 Nuitka 打包 PPC（standalone）→ compiled_output\ppc.dist\ppc.exe

.DESCRIPTION
    本项目有 3 类「静态分析看不见」的依赖，裸命令漏一个就是「编译成功、运行报错」：

    1. 包内数据文件 —— src/config/templates/config_template.yml（首次运行要拿它生成
       config.yml）、src/cli/help_commands.json（--help 的元数据）。用
       --include-package-data=src 一次带上。
    2. 动态导入的模块 —— ruamel.yaml（按名字插件式导入，漏了会回退 yaml.dump，
       config.yml 的注释全丢）；rich 13.x 的 rich._unicode_data（按 unicode17-0-0
       这种带版本号的名字动态导入）。后者按实际安装探测，14.x 不需要。
    3. 运行时要读的目录 —— webui dist（WebUI 静态资源）、extensions\（内置扩展，
       启动时扫描发现）、balcon\ 与 blb2txt\（扩展调用的第三方引擎 exe）。

    版本号与时间戳自动取值，避免手改命令时版本漂移。

.PARAMETER Clean
    编译前清掉 compiled_output。

.PARAMETER Minimal
    不带 balcon/blb2txt 引擎（省 13MB）。对应扩展仍可见，真正调用时才提示缺 exe，
    可用 PPC_BALCON / PPC_BLB2TXT 环境变量指向自己放置的引擎。

.PARAMETER OneFile
    打包成单个 exe（启动稍慢）。

.PARAMETER NoLto
    关闭 LTO（编译快很多，产物略慢）。

.PARAMETER Jobs
    编译并发数，默认 CPU 逻辑核心数。

.PARAMETER DryRun
    只打印将执行的命令，不编译。

.PARAMETER SkipSmoke
    编译后不自动执行 `ppc.exe --version` 冒烟测试。

.PARAMETER Python
    用于编译的 Python 解释器路径（别名 PythonPath）。也可通过环境变量 PYTHON 指定；
    默认取 PATH 中的 `python`。建议指向已安装 requirements.txt 与 Nuitka 的解释器。

.PARAMETER SaveLog
    保存完整编译日志到 compiled_output\build-<版本>-<时间戳>.log（UTF-8），控制台同时实时显示。

.PARAMETER LogFile
    指定编译日志保存路径（别名 LogPath），传入即自动开启日志保存；与 -SaveLog 二选一即可。

.EXAMPLE
    .\scripts\build_exe.ps1 -Python .\.venv\Scripts\python.exe -Clean -SaveLog
    使用项目虚拟环境完整编译并保存日志，完成后自动运行 --version 冒烟测试。

.EXAMPLE
    .\scripts\build_exe.ps1 -Minimal -NoLto -Jobs 8
    轻量打包，跳过大引擎与 LTO，用于快速验证。
#>
[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$Minimal,
    [switch]$OneFile,
    [switch]$NoLto,
    [int]$Jobs = 0,
    [switch]$DryRun,
    [switch]$SkipSmoke,
    [Alias('PythonPath')]
    [string]$Python = '',
    [switch]$SaveLog,
    [Alias('LogPath')]
    [string]$LogFile = '',
    [string]$OutputDir = ''
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Entry       = Join-Path $ProjectRoot 'ppc.py'
$Icon        = Join-Path $ProjectRoot 'icon.ico'
if (-not $OutputDir) {
    $OutputDir = Join-Path $ProjectRoot 'compiled_output'
} elseif (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = Join-Path $ProjectRoot $OutputDir
}
$Python      = if ($Python) { $Python } elseif ($env:PYTHON) { $env:PYTHON } else { 'python' }

function Get-ProjectVersion {
    $versionFile = Join-Path $ProjectRoot 'src\version.py'
    if (-not (Test-Path $versionFile)) { throw "找不到 $versionFile" }
    $match = Select-String -Path $versionFile -Pattern '__version__\s*=\s*["'']([^"'']+)["'']'
    if (-not $match) { throw '无法从 src\version.py 解析 __version__' }
    return $match.Matches[0].Groups[1].Value
}

function ConvertTo-WindowsVersion([string]$Version) {
    # Windows 版本资源要求四段数字：12.0.1 → 12.0.1.0，1.2 → 1.2.0.0
    # tag 风格（12.0.1-rc2-pre.1）的预发布标记在文件属性里没有位置，直接丢弃
    if ($Version -match '^(\d+)\.(\d+)(?:\.(\d+))?') {
        $build = if ($Matches[3]) { $Matches[3] } else { '0' }
        return "$($Matches[1]).$($Matches[2]).$build.0"
    }
    return '0.0.0.0'
}

function Test-PythonModule([string]$Module) {
    # 局部置为 Continue：Windows PowerShell 5.1 下对原生进程重定向 stderr
    # 在 ErrorActionPreference=Stop 时可能抛出 NativeCommandError。
    $ErrorActionPreference = 'Continue'
    & $Python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$Module') else 1)" 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

# ---------------------------------------------------------------- 前置检查

if ($Python -match '[\\/]') {
    $resolvedPy = Resolve-Path -LiteralPath $Python -ErrorAction SilentlyContinue
    if ($resolvedPy) { $Python = $resolvedPy.ProviderPath }
}

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$pyExitCode = 1
try {
    & $Python --version *> $null
    $pyExitCode = $LASTEXITCODE
} catch {
    $pyExitCode = 1
} finally {
    $ErrorActionPreference = $prevEAP
}
if ($pyExitCode -ne 0) {
    throw "Python 不可用（$Python）。请用 -Python 参数或环境变量 PYTHON 指定解释器。"
}

# 版本门槛：pyproject requires-python >= 3.12（且 3.13 移除了 stdlib audioop）
$ErrorActionPreference = 'Continue'
& $Python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" 2>$null | Out-Null
$pyVersionOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $prevEAP
if (-not $pyVersionOk) {
    throw "Python 版本需 >= 3.12（当前 $Python）。推荐 Python 3.12。"
}

# 批量模块检查（一次 Python 调用完成）。必须保持单行且不含内嵌双引号：
# Windows PowerShell 5.1 向原生进程传递多行 -c 参数存在转义缺陷，会导致代码截断、静默返回空结果。
# 统一按顶层包名探测（如 ruamel.yaml -> ruamel），避免 find_spec 因子包缺失抛出 ModuleNotFoundError。
$script:BatchCheckCode = "import importlib.util as u,sys;print('\n'.join(x for x in dict.fromkeys(sys.argv[1:]) if u.find_spec(x.split('.')[0]) is None))"

function Get-MissingPythonModules([string[]]$Modules) {
    if (-not $Modules -or $Modules.Count -eq 0) { return @() }
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $pyCodeExit = 0
    try {
        $found = & $Python -c $script:BatchCheckCode @Modules 2>$null
        $pyCodeExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
    }
    # 自检代码本身异常退出时宁可报错，不可当作"依赖全部存在"放行
    if ($pyCodeExit -ne 0) {
        throw "依赖预检执行失败（Python 检查代码退出码 $pyCodeExit，解释器 $Python）"
    }
    return @($found | Where-Object { $_ })
}

# 解释器信息明示，避免用户误用 PATH 或 PYTHON 环境变量指向其它环境
$ErrorActionPreference = 'Continue'
$pyVersionText = (& $Python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null | Select-Object -First 1)
$ErrorActionPreference = $prevEAP
Write-Host "编译解释器: $Python (Python $pyVersionText)"
$projectVenvPy = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if ($pyVersionText -and ($Python -ne $projectVenvPy) -and (Test-Path $projectVenvPy)) {
    Write-Host "提示：项目虚拟环境为 $projectVenvPy；当前使用其他解释器，请确认其依赖已装全且未混入无关大型包。" -ForegroundColor DarkYellow
}

# 核心依赖预检（对齐 requirements.txt 非可选部分）：缺失直接中止，避免打出残次包
$coreDeps = @(
    @{ Package = 'Flask';              Module = 'flask' },
    @{ Package = 'Flask-CORS';         Module = 'flask_cors' },
    @{ Package = 'werkzeug';           Module = 'werkzeug' },
    @{ Package = 'waitress';           Module = 'waitress' },
    @{ Package = 'aiohttp';            Module = 'aiohttp' },
    @{ Package = 'certifi';            Module = 'certifi' },
    @{ Package = 'typing_extensions';  Module = 'typing_extensions' },
    @{ Package = 'psutil';             Module = 'psutil' },
    @{ Package = 'beautifulsoup4';     Module = 'bs4' },
    @{ Package = 'lxml';               Module = 'lxml' },
    @{ Package = 'typer';              Module = 'typer' },
    @{ Package = 'click';              Module = 'click' },
    @{ Package = 'rich';               Module = 'rich' },
    @{ Package = 'pydantic';           Module = 'pydantic' },
    @{ Package = 'PyYAML';             Module = 'yaml' },
    @{ Package = 'ruamel.yaml';        Module = 'ruamel.yaml' },
    @{ Package = 'requests';           Module = 'requests' },
    @{ Package = 'packaging';          Module = 'packaging' }
)
$coreMissing = @(Get-MissingPythonModules ([string[]]($coreDeps | ForEach-Object { $_.Module })))
if ($coreMissing.Count -gt 0) {
    $missingPkgs = ($coreDeps | Where-Object { $coreMissing -contains $_.Module } | ForEach-Object { $_.Package }) -join ', '
    throw "当前解释器缺少核心依赖：$missingPkgs（$Python）。请先执行：& '$Python' -m pip install -r requirements.txt"
}

# 可选依赖预检（requirements.txt 标注优雅降级的包）：仅警告，说明具体影响
$optionalDeps = @(
    @{ Package = 'edge-tts';      Module = 'edge_tts';      Why = '在线 TTS 备用后端（主用内置定制副本）' },
    @{ Package = 'pydub';         Module = 'pydub';         Why = '混格式音频合并 / 解码拼接' },
    @{ Package = 'pyloudnorm';    Module = 'pyloudnorm';    Why = '响度标准化（将回退 RMS 标准化）' },
    @{ Package = 'gradio_client'; Module = 'gradio_client'; Why = '云端 gradio TTS 扩展' },
    @{ Package = 'openai';        Module = 'openai';        Why = 'LLM 发声人分配（ai assign / --llm-assign）' },
    @{ Package = 'pywin32';       Module = 'win32pipe';     Why = 'Windows 命名管道 IPC（回退 socket）' }
)
$optMissing = @(Get-MissingPythonModules ([string[]]($optionalDeps | ForEach-Object { $_.Module })))
if ($optMissing.Count -gt 0) {
    Write-Host '以下可选依赖未安装（不阻断编译，对应功能会降级或禁用）：' -ForegroundColor Yellow
    foreach ($d in $optionalDeps) {
        if ($optMissing -contains $d.Module) {
            Write-Host "  - $($d.Package)：$($d.Why)" -ForegroundColor Yellow
        }
    }
}

# 环境纯净度提示：全局环境常混入 matplotlib / gradio / librosa 等无关包，沿可选 import 链
# 被 Nuitka 拖进模块图会显著拉长编译时间、增大产物并触发 GUI 后端警告。
$bloatPackages = @(
    @{ Name = 'matplotlib'; Module = 'matplotlib' },
    @{ Name = 'gradio';     Module = 'gradio' },
    @{ Name = 'librosa';    Module = 'librosa' }
)
$presentBloat = @(Get-MissingPythonModules ([string[]]($bloatPackages | ForEach-Object { $_.Module })))
$bloatPresentNames = @($bloatPackages | Where-Object { $presentBloat -notcontains $_.Module } | ForEach-Object { $_.Name })
if ($bloatPresentNames.Count -gt 0) {
    $bloatText = $bloatPresentNames -join ' / '
    Write-Host "注意：该解释器装有 $bloatText 等非项目必需的大型包，可能被静态跟随拖入产物；如需精简编译推荐使用项目 .venv。" -ForegroundColor Yellow
}

# 完整捕获输出再取首行：管道接 Select-Object -First 1 会提前终止上游，
# 在原生进程输出多行时可能打断进程并让 $LASTEXITCODE 失真。
$ErrorActionPreference = 'Continue'
$nuitkaOutput = & $Python -m nuitka --version 2>&1
$nuitkaExitCode = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($nuitkaExitCode -ne 0) {
    throw "未安装 Nuitka（$Python）。请执行：& '$Python' -m pip install nuitka ordered-set zstandard"
}
$nuitkaVersion = ($nuitkaOutput | Select-Object -First 1)

# SCons MSVC 环境缓存自愈：SCons 4.10+ 会把 vcvars 输出缓存到本地 JSON；若曾在外壳受限/异常环境
# 探测生成过 WindowsSDKVersion 为空的缓存，后续正常编译也会复用残缺 INCLUDE/LIB 并报
# "Windows SDK must be installed"。这里仅移除该字段为空或解析后无数字版本的坏缓存，保留正常缓存。
if ($env:LOCALAPPDATA) {
    $msvcCacheDir = Join-Path $env:LOCALAPPDATA 'Nuitka\Nuitka\Cache\scons-msvc-config'
    if (Test-Path $msvcCacheDir) {
        foreach ($cacheItem in Get-ChildItem -Path $msvcCacheDir -Filter 'content-*.json' -File -ErrorAction SilentlyContinue) {
            try {
                $msvcEntries = @(Get-Content -LiteralPath $cacheItem.FullName -Raw -Encoding UTF8 | ConvertFrom-Json)
                $needDrop = $false
                foreach ($msvcEntry in $msvcEntries) {
                    if ($msvcEntry.data -and ($msvcEntry.data.PSObject.Properties.Name -contains 'WindowsSDKVersion')) {
                        $hasSdkVersion = $false
                        foreach ($sdkVerItem in @($msvcEntry.data.WindowsSDKVersion)) {
                            if ($sdkVerItem -and ($sdkVerItem.Trim('\').Length -gt 0)) { $hasSdkVersion = $true }
                        }
                        if (-not $hasSdkVersion) { $needDrop = $true; break }
                    }
                }
                if ($needDrop) {
                    Write-Host "清理无效的 MSVC 环境缓存（WindowsSDKVersion 为空）: $($cacheItem.Name)" -ForegroundColor Yellow
                    Remove-Item -LiteralPath $cacheItem.FullName -Force -ErrorAction SilentlyContinue
                }
            } catch { }
        }
    }
}

if (-not (Test-Path $Entry)) { throw "找不到入口 $Entry" }
if (-not (Test-Path $Icon)) { Write-Warning "缺少 icon.ico，将不带图标编译（不影响运行）" }

$webuiDist = Join-Path $ProjectRoot 'webui\WebUI-Vue\dist'
if (-not (Test-Path $webuiDist)) {
    Write-Warning ('webui\WebUI-Vue\dist 不存在：打出来的包 WebUI 不好用。' +
        '先在 webui\WebUI-Vue 下 npm ci && npm run build（本地库 WinUI-Web-Library 要先各自构建）')
}

$hasClang = $null -ne (Get-Command clang -ErrorAction SilentlyContinue)
if (-not $hasClang) { Write-Warning 'PATH 中没有 clang，将回退 MSVC（若也没有则 Nuitka 会下载 MinGW）' }

$version    = Get-ProjectVersion
$winVersion = ConvertTo-WindowsVersion $version
$stamp      = Get-Date -Format 'yyyyMMddHH'
$jobCount   = if ($Jobs -gt 0) { $Jobs } else { [Environment]::ProcessorCount }

Write-Host "版本: $version  ->  Windows 版本资源 $winVersion"
Write-Host "Nuitka: $nuitkaVersion"
Write-Host "并发: $jobCount"
if ($Minimal) { Write-Host '引擎: 已裁剪（balcon/blb2txt 不打包）' }

# ---------------------------------------------------------------- 清理

if ($Clean -and (Test-Path $OutputDir)) {
    Write-Host "清理旧产物 $OutputDir"
    Remove-Item -LiteralPath $OutputDir -Recurse -Force -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------- 组装参数

# 必需：目录 → dist 内目标路径
# Raw=$true 用 --include-raw-dir：Nuitka 的 --include-data-dir 默认排除 .py/.exe/.dll
# （default_ignored_suffixes），而运行时扩展加载器要求磁盘上有 __init__.py/extension.py，
# balcon/blb2txt 引擎也需要真实的 .exe 与 .dll。
$RequiredDirs = @(
    @{ Src = 'webui/WebUI-Vue/dist'; Dest = 'webui/WebUI-Vue/dist'; Why = 'WebUI 静态资源（缺则 /webui 404）'; Raw = $false }
    @{ Src = 'extensions';           Dest = 'extensions';           Why = '内置扩展源码（缺则三个扩展消失）'; Raw = $true }
)

# 可选：第三方引擎，只有对应扩展真正被调用时才需要
$OptionalDirs = @(
    @{ Src = 'balcon';  Dest = 'balcon';  Why = 'balcon TTS 后端引擎'; Raw = $true }
    @{ Src = 'blb2txt'; Dest = 'blb2txt'; Why = '电子书抽取引擎'; Raw = $true }
)

$argList = [System.Collections.Generic.List[string]]::new()
$argList.Add('-m')
$argList.Add('nuitka')
$argList.Add('--standalone')
$argList.Add("--output-dir=$OutputDir")
$argList.Add('--output-filename=ppc.exe')
# 首次编译 Nuitka 会下载 dependency walker / ccache 等，交互确认会卡住
$argList.Add('--assume-yes-for-downloads')
if ($OneFile) { $argList.Add('--onefile') }
$argList.Add("--jobs=$jobCount")
$argList.Add('--include-package-data=src')
# PEP 562 / importlib.import_module 通过字符串映射惰性导入子模块，Nuitka 静态分析
# 不保证全部追踪到；显式包含整个 src 包，避免运行期 ModuleNotFoundError。
$argList.Add('--include-package=src')
# edge_tts 的 SSL 上下文通过 certifi.where() 读取 cacert.pem，确保 CA 包随产物分发
$argList.Add('--include-package-data=certifi')
$argList.Add('--include-package=ruamel.yaml')
# 测试不该进产物（scripts / compiled_output 不是可导入包，静态分析不会跟随）
$argList.Add('--nofollow-import-to=tests')
# 运行时不会使用 setuptools / unittest / pytest；这类 import 常出现在 ruamel.yaml.clibz.setup
# （C 扩展构建脚本）和 pyparsing.testing 中，跟随只会触发 anti-bloat 警告并拖大模块图。
# 注意 anti-bloat 管理的模块必须用专用 --noinclude-*-mode 才能关闭（普通 nofollow 会被其覆盖）。
$argList.Add('--noinclude-setuptools-mode=nofollow')
$argList.Add('--noinclude-unittest-mode=nofollow')
$argList.Add('--noinclude-pytest-mode=nofollow')
# 若 matplotlib 被无关包间接拖入，按无头后端处理，避免 GUI toolkit nanny 警告与 Qt 库依赖
$argList.Add('--enable-plugin=no-qt')
$argList.Add('--windows-console-mode=force')

# rich 13.x 把字符宽度表拆成 unicode<ver>.py 再拼名字动态导入，静态分析看不到；
# 14.x 已改回静态的 _cell_widths.py，此时该包不存在，硬写会让 Nuitka 直接 FATAL。
if (Test-PythonModule 'rich._unicode_data') {
    $argList.Add('--include-package=rich._unicode_data')
    Write-Host 'rich: 检测到 _unicode_data（13.x），已显式包含'
}

$dirs = @($RequiredDirs)
if (-not $Minimal) { $dirs += $OptionalDirs }
foreach ($item in $dirs) {
    $srcPath = Join-Path $ProjectRoot ($item.Src -replace '/', '\')
    if (Test-Path $srcPath) {
        $dirFlag = if ($item.Raw) { '--include-raw-dir' } else { '--include-data-dir' }
        $argList.Add("$dirFlag=$($item.Src)=$($item.Dest)")
    } else {
        Write-Warning "跳过 $($item.Src)：目录不存在（$($item.Why)）"
    }
}
# raw 模式会连 __pycache__ 一起拷贝，显式排除掉字节码缓存
$argList.Add('--noinclude-data-files=extensions/*/__pycache__/*')
$argList.Add('--noinclude-data-files=extensions/*.pyc')

# 部分第三方库在运行时通过 importlib.metadata.version() 查依赖版本：
# - openai vendored 的 httpx_aiohttp import 时检查 metadata.version("aiohttp")
# - werkzeug 开发服务器请求头拼接 metadata.version("werkzeug")
# - --version 卡片在编译模式下回退 importlib.metadata 读取 edge-tts / rich 版本
foreach ($distName in @('edge-tts', 'rich', 'aiohttp', 'Werkzeug', 'Flask', 'click')) {
    $argList.Add("--include-distribution-metadata=$distName")
}

$argList.Add('--company-name=BLY Team / BarbaterLI')
$argList.Add('--product-name=PPC_NEXT')
$argList.Add("--file-version=$winVersion")
$argList.Add("--product-version=$winVersion")
$argList.Add("--file-description=PPC $version release$stamp")
$argList.Add('--copyright=(c) BLY Team - github.com/BarbaterLI/PPC')
if (Test-Path $Icon) { $argList.Add("--windows-icon-from-ico=$Icon") }
if (-not $NoLto) { $argList.Add('--lto=yes') }
if ($hasClang) { $argList.Add('--clang') }
$argList.Add($Entry)

$printable = ($argList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
$pythonDisplay = if ($Python -match '\s') { '"' + $Python + '"' } else { $Python }
$resolvedLogFile = ''
if ($SaveLog -or $LogFile) {
    if ($LogFile) {
        $resolvedLogFile = [System.IO.Path]::GetFullPath($LogFile)
    } else {
        $resolvedLogFile = Join-Path $OutputDir "build-$version-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
    }
}

Write-Host ''
Write-Host "$pythonDisplay $printable"
Write-Host ''
if ($resolvedLogFile) { Write-Host "日志文件: $resolvedLogFile" }

if ($DryRun) {
    Write-Host ''
    Write-Host '(-DryRun：未编译)'
    $global:LASTEXITCODE = 0
    return
}

# ---------------------------------------------------------------- 编译

# 字节流双写包装器：控制台实时显示的同时把 UTF-8 原始字节写入日志文件。
# 不经 PowerShell 管道，避免 PS5.1 stderr ErrorRecord 包装、管道卡顿与默认 UTF-16 落盘问题。
# 必须保持单行且不含内嵌双引号（兼容 PS5.1 原生参数传递）；\n 由 Python exec 解析为多行循环。
# 注意必须用 os.read(fd, size)：BufferedReader.read(8192) 会阻塞凑满 8192 字节或 EOF 才返回，
# 导致长任务前期小量输出被积压、日志和屏幕长时间不动（假卡死）。os.read 有数据立即返回。
$LogWrapperCode = "import os,subprocess,sys; env=dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1'); p=subprocess.Popen(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env); f=open(sys.argv[1], 'wb'); f.write(('CMD: ' + ' '.join(sys.argv[2:]) + '\n').encode('utf-8')); f.flush(); exec('while True:\n b=os.read(p.stdout.fileno(), 65536)\n if not b: break\n f.write(b); f.flush()\n try:\n  sys.stdout.buffer.write(b); sys.stdout.buffer.flush()\n except Exception: pass\n'); rc=p.wait(); f.write(('\nEXIT_CODE: ' + str(rc) + '\n').encode('utf-8')); f.close(); sys.exit(rc)"

Push-Location $ProjectRoot
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$exitCode = 1
try {
    $nuitkaArgs = $argList.ToArray()
    if ($resolvedLogFile) {
        $logParent = Split-Path -Parent $resolvedLogFile
        if ($logParent -and -not (Test-Path $logParent)) {
            New-Item -ItemType Directory -Path $logParent -Force | Out-Null
        }
        & $Python -c $LogWrapperCode $resolvedLogFile $Python @nuitkaArgs
    } else {
        & $Python @nuitkaArgs
    }
    $exitCode = $LASTEXITCODE
} catch {
    $exitCode = 1
    [Console]::Error.WriteLine("编译进程异常：$($_.Exception.Message)")
} finally {
    $ErrorActionPreference = $prevEAP
    Pop-Location
}

if ($resolvedLogFile -and (Test-Path $resolvedLogFile)) {
    $logKB = [math]::Round(((Get-Item -LiteralPath $resolvedLogFile).Length / 1KB), 1)
    Write-Host "完整编译日志已保存: $resolvedLogFile ($logKB KB)"
}

if ($exitCode -ne 0) {
    # 不能 Write-Error：$ErrorActionPreference='Stop' 下会立即终止脚本并以 1 退出，
    # 丢失 Nuitka 的真实退出码；直接写 stderr 再 exit 保留失败分类信息。
    [Console]::Error.WriteLine("编译失败（exit=$exitCode）")
    if ($resolvedLogFile) { [Console]::Error.WriteLine("排查请查看日志: $resolvedLogFile") }
    exit $exitCode
}

$target = if ($OneFile) { Join-Path $OutputDir 'ppc.exe' } else { Join-Path $OutputDir 'ppc.dist' }
Write-Host ''
Write-Host "产物: $target"
if (Test-Path $target -PathType Container) {
    $sizeMB = [math]::Round(((Get-ChildItem $target -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
    Write-Host "大小: $sizeMB MB"
} elseif (Test-Path $target -PathType Leaf) {
    $sizeMB = [math]::Round(((Get-Item -LiteralPath $target).Length / 1MB), 1)
    Write-Host "大小: $sizeMB MB"
} else {
    Write-Warning "未找到产物 $target"
}
# OneFile 时产物是文件，cd 应进入输出目录而不是 exe 本身
$cdTarget = if ($OneFile) { $OutputDir } else { $target }
$exeFile = if ($OneFile) { $target } else { Join-Path $target 'ppc.exe' }

if (-not $SkipSmoke) {
    Write-Host ''
    Write-Host '冒烟测试：ppc.exe --version'
    if (-not (Test-Path $exeFile -PathType Leaf)) {
        throw "未找到可执行文件 $exeFile"
    }
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $exeFile --version
        $smokeExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
    }
    if ($smokeExit -ne 0) {
        [Console]::Error.WriteLine("冒烟测试失败（exit=$smokeExit）：$exeFile --version")
        exit $smokeExit
    }
    if (-not $OneFile) {
        # 防止 --include-data-dir 过滤 .py 导致扩展目录只剩 manifest.yml 的回归
        $extInit = Join-Path $target 'extensions\balcon\__init__.py'
        if (-not (Test-Path $extInit -PathType Leaf)) {
            [Console]::Error.WriteLine("打包校验失败：缺少扩展源码文件 $extInit")
            exit 1
        }
        Write-Host '扩展源码打包校验通过（extensions/balcon/__init__.py 在位）'
    }
}

Write-Host ''
Write-Host '进一步自检：'
Write-Host "  cd `"$cdTarget`""
Write-Host '  .\ppc.exe ext list'
Write-Host '  .\ppc.exe doctor --no-network'
$global:LASTEXITCODE = 0
