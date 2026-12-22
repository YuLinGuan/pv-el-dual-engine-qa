@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   光伏电池片 EL 智能质检系统 - 一键启动脚本
echo ============================================================

set "PY_CMD="
for %%C in ("py -3.11" "py -3.12" "py -3.10" "python") do (
    if not defined PY_CMD (
        %%~C -c "import sys; raise SystemExit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1
        if !errorlevel! equ 0 (
            set "PY_CMD=%%~C"
        )
    )
)

if not exist ".venv\Scripts\python.exe" (
    if not defined PY_CMD (
        echo [错误] 未检测到 Python 3.10 - 3.12 环境！
        echo        请前往 https://www.python.org/downloads/ 下载安装 Python 3.11 或 3.12（安装时勾选 Add Python to PATH）。
        pause
        exit /b 1
    )
    echo [1/4] 首次运行：正在使用 %PY_CMD% 创建本地虚拟环境 .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败，请检查磁盘空间或 Python 安装完整性。
        pause
        exit /b 1
    )
    echo [2/4] 正在通过清华大学 PyPI 镜像安装运行依赖（无需代理）...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
    if errorlevel 1 (
        echo [错误] 依赖安装失败！请检查网络连接后重试，或删除 .venv 目录后重新运行 start.bat。
        pause
        exit /b 1
    )
) else (
    echo [1/4] 检测到已有 .venv 虚拟环境，跳过依赖安装。
)

if not exist ".env" (
    if exist ".env.example" (
        copy /y ".env.example" ".env" >nul
        echo [2/4] 已自动生成配置文件 .env（默认 DeepSeek，不填 Key 也可离线使用本地规则报告）。
    )
) else (
    echo [2/4] 已检测到配置文件 .env。
)

echo [3/4] 正在核查本地模型权重...
set "WEIGHT_WARN=0"
if not exist "weights\model_a_el.onnx" (
    echo [提示] 缺少模型 A 权重：weights\model_a_el.onnx
    set "WEIGHT_WARN=1"
)
if not exist "weights\model_b_yolov8s.pt" (
    echo [提示] 缺少模型 B 权重：weights\model_b_yolov8s.pt（界面中可先使用模型 A）
    set "WEIGHT_WARN=1"
)
if not exist "weights\patchcore\model.pt" (
    echo [提示] 缺少 PatchCore 权重：weights\patchcore\model.pt
    set "WEIGHT_WARN=1"
)
if "%WEIGHT_WARN%"=="0" (
    echo       模型 A、模型 B 与 PatchCore 本地权重均已就绪。
)

set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit" >nul 2>&1
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    (
        echo [general]
        echo email = ""
    ) > "%USERPROFILE%\.streamlit\credentials.toml"
)

if /i "%~1"=="--check-only" (
    echo [4/4] 检查完成（--check-only 模式），未启动 Streamlit 服务。
    exit /b 0
)

echo [4/4] 正在离线启动 Streamlit Web 系统（首次加载约需 5-10 秒）...
echo       关闭本窗口即可停止服务。
".venv\Scripts\python.exe" -m streamlit run app\Home.py --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo [错误] Streamlit 启动异常退出，请查看上方报错信息或截图反馈。
    pause
    exit /b 1
)
exit /b 0
