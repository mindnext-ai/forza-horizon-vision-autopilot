@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
title Forza VisionAI V2 - 环境安装器

:: ============================================================
::  setup.bat - Forza VisionAI V2 一键环境安装脚本
::  功能: conda 环境创建 + PyTorch + 依赖安装 + 验证
::  位置: one-click-packages\setup.bat
:: ============================================================

:: ---- 颜色定义 (纯文本兼容模式) ----
:: 移除 for/f+cmd 方式获取 ESC 字符 (该方法在某些 Windows 环境下会导致脚本闪退)
:: 改用空字符串，放弃颜色但确保所有环境兼容
set "RED="
set "GREEN="
set "YELLOW="
set "BLUE="
set "CYAN="
set "BOLD="
set "RESET="

set "ENV_NAME=forza-visionai"

echo.
echo %CYAN%%BOLD%==========================================================%RESET%
echo %CYAN%%BOLD%   Forza VisionAI V2 - 环境一键安装%RESET%
echo %CYAN%%BOLD%==========================================================%RESET%
echo.
echo  本脚本将执行以下步骤:
echo    1. 检查 conda 是否安装
echo    2. 创建 conda 环境 %ENV_NAME% (Python 3.10)
echo    3. 安装 PyTorch (CUDA 11.8)
echo    4. 安装核心依赖 (opencv, pandas, numpy 等)
echo    5. 安装 V2 依赖 (open_clip_torch)
echo    6. 安装推理依赖 (vgamepad, keyboard, windows-capture)
echo    7. 验证安装
echo    8. 提示安装 ViGEmBus 驱动
echo.
echo  %YELLOW%注意: 首次安装需要下载大量包，请耐心等待%RESET%
echo  %YELLOW%注意: 需要 NVIDIA GPU 和 CUDA 11.8+ 驱动%RESET%
echo.
set /p "confirm=确认开始安装? [Y/n]: "
if /i "!confirm!"=="n" goto :quit

echo.
echo %CYAN%----------------------------------------------------------%RESET%

:: ============================================================
:: 步骤 1: 检查 conda
:: ============================================================
echo %BLUE%[1/8] 检查 conda ...%RESET%
call :find_conda
if !errorlevel! neq 0 (
    echo   %RED%[失败] 未找到 conda%RESET%
    echo   %YELLOW%       请先安装 Miniconda 或 Anaconda:%RESET%
    echo   %YELLOW%       https://docs.conda.io/en/latest/miniconda.html%RESET%
    echo   %YELLOW%       安装后重新运行本脚本%RESET%
    goto :failed
)
for /f "tokens=*" %%v in ('conda --version 2^>^&1') do set "CONDA_VER=%%v"
echo   %GREEN%[OK]%RESET% !CONDA_VER!

:: ============================================================
:: 步骤 2: 创建 conda 环境
:: ============================================================
echo %BLUE%[2/8] 创建 conda 环境 '!ENV_NAME!' (Python 3.10) ...%RESET%
call conda env list 2>nul | findstr /c:"!ENV_NAME!" >nul 2>&1
if !errorlevel! equ 0 (
    echo   %YELLOW%[提示] 环境 '!ENV_NAME!' 已存在，跳过创建%RESET%
    echo   %YELLOW%       如需重建请先执行: conda env remove -n !ENV_NAME!%RESET%
) else (
    call conda create -n !ENV_NAME! python=3.10 -y
    if !errorlevel! neq 0 (
        echo   %RED%[失败] 创建 conda 环境失败%RESET%
        goto :failed
    )
    echo   %GREEN%[OK]%RESET% 环境 '!ENV_NAME!' 创建成功
)
call conda activate !ENV_NAME!
if !errorlevel! neq 0 (
    echo   %RED%[失败] 无法激活环境 '!ENV_NAME!'%RESET%
    goto :failed
)
echo   %GREEN%[OK]%RESET% 已激活 '!ENV_NAME!'

:: ============================================================
:: 步骤 3: 安装 PyTorch (CUDA 11.8)
:: ============================================================
echo %BLUE%[3/8] 安装 PyTorch (CUDA 11.8) ...%RESET%
echo   %YELLOW%       正在下载，这可能需要几分钟 ...%RESET%
call pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
if !errorlevel! neq 0 (
    echo   %RED%[失败] PyTorch 安装失败%RESET%
    echo   %YELLOW%       可能原因: 网络问题或 CUDA 版本不匹配%RESET%
    echo   %YELLOW%       替代方案 (CPU版): pip install torch torchvision%RESET%
    goto :failed
)
echo   %GREEN%[OK]%RESET% PyTorch 安装成功

:: ============================================================
:: 步骤 4: 安装核心依赖
:: ============================================================
echo %BLUE%[4/8] 安装核心依赖 ...%RESET%
call pip install opencv-python pandas numpy scipy matplotlib
if !errorlevel! neq 0 (
    echo   %RED%[失败] 核心依赖安装失败%RESET%
    goto :failed
)
echo   %GREEN%[OK]%RESET% 核心依赖安装成功 (opencv, pandas, numpy, scipy, matplotlib)

:: ============================================================
:: 步骤 5: 安装 V2 依赖
:: ============================================================
echo %BLUE%[5/8] 安装 V2 依赖 (open_clip_torch) ...%RESET%
call pip install open_clip_torch
if !errorlevel! neq 0 (
    echo   %RED%[失败] open_clip_torch 安装失败%RESET%
    echo   %YELLOW%       V2 语言条件控制 (VLA) 需要此依赖%RESET%
    goto :failed
)
echo   %GREEN%[OK]%RESET% open_clip_torch 安装成功

:: ============================================================
:: 步骤 6: 安装推理依赖
:: ============================================================
echo %BLUE%[6/8] 安装推理依赖 (vgamepad, keyboard, windows-capture) ...%RESET%
call pip install vgamepad keyboard
if !errorlevel! neq 0 (
    echo   %YELLOW%[警告] 部分推理依赖安装失败 (vgamepad/keyboard)%RESET%
    echo   %YELLOW%       推理功能将不可用，但训练不受影响%RESET%
) else (
    echo   %GREEN%[OK]%RESET% vgamepad, keyboard 安装成功
)
call pip install windows-capture
if !errorlevel! neq 0 (
    echo   %YELLOW%[警告] windows-capture 安装失败%RESET%
    echo   %YELLOW%       屏幕捕获功能将不可用%RESET%
    echo   %YELLOW%       替代方案: pip install mss pywin32%RESET%
) else (
    echo   %GREEN%[OK]%RESET% windows-capture 安装成功
)

:: ============================================================
:: 步骤 7: 验证安装
:: ============================================================
echo %BLUE%[7/8] 验证安装 ...%RESET%
set "VERIFY_OK=1"
echo   验证 PyTorch + CUDA:
python -c "import torch; print('    torch:', torch.__version__); print('    CUDA available:', torch.cuda.is_available()); print('    CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
if !errorlevel! neq 0 (
    echo   %RED%[失败] torch 导入失败%RESET%
    set "VERIFY_OK=0"
)
echo   验证其他依赖:
for %%m in (cv2 pandas numpy open_clip_torch) do (
    python -c "import %%m" >nul 2>&1
    if !errorlevel! neq 0 (
        echo   %RED%[缺失]%RESET% %%m
        set "VERIFY_OK=0"
    ) else (
        echo   %GREEN%[OK]%RESET%   %%m
    )
)
for %%m in (vgamepad keyboard windows_capture) do (
    python -c "import %%m" >nul 2>&1
    if !errorlevel! neq 0 (
        echo   %YELLOW%[缺失]%RESET% %%m (推理依赖，训练不需要)
    ) else (
        echo   %GREEN%[OK]%RESET%   %%m
    )
)
if "!VERIFY_OK!"=="0" (
    echo   %RED%[警告] 部分核心依赖验证失败，请检查上方输出%RESET%
) else (
    echo   %GREEN%[OK]%RESET% 核心依赖全部验证通过
)

:: ============================================================
:: 步骤 8: 提示安装 ViGEmBus 驱动
:: ============================================================
echo %BLUE%[8/8] 检查 ViGEmBus 驱动 ...%RESET%
set "VIGEM_OK=0"
reg query "HKLM\SYSTEM\CurrentControlSet\Services\ViGEmBus" >nul 2>&1
if !errorlevel! equ 0 set "VIGEM_OK=1"
if "!VIGEM_OK!"=="0" (
    reg query "HKLM\SOFTWARE\Nefarius Software Solutions e.U." /s >nul 2>&1
    if !errorlevel! equ 0 set "VIGEM_OK=1"
)
if "!VIGEM_OK!"=="1" (
    echo   %GREEN%[OK]%RESET% ViGEmBus 驱动已安装
) else (
    echo   %YELLOW%[需要手动安装] ViGEmBus 虚拟手柄驱动%RESET%
    echo   %YELLOW%       这是推理控制游戏的必需驱动:%RESET%
    echo   %CYAN%         https://github.com/ViGEm/ViGEmBus/releases%RESET%
    echo   %YELLOW%       下载最新版 ViGEmBusSetup_x64.exe 并安装%RESET%
    echo   %YELLOW%       安装后需重启电脑%RESET%
)

echo.
echo %CYAN%==========================================================%RESET%
if "!VERIFY_OK!"=="1" (
    echo %GREEN%%BOLD%环境安装完成!%RESET%
    echo.
    echo %CYAN%下一步:%RESET%
    if "!VIGEM_OK!"=="0" (
        echo   %YELLOW%1. 安装 ViGEmBus 驱动 (见上方链接) 并重启%RESET%
        echo   %CYAN%  2. 运行 train.bat 训练模型%RESET%
        echo   %CYAN%  3. 运行 start.bat 启动推理%RESET%
    ) else (
        echo   %CYAN%1. 运行 train.bat 训练模型%RESET%
        echo   %CYAN%2. 运行 start.bat 启动推理%RESET%
    )
) else (
    echo %RED%安装过程中存在问题，请检查上方输出%RESET%
)
echo %CYAN%==========================================================%RESET%
echo.
pause
goto :quit

:: ============================================================
:: 安装失败
:: ============================================================
:failed
echo.
echo %RED%==========================================================%RESET%
echo %RED%安装失败! 请检查上方错误信息%RESET%
echo %RED%==========================================================%RESET%
echo.
echo %YELLOW%常见解决方案:%RESET%
echo   - 网络超时: 重试或配置 pip 国内镜像源
echo     pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
echo   - CUDA 版本不匹配: 检查 nvidia-smi 输出的 CUDA 版本
echo   - 权限不足: 以管理员身份运行本脚本
echo.
pause
goto :quit

:: ============================================================
:: 退出
:: ============================================================
:quit
echo.
echo 再见!
echo.
pause
endlocal
exit /b 0

:: ============================================================
:: 子程序: 查找并初始化 conda
:: ============================================================
:find_conda
where conda >nul 2>&1
if !errorlevel! equ 0 exit /b 0
for %%P in (
    "%USERPROFILE%\miniconda3\Scripts\activate.bat"
    "%USERPROFILE%\anaconda3\Scripts\activate.bat"
    "%USERPROFILE%\Miniconda3\Scripts\activate.bat"
    "%USERPROFILE%\Anaconda3\Scripts\activate.bat"
    "C:\ProgramData\miniconda3\Scripts\activate.bat"
    "C:\ProgramData\anaconda3\Scripts\activate.bat"
    "C:\ProgramData\Miniconda3\Scripts\activate.bat"
    "C:\ProgramData\Anaconda3\Scripts\activate.bat"
    "C:\miniconda3\Scripts\activate.bat"
    "C:\anaconda3\Scripts\activate.bat"
) do (
    if exist %%P (
        call %%P >nul 2>&1
        where conda >nul 2>&1
        if !errorlevel! equ 0 exit /b 0
    )
)
exit /b 1
