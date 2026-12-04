#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把工具打包成带 MindNext 版本信息的独立 exe。

产物：
    dist/MindNextCollector/MindNextCollector.exe   （默认 onedir，启动快、最稳）
    dist/MindNextCollector.exe                     （--onefile，单文件但启动慢）

版本信息资源（CompanyName / ProductName / FileDescription …）由
`collector/branding.py` 生成，保证"界面写的"和"exe 属性里写的"永远一致。

本脚本自己生成 PyInstaller 的 .spec，而不是用命令行参数，目的是能过滤掉
Windows 自带的 UCRT 运行库（ucrtbase.dll / api-ms-win-crt-*.dll）：
这些 DLL 每个 Windows 10+ 都有，**不需要**打进包里，而从 System32 复制它们
既容易失败（实测 COLLECT 阶段被锁住报 PermissionError），也徒增体积。

关于"发行商"显示的说明（重要）：
    Windows 防火墙/UAC 弹窗、任务管理器的「发布者」列，读的是
    **可执行文件的代码签名证书**，不是版本信息资源。
    没有 MindNext 的代码签名证书时，这些地方只会显示「未知发行商」；
    而文件属性 → 详细信息 里的「公司名 / 产品名」会正确显示 MindNext。
    拿到证书后加 --sign 参数即可补签。

用法：
    python build_exe.py                  # onedir（推荐）
    python build_exe.py --onefile        # 单文件
    python build_exe.py --sign cert.pfx  # 构建后签名
    python build_exe.py --clean          # 先清理 build/ dist/
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent
for _extra in (TOOL_ROOT, TOOL_ROOT / "build_tools", TOOL_ROOT / "vendor"):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from collector.branding import (APP_NAME, COPYRIGHT, DESCRIPTION,  # noqa: E402
                                EXE_NAME, PUBLISHER, VERSION,
                                VERSION_LANG_ID, VERSION_TUPLE,
                                version_string)

#: 不打包的 Windows 自带运行库
SYSTEM_DLL_PREFIXES = ("ucrtbase.dll", "api-ms-win-")
#: 明确排除的第三方大包（采集端用不到，能让产物小很多）
EXCLUDED_MODULES = ["torch", "torchvision", "matplotlib", "pandas", "scipy",
                    "pytest", "IPython", "notebook", "sqlite3.test",
                    "tkinter.test", "unittest"]


# ---------------------------------------------------------------- 版本资源

def version_file_text() -> str:
    """生成 PyInstaller 用的 VSVersionInfo 文件内容。"""
    strings = [
        ("CompanyName", PUBLISHER),
        ("FileDescription", DESCRIPTION),
        ("FileVersion", version_string()),
        ("InternalName", EXE_NAME),
        ("LegalCopyright", COPYRIGHT),
        ("OriginalFilename", f"{EXE_NAME}.exe"),
        ("ProductName", APP_NAME),
        ("ProductVersion", version_string()),
    ]
    entries = ",\n".join(
        f"                StringStruct('{key}', '{value}')"
        for key, value in strings)

    return f"""# 由 build_exe.py 自动生成，请勿手工修改
# 品牌信息的唯一来源是 collector/branding.py
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={VERSION_TUPLE},
    prodvers={VERSION_TUPLE},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '{VERSION_LANG_ID}',
        [
{entries}
        ])
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""


# ---------------------------------------------------------------- spec

def spec_text(onefile: bool, version_path: Path) -> str:
    """生成 PyInstaller spec。"""
    if onefile:
        exe_block = f"""exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name={EXE_NAME!r},
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=r'{version_path}',
)"""
        collect_block = ""
    else:
        exe_block = f"""exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name={EXE_NAME!r},
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=r'{version_path}',
)"""
        collect_block = f"""
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name={EXE_NAME!r},
)"""

    return f'''# -*- mode: python ; coding: utf-8 -*-
# 由 build_exe.py 自动生成，请勿手工修改
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = ['self_test', 'PIL._tkinter_finder']
_tmp = collect_all('windows_capture')
datas += _tmp[0]
binaries += _tmp[1]
hiddenimports += _tmp[2]

a = Analysis(
    [r'{TOOL_ROOT / "main.py"}'],
    pathex=[r'{TOOL_ROOT}', r'{TOOL_ROOT / "vendor"}'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={EXCLUDED_MODULES!r},
    noarchive=False,
    optimize=0,
)

# Windows 10/11 自带 UCRT（ucrtbase.dll 与 api-ms-win-crt-*.dll），
# 不需要打包；从 System32 复制它们还容易失败（实测 COLLECT 阶段
# 卡在 ucrtbase.dll 上 PermissionError）。VCRUNTIME140/msvcp140
# 保留，因为不能假定目标机器装了 VC++ 运行库。
_SYSTEM_DLL_PREFIXES = {SYSTEM_DLL_PREFIXES!r}
a.binaries = [b for b in a.binaries
              if not any(b[0].lower().startswith(p)
                         for p in _SYSTEM_DLL_PREFIXES)]

pyz = PYZ(a.pure)

{exe_block}
{collect_block}
'''


# ---------------------------------------------------------------- 构建

def find_pyinstaller() -> list[str] | None:
    exe = TOOL_ROOT / "build_tools" / "bin" / "pyinstaller.exe"
    if exe.is_file():
        return [str(exe)]
    try:
        import PyInstaller  # noqa: F401
        return [sys.executable, "-m", "PyInstaller"]
    except Exception:
        return None


def build(args) -> int:
    pyinstaller = find_pyinstaller()
    if pyinstaller is None:
        print("[失败] 没有找到 PyInstaller。")
        print("       请先运行 build_exe.bat，或手动安装：")
        print(f'       python -m pip install --target "{TOOL_ROOT / "build_tools"}" pyinstaller')
        return 2

    build_dir = TOOL_ROOT / "build"
    dist_dir = TOOL_ROOT / "dist"
    if args.clean:
        for path in (build_dir, dist_dir):
            if path.exists():
                print(f"[清理] {path}")
                shutil.rmtree(path, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    version_path = build_dir / "version_info.txt"
    version_path.write_text(version_file_text(), encoding="utf-8")
    spec_path = build_dir / f"{EXE_NAME}.spec"
    spec_path.write_text(spec_text(args.onefile, version_path), encoding="utf-8")

    print(f"[版本资源] 公司名 = {PUBLISHER}")
    print(f"           产品名 = {APP_NAME}")
    print(f"           版本   = {version_string()}")
    print(f"           版权   = {COPYRIGHT}")
    print(f"[模式]     {'单文件 onefile' if args.onefile else '目录 onedir'}")
    print(f"[spec]     {spec_path}")
    print()

    command = list(pyinstaller) + [
        "--noconfirm",
        "--distpath", str(dist_dir),
        "--workpath", str(build_dir / "work"),
        str(spec_path),
    ]
    print("[构建] 开始，可能需要 1~3 分钟 ...")
    print()
    result = subprocess.run(command, cwd=str(TOOL_ROOT))
    if result.returncode != 0:
        print(f"\n[失败] PyInstaller 退出码 {result.returncode}")
        print("       如果卡在某个系统 DLL 上（PermissionError），")
        print("       多半是杀毒软件正在扫描新生成的文件，稍后重跑一次即可。")
        return result.returncode

    target = (dist_dir / f"{EXE_NAME}.exe") if args.onefile \
        else (dist_dir / EXE_NAME / f"{EXE_NAME}.exe")
    if not target.is_file():
        print(f"[失败] 没有找到产物: {target}")
        return 1

    size_mb = target.stat().st_size / (1024 ** 2)
    folder_mb = 0.0
    if not args.onefile:
        total = sum(f.stat().st_size for f in target.parent.rglob("*")
                    if f.is_file())
        folder_mb = total / (1024 ** 2)

    print()
    print("=" * 64)
    print(f"  构建完成: {target}")
    print(f"  exe 本体: {size_mb:.1f} MB"
          + (f"   整个目录: {folder_mb:.1f} MB" if folder_mb else ""))
    print("=" * 64)
    print(f"  版本信息里的发行商: {PUBLISHER}")
    print(f"  产品名            : {APP_NAME}")
    print(f"  版本              : {version_string()}")

    if args.sign:
        sign_artifact(target, args.sign, args.sign_password_env)
    else:
        print()
        print("  [注意] 没有代码签名证书时，Windows 防火墙/UAC 弹窗和任务管理器")
        print("         的「发布者」仍显示「未知发行商」—— 那里读的是数字签名，")
        print("         不是版本信息。拿到 MindNext 的证书后用 --sign 证书.pfx 补签。")

    print()
    print("  使用：exe 会把 config.json 与 data/ 放在**自己所在目录**，")
    print("        整个 dist 文件夹可以直接拷到别的电脑运行。")
    print("=" * 64)
    return 0


def sign_artifact(target: Path, pfx: str, password_env: str) -> None:
    """用 signtool 给产物签名（需要 MindNext 的代码签名证书）。"""
    signtool = shutil.which("signtool")
    if not signtool:
        print()
        print("[警告] 没找到 signtool（Windows SDK 自带），跳过签名。")
        print("       装好 SDK 后手动执行：")
        print(f'       signtool sign /f "{pfx}" /fd SHA256 /tr '
              f'http://timestamp.digicert.com /td SHA256 "{target}"')
        return

    password = os.environ.get(password_env, "")
    command = [signtool, "sign", "/f", pfx, "/fd", "SHA256",
               "/tr", "http://timestamp.digicert.com", "/td", "SHA256"]
    if password:
        command += ["/p", password]
    command.append(str(target))
    print()
    print(f"[签名] signtool sign /f {pfx} ...")
    result = subprocess.run(command)
    if result.returncode == 0:
        print("[签名] 完成 —— Windows 弹窗里会显示证书上的发行商名称。")
    else:
        print(f"[签名] 失败，退出码 {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"把 {APP_NAME} 打包成独立 exe（发行商 {PUBLISHER}）")
    parser.add_argument("--onefile", action="store_true",
                        help="打成单文件 exe（启动较慢）")
    parser.add_argument("--clean", action="store_true",
                        help="构建前清理 build/ 与 dist/")
    parser.add_argument("--sign", default="", metavar="PFX",
                        help="构建后用 signtool 签名（需要 .pfx 证书路径）")
    parser.add_argument("--sign-password-env", default="MINDNEXT_CERT_PASSWORD",
                        help="存放证书密码的环境变量名")
    parser.add_argument("--print-version-file", action="store_true",
                        help="只打印版本资源内容，不构建")
    parser.add_argument("--print-spec", action="store_true",
                        help="只打印 PyInstaller spec，不构建")
    args = parser.parse_args()

    if args.print_version_file:
        print(version_file_text())
        return 0
    if args.print_spec:
        print(spec_text(args.onefile, Path("build/version_info.txt")))
        return 0
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
