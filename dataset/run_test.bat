@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
rem 用法示例: run_test.bat --input "D:\test\images" --output-img "D:\result\images" --output-xml "D:\result\xml"
python "%~dp0test.py" %*
endlocal
