@echo off
setlocal
set "REQUIRED_PYTHON=3.11.18"
pushd "%~dp0" || exit /b 1

if exist "env\python.exe" (
    call :check_python "%CD%\env\python.exe"
    if not errorlevel 1 (
        set "PYTHON=env\python.exe"
        set "PATH=%CD%\env;%CD%\env\Library\bin;%CD%\env\Scripts;%PATH%"
        goto :run
    )
)

call :check_python py -3.11
if not errorlevel 1 (
    set "PYTHON=py -3.11"
    goto :run
)

call :check_python python
if not errorlevel 1 (
    set "PYTHON=python"
    goto :run
)

call :check_python python3
if not errorlevel 1 (
    set "PYTHON=python3"
    goto :run
)

echo Error: Python %REQUIRED_PYTHON% is required. Create the local env or add that version to PATH. >&2
popd
exit /b 1

:run
echo Checking requirements with Python %REQUIRED_PYTHON%...
%PYTHON% -m pip --version >nul 2>&1
if errorlevel 1 (
    %PYTHON% -m ensurepip
    if errorlevel 1 goto :dependency_error
)
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 goto :dependency_error

%PYTHON% src\main.py %*
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

:dependency_error
echo Error: could not install requirements. The application was not started. >&2
popd
exit /b 1

:check_python
%* -c "import sys; sys.exit('.'.join(map(str, sys.version_info[:3])) != '%REQUIRED_PYTHON%')" >nul 2>&1
exit /b %ERRORLEVEL%
