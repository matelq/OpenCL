@echo off
chcp 65001 >nul
setlocal

:: Добавляем MSYS2 в PATH
set PATH=C:\msys64\ucrt64\bin;%PATH%

:: Переходим в директорию скрипта
cd /d "%~dp0"

:: Создаём папку build если не существует
if not exist build mkdir build

echo === Компиляция ===
C:\msys64\ucrt64\bin\g++.exe -O3 -march=native -fopenmp main.cc -lOpenCL -o build\super-boring-task.exe -I C:\msys64\ucrt64\include -L C:\msys64\ucrt64\lib

if %ERRORLEVEL% neq 0 (
    echo Ошибка компиляции!
    pause
    exit /b 1
)

echo === Запуск ===
echo.
build\super-boring-task.exe
