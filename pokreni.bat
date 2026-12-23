@echo off
rem pokreni.bat - dvoklik na Windowsu: napravi okruzenje ako ga nema, provjeri modele i digne server.
rem Isto kao pokreni.command na Macu. Okruzenje ide preko uv ako postoji, inace preko Pythona 3.12/3.11.
setlocal EnableExtensions
cd /d "%~dp0"
set "UVOZ=import flask, numpy, cv2, torch, torchvision, pydicom, scipy, pandas, matplotlib, sklearn, tqdm"
set "VPY=.venv\Scripts\python.exe"

rem postojeci .venv koji nije na 3.11/3.12 se pravi ponovo (verzije paketa nemaju gotove pakete za 3.13)
if not exist "%VPY%" goto :bez_venva
"%VPY%" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>nul
if errorlevel 1 (
  echo == .venv nije na Pythonu 3.11 ili 3.12, pravim ga ponovo
  rmdir /s /q .venv
)
:bez_venva

where uv >nul 2>nul
if errorlevel 1 goto :sistemski

rem ------------------------------------------------------------ put preko uv
if exist "%VPY%" goto :uv_paketi
echo == pravim .venv preko uv, njegov Python 3.12
uv venv --python 3.12 --python-preference only-managed .venv || goto :greska
:uv_paketi
"%VPY%" -c "%UVOZ%" >nul 2>nul && goto :modeli
echo == instaliram pakete preko uv, prvi put traje par minuta
uv pip install --python "%VPY%" -r requirements.txt || goto :greska
goto :modeli

rem ------------------------------------------------------------ put preko sistemskog Pythona
:sistemski
if exist "%VPY%" goto :sis_paketi
call :nadji_py || goto :nema_py
echo == pravim .venv na Pythonu %PYVER%
%PYCMD% -m venv .venv || goto :greska
:sis_paketi
"%VPY%" -c "%UVOZ%" >nul 2>nul && goto :modeli
echo == instaliram pakete, prvi put traje par minuta
"%VPY%" -m pip install --upgrade pip || goto :greska
"%VPY%" -m pip install -r requirements.txt || goto :greska

:modeli
"%VPY%" -c "%UVOZ%" || (echo !! paketi se ne mogu uvesti - pogledaj greske iznad & goto :greska)
echo == provjera modela
"%VPY%" preuzmi_modele.py --sta modeli --provjeri >nul && goto :komb
echo    neki modeli nedostaju - preuzimam ih
"%VPY%" preuzmi_modele.py --sta modeli || goto :greska

:komb
"%VPY%" preuzmi_modele.py --sta kombinirani --provjeri >nul && goto :osj
echo    kombinovani model (MIX v4, ~0,2 GB) nedostaje - preuzimam ga
"%VPY%" preuzmi_modele.py --sta kombinirani || echo    !! kombinovani model nije preuzet; aplikacija radi bez njega

:osj
"%VPY%" preuzmi_modele.py --sta osjetljivi --provjeri >nul && goto :server
echo    modeli za blago osjetljivi rezim mase (~1,6 GB) nedostaju - preuzimam ih
"%VPY%" preuzmi_modele.py --sta osjetljivi || echo    !! blago osjetljivi modeli nisu preuzeti; aplikacija radi bez tog rezima

:server
set "TORCH_HOME=%CD%\.torch"
set "PYTHONDONTWRITEBYTECODE=1"
if "%PORT%"=="" set "PORT=5050"
netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul && (echo !! port %PORT% je zauzet. Pokreni na drugom:  set PORT=5051  pa ponovo pokreni.bat & goto :greska)
echo == server: http://127.0.0.1:%PORT%   Ctrl+C za kraj
rem browser se otvara tek kad server stvarno odgovara
if not "%BEZ_PREGLEDACA%"=="1" start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:%PORT%/api/health | Out-Null; Start-Process http://127.0.0.1:%PORT%; break}catch{Start-Sleep 1}}"
if "%UREDJAJ%"=="" set "UREDJAJ=auto"
"%VPY%" -B backend\api_server.py --port %PORT% --device %UREDJAJ%
goto :eof

:nadji_py
for %%V in (3.12 3.11) do (
  py -%%V -c "import sys" >nul 2>nul && (set "PYCMD=py -%%V" & set "PYVER=%%V" & exit /b 0)
)
python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>nul && (set "PYCMD=python" & set "PYVER=iz PATH-a" & exit /b 0)
exit /b 1

:nema_py
echo !! Treba Python 3.11 ili 3.12.
echo    Najlakse:   winget install astral-sh.uv     pa ponovo pokreni.bat - uv donosi svoj Python
echo    ili:        winget install Python.Python.3.12
goto :greska

:greska
echo.
echo Pokretanje nije uspjelo. Pogledaj poruke iznad.
pause
exit /b 1
