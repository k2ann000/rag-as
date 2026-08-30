@echo off
title Microsoft Foundry Local RAG Launcher
cls

echo ===================================================
echo   Microsoft Foundry Local RAG Pipeline Launcher   
echo ===================================================
echo.

:: 1. Sanal Ortamı Aktif Et
echo [1/4] Sanal ortam (venv) aktif ediliyor...
call venv\Scripts\activate
if %errorlevel% neq 0 (
    echo [HATA] Sanal ortam bulunamadi veya aktif edilemedi!
    pause
    exit /b
)
echo.

:: 2. Gereksinimleri Kur/Guncelle
echo [2/4] Kütüphane gereksinimleri kontrol ediliyor ve kuruluyor...
pip install -r requirements.txt
echo.

:: 3. Veritabanını Güncelle (Ingest)
echo [3/4] Veritabanı güncelleniyor (Vektör embedding islemi)...
python ingest.py
echo.

:: 4. Streamlit Uygulamasını Başlat
echo [4/4] Streamlit Web kullanıcı arayüzü baslatiliyor...
streamlit run app.py

pause