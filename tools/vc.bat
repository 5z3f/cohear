@rem runs a command with the MSVC x64 toolchain (cl, cmake, ninja) on PATH, messages in English
@set VSLANG=1033
@call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
@%*
