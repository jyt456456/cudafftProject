#pragma once
#pragma once
#include <cuda_runtime.h>

#ifdef _WIN32
#define DLL_API extern "C" __declspec(dllexport)
#else
#define DLL_API extern "C"
#endif

DLL_API void RunFFTFullImage(
    const unsigned char* originimageData,
    const unsigned char* refimageData,
    int width, int height, int channels,
    const double* wavelengthNm, int waveLen, double refractiveIndex,
    double startWaveNm, double endWaveNm, int fftPow,
    float* outFFTMagnitudePtr);

DLL_API void RunFFTMiddleRow(
    const unsigned char* originimageData,
    const unsigned char* refimageData,
    int width, int height, int channels,
    const double* wavelengthNm,
    int waveLen, double refractiveIndex,
    double startWaveNm, double endWaveNm,
    int fftPow,
    float* outRaw,         // [디버그] 원본 Raw
    float* outRefRaw,      // [디버그] 레퍼런스 Raw
    float* outDivided,     // [디버그] 리샘플링 전 (Original Width)
    float* outResampled,   // [디버그] 리샘플링 후 (ResampleN 크기) - FFT 직전 데이터
    float* outFFTMagnitude,
    int* outResampledLen, int rowIndex);

/*
 const unsigned char* originimageData,
    const unsigned char* refimageData,
    int width, int height, int channels,
    const double* wavelength,
    int waveLen,
    double refractiveIndex,
    int fftPow,   // 16~18
    float* outRefRaw,
    float* outDivided,
    float* outFFTMagnitude,
    int* outResampledLen,
    double* outGammaMin,
    double* outGammaMax
*/

DLL_API void FreeFFTMagnitude(float** fftMagnitude, int rows);

DLL_API void FreeFFTResult(float* ptr);

DLL_API void FreeFFTFullImageMemory(float** rowPtrs);