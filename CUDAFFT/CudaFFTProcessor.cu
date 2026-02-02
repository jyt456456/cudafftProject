#pragma comment(lib, "cufft.lib")
#include <cuda_runtime.h>
#include <cufft.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cfloat>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

// ============================
// 전역 변수
// ============================
unsigned char* g_d_img = nullptr;
int g_width = 0;
int g_height = 0;
int g_channels = 0;
double* g_d_resampledWaveNum = nullptr;
int g_resampledLen = 0;

double* g_d_FFTThickness = nullptr;
int g_thicknessLen = 0;

#define M_PI 3.14159265358979323846
#define CHECK_CUDA(x) if ((x) != cudaSuccess) throw std::runtime_error(cudaGetErrorString(x));

#define DLL_API __declspec(dllexport)
#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::cerr << "CUDA error " << e << " at " << __FILE__ << ":" << __LINE__ << " - " \
                  << cudaGetErrorString(e) << std::endl; exit(1); } \
} while(0)

// ============================
// GPU Kernels
// ============================
//// 1. 정규화 및 디버그 데이터 추출 커널
//__global__ void normalizeDebugKernel(const unsigned char* o, const unsigned char* r, int w, int c,
//    float* res, float* raw, float* ref) {
//    int idx = blockIdx.x * blockDim.x + threadIdx.x;
//    if (idx >= w) return;
//    float oSum = 0, rSum = 0;
//    for (int i = 0; i < c; i++) {
//        oSum += (float)o[idx * c + i];
//        rSum += (float)r[idx * c + i];
//    }
//    raw[idx] = oSum / c;
//    ref[idx] = rSum / c;
//    // 결과 저장
//    res[idx] = (ref[idx] > 1.0f) ? (raw[idx] / ref[idx]) : 0.0f;
//}
//
//// 1. 리샘플링 커널: MATLAB의 interp1(Gamma, R_vec, Gamma_uniform)과 동일 로직
//__global__ void resampleReverseKernel(const double* wave, const float* refl, float* out,
//    int nPix, double gMin, double gMax, int resN, double nIdx) {
//
//    int i = blockIdx.x * blockDim.x + threadIdx.x;
//    if (i >= resN) return;
//
//    // MATLAB의 linspace(min(Gamma), max(Gamma), num_points_data)
//    // Gamma 축은 파장의 역수이므로 정방향으로 생성
//    //
//    double targetGamma = gMin + (double)i * (gMax - gMin) / (resN - 1);
//    double targetLambda = (2.0 * nIdx) / targetGamma;
//
//    int left = 0, right = nPix - 1;
//    bool isAsc = (wave[0] < wave[nPix - 1]);
//
//    if (isAsc) {
//        while (left <= right) {
//            int mid = (left + right) / 2;
//            if (wave[mid] < targetLambda) left = mid + 1; else right = mid - 1;
//        }
//    }
//    else {
//        while (left <= right) {
//            int mid = (left + right) / 2;
//            if (wave[mid] > targetLambda) left = mid + 1; else right = mid - 1;
//        }
//    }
//
//    if (left > 0 && left < nPix) {
//        double x1 = wave[left - 1];
//        double x2 = wave[left];
//        float y1 = refl[left - 1];
//        float y2 = refl[left];
//
//        float t = (float)((targetLambda - x1) / (x2 - x1));
//        out[i] = y1 + t * (y2 - y1);
//    }
//    else {
//        out[i] = 0.0f;
//    }
//}
//
//// 3. 합계 구하기 커널 (Reduction)
//__global__ void sumReductionKernel(const float* data, float* blockSums, int n) {
//    extern __shared__ float sdata[];
//    int tid = threadIdx.x;
//    int i = blockIdx.x * blockDim.x + threadIdx.x;
//    sdata[tid] = (i < n) ? data[i] : 0.0f;
//    __syncthreads();
//    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
//        if (tid < s) sdata[tid] += sdata[tid + s];
//        __syncthreads();
//    }
//    if (tid == 0) blockSums[blockIdx.x] = sdata[0];
//}
//
//// 2. DC 제거 및 Hanning Window 커널: MATLAB의 R_windowed = R_uniform .* window 로직
//__global__ void dcWindowKernel(float* d_resampled, cufftDoubleComplex* d_fftIn, int n, float mean) {
//    int i = blockIdx.x * blockDim.x + threadIdx.x;
//    if (i < n) {
//        // Hanning Window 계산
//        float window = 0.5f * (1.0f - cosf(2.0f * M_PI * i / (n - 1)));
//
//        // DC(평균) 제거 후 윈도우 곱하기
//        d_fftIn[i].x = (double)((d_resampled[i] - mean) * window);
//        d_fftIn[i].y = 0.0;
//    }
//}
//
//// 5. Magnitude 계산 커널
//
//__global__ void magnitudeKernel(cufftDoubleComplex* d_fftIn, float* d_mag, int n) {
//    int i = blockIdx.x * blockDim.x + threadIdx.x;
//    if (i < n) {
//        double re = d_fftIn[i].x;
//        double im = d_fftIn[i].y;
//        // MATLAB abs()와 동일하게 Magnitude 계산 후 FFT Size로 정규화
//        d_mag[i] = (float)(sqrt(re * re + im * im));
//    }
//}

// [Kernel 1] 정규화 시점에서 Reverse 수행
__global__ void normalizeReverseKernel(const unsigned char* origin, const unsigned char* ref,
	int width, int channels, float* outRefl, float scale) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	if (x < width) {
		// 원본 이미지 인덱스 (0이 높은 파장)
		int srcIdx = x * channels;
		// 저장될 인덱스 (뒤집음: 0이 낮은 파장으로 변환)
		int dstIdx = width - 1 - x;

		float o = (float)origin[srcIdx];
		float r = (float)ref[srcIdx];
		if (r < 1.0f) r = 1.0f;

		// 정규화 및 DC 제거 (-1.0f)
		// 65535.0f는 카메라 비트수에 맞춰 조정 (16비트 기준)
		float normO = o / 65535.0f;
		float normR = r / 65535.0f;

		outRefl[dstIdx] = ((normO / normR) - 1.0f) * scale;
		// outRefl[dstIdx] = (1.0f - (o / r)) * scale;
	}
}

// [Kernel 2] 리샘플링 (오름차순 wave 배열과 뒤집힌 refl 데이터 사용)
__global__ void resampleKernel(const double* d_wave, const float* d_refl, float* d_resampled,
	int validWidth, double gMin, double gMax, int resN, double n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < resN) {
		double targetGamma = gMin + (double)i * (gMax - gMin) / (resN - 1);
		double targetLambda = (2.0 * n) / targetGamma;

		// 오름차순 이진 탐색 (d_wave[0]=300, d_wave[end]=700)
		int left = 0, right = validWidth - 1;
		while (left <= right) {
			int mid = (left + right) / 2;
			if (d_wave[mid] < targetLambda) left = mid + 1;
			else right = mid - 1;
		}

		if (left > 0 && left < validWidth) {
			double w0 = d_wave[left - 1];
			double w1 = d_wave[left];
			float v0 = d_refl[left - 1];
			float v1 = d_refl[left];

			float t = (float)((targetLambda - w0) / (w1 - w0));
			d_resampled[i] = v0 + t * (v1 - v0);
		}
		else {
			if (left <= 0) d_resampled[i] = d_refl[0];
			else d_resampled[i] = d_refl[validWidth - 1];
		}
	}
}

// [Kernel 3] DC 제거 및 Windowing (mean은 Thrust로 계산하여 전달)
__global__ void dcWindowKernel(const float* resampled, cufftDoubleComplex* fftIn, int n, float mean)
{
	//int i = blockIdx.x * blockDim.x + threadIdx.x;
	//if (i < n) {
	//	float window = 0.5f * (1.0f - cosf(2.0f * 3.1415926535f * i / (n - 1)));
	//	fftIn[i].x = (double)((resampled[i] - mean) * window);
	//	fftIn[i].y = 0.0;
	//}

	int i = blockIdx.x * blockDim.x + threadIdx.x;


	// dcWindowKernel 내부
	if (i < n) {
		float filtered;
		if (i == 0) filtered = 0;
		else filtered = resampled[i] - resampled[i - 1]; // 차분 필터

		float window = 0.5f * (1.0f - cosf(2.0f * 3.1415926535f * i / (n - 1)));
		fftIn[i].x = (double)(filtered * window);
		fftIn[i].y = 0.0;
	}


}
// [Kernel 4] Magnitude 계산
__global__ void magnitudeKernel(cufftDoubleComplex* fftOut, float* mag, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) {
		double r = fftOut[i].x;
		double im = fftOut[i].y;
		mag[i] = (float)sqrt(r * r + im * im);
	}
}


// [Kernel 1] 전체 이미지 정규화 (2D)
__global__ void normalizeReverseKernelBatch(const unsigned char* origin, const unsigned char* ref,
	int width, int height, int channels, float* outRefl, float scale) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (x < width && y < height) {
		long long idx = (long long)y * width * channels + x * channels;
		long long outIdx = (long long)y * width + (width - 1 - x); // Reverse X

		float o = (float)origin[idx];
		float r = (float)ref[idx];
		if (r < 1.0f) r = 1.0f;

		outRefl[outIdx] = ((o / 65535.0f) / (r / 65535.0f) - 1.0f) * scale;
	}
}

// [Kernel 2] 리샘플링 (2D)
__global__ void resampleKernelBatch(const double* d_wave, const float* d_refl, float* d_resampled,
	int validWidth, int height, double gMin, double gMax, int resN, double n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x; // Target Resample Index
	int y = blockIdx.y * blockDim.y + threadIdx.y; // Row Index

	if (i < resN && y < height) {
		double targetGamma = gMin + (double)i * (gMax - gMin) / (resN - 1);
		double targetLambda = (2.0 * n) / targetGamma;

		const float* line_refl = d_refl + (y * validWidth);

		int left = 0, right = validWidth - 1;
		while (left <= right) {
			int mid = (left + right) / 2;
			if (d_wave[mid] < targetLambda) left = mid + 1;
			else right = mid - 1;
		}

		float result;
		if (left > 0 && left < validWidth) {
			double w0 = d_wave[left - 1];
			double w1 = d_wave[left];
			float v0 = line_refl[left - 1];
			float v1 = line_refl[left];
			float t = (float)((targetLambda - w0) / (w1 - w0));
			result = v0 + t * (v1 - v0);
		}
		else {
			result = (left <= 0) ? line_refl[0] : line_refl[validWidth - 1];
		}
		d_resampled[y * resN + i] = result;
	}
}

// [수정된 커널] 각 줄마다 독립적으로 Mean을 빼고 Window를 적용
__global__ void dcWindowKernelBatch(const float* resampled, cufftDoubleComplex* fftIn, int resN, int height) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (y < height) {
		// 1. 각 줄의 평균(Mean) 계산 (속도를 위해 커널 내에서 간단히 계산하거나 사전에 전달)
		// 여기서는 정확도를 위해 각 줄의 포인터를 잡고 루프를 돌려 Mean을 구하는 예시입니다.
		// (성능 최적화가 더 필요하다면 이 부분을 별도 Reduction 커널로 분리해야 합니다)
		float sum = 0;
		const float* row_ptr = resampled + (y * resN);
		for (int j = 0; j < resN; j++) sum += row_ptr[j];
		float mean = sum / resN;

		if (i < resN) {
			float window = 0.5f * (1.0f - cosf(2.0f * 3.1415926535f * i / (resN - 1)));
			int idx = y * resN + i;
			// 각 줄의 고유 Mean을 빼줌으로써 한 줄 처리 결과와 동일하게 만듦
			fftIn[idx].x = (double)((resampled[idx] - mean) * window);
			fftIn[idx].y = 0.0;
		}
	}
}

// [Kernel 4] Magnitude 계산 (Batch)
__global__ void magnitudeKernelBatch(cufftDoubleComplex* fftOut, float* mag, int resN, int height) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if (i < resN && y < height) {
		int idx = y * resN + i;
		double r = fftOut[idx].x;
		double im = fftOut[idx].y;
		mag[idx] = (float)sqrt(r * r + im * im);
	}
}




extern "C" DLL_API void RunFFTFullImage(
	const unsigned char* originimageData,
	const unsigned char* refimageData,
	int width, int height, int channels,
	const double* wavelengthNm, int waveLen, double refractiveIndex,
	double startWaveNm, double endWaveNm, int fftPow,
	float* outFFTMagnitudePtr)
{
	int fftN = 1 << fftPow;
	int resN = fftN / 2;
	int threads = 256;

	// 1. 파장 필터링 (한 줄 코드와 동일)
	double wMin = fmin(startWaveNm, endWaveNm);
	double wMax = fmax(startWaveNm, endWaveNm);
	int sIdx = -1, eIdx = -1;
	for (int i = 0; i < width; i++) {
		if (wavelengthNm[i] >= wMin && wavelengthNm[i] <= wMax) {
			if (sIdx == -1) sIdx = i;
			eIdx = i;
		}
	}
	if (sIdx == -1) { sIdx = 0; eIdx = width - 1; }
	int vWidth = eIdx - sIdx + 1;

	// 2. 메모리 할당
	unsigned char* d_o_full, * d_r_full;
	double* d_w;
	float* d_refl, * d_res, * d_mag;
	cufftDoubleComplex* d_fIn;

	// 원본 데이터 전체 업로드
	cudaMalloc(&d_o_full, (size_t)width * height * channels);
	cudaMalloc(&d_r_full, (size_t)width * height * channels);
	cudaMalloc(&d_w, width * sizeof(double));

	// 연산용 임시 버퍼 (한 줄 분량씩만 할당하여 "한 줄 코드"와 환경 통일)
	cudaMalloc(&d_refl, width * sizeof(float));
	cudaMalloc(&d_res, resN * sizeof(float));
	cudaMalloc(&d_fIn, fftN * sizeof(cufftDoubleComplex));
	cudaMalloc(&d_mag, resN * sizeof(float));

	cudaMemcpy(d_o_full, originimageData, (size_t)width * height * channels, cudaMemcpyHostToDevice);
	cudaMemcpy(d_r_full, refimageData, (size_t)width * height * channels, cudaMemcpyHostToDevice);
	cudaMemcpy(d_w, wavelengthNm, width * sizeof(double), cudaMemcpyHostToDevice);

	cufftHandle plan;
	cufftPlan1d(&plan, fftN, CUFFT_Z2Z, 1);

	// 3. 루프: 이미지의 각 행을 "한 줄 코드" 로직 그대로 처리
	for (int y = 0; y < height; y++) {
		// 현재 줄의 시작 포인터 계산
		const unsigned char* d_o_ptr = d_o_full + ((size_t)y * width * channels);
		const unsigned char* d_r_ptr = d_r_full + ((size_t)y * width * channels);

		// [Kernel 1과 동일한 로직] Scale 계산
		thrust::device_ptr<unsigned char> dev_ptr_r((unsigned char*)d_r_ptr);
		unsigned long long sum = thrust::reduce(dev_ptr_r, dev_ptr_r + width, 0ULL, thrust::plus<unsigned long long>());
		float refAvg = (float)sum / (float)width;
		float autoScale = refAvg / fftN;

		// [Kernel 1] 정규화 및 Reverse
		normalizeReverseKernel << <(width + threads - 1) / threads, threads >> > (
			d_o_ptr, d_r_ptr, width, channels, d_refl, autoScale);

		// [Kernel 2] 리샘플링
		double g_s = (2.0 * refractiveIndex) / wavelengthNm[sIdx];
		double g_e = (2.0 * refractiveIndex) / wavelengthNm[eIdx];
		double gMin = fmin(g_s, g_e); double gMax = fmax(g_s, g_e);
		resampleKernel << <(resN + threads - 1) / threads, threads >> > (
			d_w + sIdx, d_refl + sIdx, d_res, vWidth, gMin, gMax, resN, refractiveIndex);

		// [Kernel 3] DC 제거 및 Windowing (줄별 독립 Mean)
		thrust::device_ptr<float> dev_ptr(d_res);
		float mean = thrust::reduce(dev_ptr, dev_ptr + resN, 0.0f) / (float)resN;
		cudaMemset(d_fIn, 0, fftN * sizeof(cufftDoubleComplex));
		dcWindowKernel << <(resN + threads - 1) / threads, threads >> > (d_res, d_fIn, resN, mean);

		// [FFT & Kernel 4] Magnitude
		cufftExecZ2Z(plan, d_fIn, d_fIn, CUFFT_FORWARD);
		magnitudeKernel << <(resN + threads - 1) / threads, threads >> > (d_fIn, d_mag, resN);

		// [결과 복사] 현재 행의 결과(d_mag)를 출력 배열의 해당 위치에 복사
		cudaMemcpy(outFFTMagnitudePtr + (y * resN), d_mag, resN * sizeof(float), cudaMemcpyDeviceToHost);
	}

	// 4. 자원 해제
	cufftDestroy(plan);
	cudaFree(d_o_full); cudaFree(d_r_full); cudaFree(d_w);
	cudaFree(d_refl); cudaFree(d_res); cudaFree(d_fIn); cudaFree(d_mag);
}

extern "C" DLL_API void MakeResampleWaveLen()
{
	/*
	*/
}

extern "C" DLL_API void RunFFTMiddleRow(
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
	int* outResampledLen, int rowIndex)
{
	int fftN = 1 << fftPow;
	int resN = fftN / 2;
	int threads = 256;

	// 파장 범위 필터링
	double wMin = fmin(startWaveNm, endWaveNm);
	double wMax = fmax(startWaveNm, endWaveNm);
	int sIdx = -1, eIdx = -1;
	for (int i = 0; i < width; i++) {
		if (wavelengthNm[i] >= wMin && wavelengthNm[i] <= wMax) {
			if (sIdx == -1) sIdx = i;
			eIdx = i;
		}
	}
	if (sIdx == -1) { sIdx = 0; eIdx = width - 1; }
	int vWidth = eIdx - sIdx + 1;

	// 메모리 할당
	unsigned char* d_o, * d_r; double* d_w; float* d_refl, * d_res, * d_mag; cufftDoubleComplex* d_fIn;
	cudaMalloc(&d_o, width * channels); cudaMalloc(&d_r, width * channels);
	cudaMalloc(&d_w, width * sizeof(double)); cudaMalloc(&d_refl, width * sizeof(float));
	cudaMalloc(&d_res, resN * sizeof(float)); cudaMalloc(&d_fIn, fftN * sizeof(cufftDoubleComplex));
	cudaMalloc(&d_mag, (resN) * sizeof(float));

	// 호스트 데이터 복사 (중간 행)
	//int midLine = height / 2;
	cudaMemcpy(d_o, originimageData + (rowIndex * width * channels), width * channels, cudaMemcpyHostToDevice);
	cudaMemcpy(d_r, refimageData + (rowIndex * width * channels), width * channels, cudaMemcpyHostToDevice);
	cudaMemcpy(d_w, wavelengthNm, width * sizeof(double), cudaMemcpyHostToDevice);

	// --- [추가] 내부 Scale 계산 로직 ---
	// 1. d_r 데이터를 float로 변환하여 합계 계산 (Thrust 활용)
	// 간단하게 하기 위해 커널 대신 thrust의 기능을 활용하거나 전용 커널 작성 가능
	// 여기서는 d_r의 평균값을 구하기 위해 thrust 사용
	thrust::device_ptr<unsigned char> dev_ptr_r(d_r);
	unsigned long long sum = thrust::reduce(dev_ptr_r, dev_ptr_r + width, 0ULL, thrust::plus<unsigned long long>());

	float refAvg = (float)sum / (float)width;
	// : Average / 2^16
	float autoScale = refAvg / fftN;

	// 1. 개별 노말라이즈 및 비율 연산
	normalizeReverseKernel << <(width + threads - 1) / threads, threads >> > (d_o, d_r, width, channels, d_refl, autoScale);

	cudaMemcpy(outDivided, d_refl, width * sizeof(float), cudaMemcpyDeviceToHost);

	// 2. 리샘플링
	double g_s = (2.0 * refractiveIndex) / wavelengthNm[sIdx];
	double g_e = (2.0 * refractiveIndex) / wavelengthNm[eIdx];
	double gMin = fmin(g_s, g_e); double gMax = fmax(g_s, g_e);
	resampleKernel << <(resN + threads - 1) / threads, threads >> > (d_w + sIdx, d_refl + sIdx, d_res, vWidth, gMin, gMax, resN, refractiveIndex);

	// 3. DC 제거용 평균 계산 및 윈도잉
	thrust::device_ptr<float> dev_ptr(d_res);
	float mean = thrust::reduce(dev_ptr, dev_ptr + resN, 0.0f) / (float)resN;
	cudaMemset(d_fIn, 0, fftN * sizeof(cufftDoubleComplex));
	dcWindowKernel << <(resN + threads - 1) / threads, threads >> > (d_res, d_fIn, resN, mean);

	cudaMemcpy(outResampled, d_res, resN * sizeof(float), cudaMemcpyDeviceToHost);

	// 4. FFT 수행
	cufftHandle plan;
	cufftPlan1d(&plan, fftN, CUFFT_Z2Z, 1);
	cufftExecZ2Z(plan, d_fIn, d_fIn, CUFFT_FORWARD);

	// 5. Magnitude 계산 (누락되었던 부분)
	magnitudeKernel << <(resN + threads - 1) / threads, threads >> > (d_fIn, d_mag, resN);
	cudaMemcpy(outFFTMagnitude, d_mag, (resN) * sizeof(float), cudaMemcpyDeviceToHost);

	// 자원 해제
	cufftDestroy(plan);
	cudaFree(d_o); cudaFree(d_r); cudaFree(d_w); cudaFree(d_refl);
	cudaFree(d_res); cudaFree(d_fIn); cudaFree(d_mag);
}

extern "C" DLL_API void FreeFFTMagnitude(float** fftMagnitude, int rows)
{
	// fftMagnitude[r]는 GPU → CPU 복사된 단일 배열들을 가리킴 (delete 필요 없음)
	// 포인터 배열 자체만 delete 하면 됨

	delete[] fftMagnitude;
}

extern "C" DLL_API void FreeFFTResult(float* ptr)
{
	if (ptr)
		delete[] ptr;
}

extern "C" DLL_API void FreeFFTFullImageMemory(float** rowPtrs)
{
	if (rowPtrs == nullptr) return;

	// 첫 행 포인터가 실제 데이터 시작점 (h_magOut)
	float* h_magOut = rowPtrs[0];

	delete[] h_magOut;   // 전체 데이터 free
	delete[] rowPtrs;    // 행 포인터 free
}


