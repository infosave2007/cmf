// mma84_probe.cu: which element of A, B and C a lane holds in Volta's `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`.
// Every lane is given a private value in each of its A and B registers; C comes back as sums of products of them,
// and from which products a lane's eight accumulators hold the layout is read off. Two layouts are checked against
// A x B: the one that suggests itself (a lane holds row q of A, column q of B, row q of C; q = lane % 4, plus 4 in the
// upper half), which is wrong for C, and the measured one `qwen4.cu` reads by (LAT84_ROW / LAT84_COL).
//   nvcc -arch=sm_70 -o mma84_probe mma84_probe.cu && ./mma84_probe
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
typedef unsigned int u32;

__device__ __forceinline__ void mma84(float* c, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 pack(float x, float y) {
    __half2 h = __floats2half2_rn(x, y);
    return *(u32*)&h;
}
// a[lane][4], b[lane][4] as given per lane; out[lane][8]
__global__ void probe(const float* a, const float* b, float* out) {
    const int lane = threadIdx.x & 31;
    float c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    mma84(c, pack(a[lane * 4], a[lane * 4 + 1]), pack(a[lane * 4 + 2], a[lane * 4 + 3]),
          pack(b[lane * 4], b[lane * 4 + 1]), pack(b[lane * 4 + 2], b[lane * 4 + 3]));
    for (int i = 0; i < 8; i++) out[lane * 8 + i] = c[i];
}

static float A[8][4], B[4][8], C[8][8];
int main() {
    float ha[32 * 4], hb[32 * 4], ho[32 * 8];
    float *da, *db, *dout;
    cudaMalloc(&da, sizeof ha); cudaMalloc(&db, sizeof hb); cudaMalloc(&dout, sizeof ho);
    // 1. the assumed layout against a product of small integers (exact in f16 and f32)
    srand(7);
    for (int r = 0; r < 8; r++) for (int k = 0; k < 4; k++) A[r][k] = (float)(rand() % 13 - 6);
    for (int k = 0; k < 4; k++) for (int c = 0; c < 8; c++) B[k][c] = (float)(rand() % 11 - 5);
    for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) { C[r][c] = 0; for (int k = 0; k < 4; k++) C[r][c] += A[r][k] * B[k][c]; }
    for (int lane = 0; lane < 32; lane++) {
        const int q = (lane & 3) | ((lane >> 4) << 2);
        for (int k = 0; k < 4; k++) { ha[lane * 4 + k] = A[q][k]; hb[lane * 4 + k] = B[k][q]; }
    }
    cudaMemcpy(da, ha, sizeof ha, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, sizeof hb, cudaMemcpyHostToDevice);
    probe<<<1, 32>>>(da, db, dout);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(e)); return 1; }
    cudaMemcpy(ho, dout, sizeof ho, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int lane = 0; lane < 32; lane++) {
        const int q = (lane & 3) | ((lane >> 4) << 2);
        for (int i = 0; i < 8; i++) if (ho[lane * 8 + i] != C[q][i]) bad++;
    }
    printf("assumed layout (row q of A, column q of B, row q of C): %d of 256 accumulators differ from A x B\n", bad);
    // the layout qwen4.cu reads C by (LAT84_ROW / LAT84_COL): two rows a lane, four columns each
    int bad2 = 0, seen[64] = {0};
    for (int lane = 0; lane < 32; lane++) for (int i = 0; i < 8; i++) {
        const int r = ((lane & 1) | ((lane >> 4) << 2)) + ((i & 2) ? 2 : 0), c = (lane & 2) + (i & 1) + ((i & 4) ? 4 : 0);
        if (ho[lane * 8 + i] != C[r][c]) bad2++;
        if (((lane >> 2) & 3) == 0) seen[r * 8 + c]++;
    }
    int holes = 0;
    for (int i = 0; i < 64; i++) if (seen[i] != 1) holes++;
    printf("measured layout (rows r, r + 2 at columns cb, cb + 1, cb + 4, cb + 5): %d of 256 differ; the writer lanes miss or repeat %d of 64 elements\n", bad2, holes);
    if (bad) {
        printf("lane: what its accumulators hold (r,c of A x B, or ? when no element has that value)\n");
        for (int lane = 0; lane < 32; lane++) {
            printf("%2d:", lane);
            for (int i = 0; i < 8; i++) {
                int hit = -1, n = 0;
                for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) if (C[r][c] == ho[lane * 8 + i]) { hit = r * 8 + c; n++; }
                if (n == 1) printf(" (%d,%d)", hit / 8, hit % 8); else printf(" ?%g", ho[lane * 8 + i]);
            }
            printf("\n");
        }
    }
    // 2. private values: lane L's A registers hold 2^(L%8) in slot k only when k == L%4 ... one lane at a time
    //    a lane's A slot k = 1, every lane's B slots = distinct primes: C then names which B values meet that A slot
    printf("which lanes' B slots meet lane 0's and lane 17's A slots (C = A slot x B slot sums):\n");
    for (int src = 0; src < 32; src += 17) for (int k = 0; k < 4; k++) {
        for (int i = 0; i < 32 * 4; i++) { ha[i] = 0; hb[i] = (float)(1 + i); }   // B slot of (lane, k') = 1 + lane*4 + k'
        ha[src * 4 + k] = 1;
        cudaMemcpy(da, ha, sizeof ha, cudaMemcpyHostToDevice); cudaMemcpy(db, hb, sizeof hb, cudaMemcpyHostToDevice);
        probe<<<1, 32>>>(da, db, dout); cudaDeviceSynchronize();
        cudaMemcpy(ho, dout, sizeof ho, cudaMemcpyDeviceToHost);
        printf(" A(lane %d, slot %d) = 1 ->", src, k);
        int shown = 0;
        for (int lane = 0; lane < 32 && shown < 12; lane++) for (int i = 0; i < 8; i++) if (ho[lane * 8 + i] != 0 && shown < 12) {
            const int v = (int)ho[lane * 8 + i] - 1;
            printf(" C[lane %d][%d]=B(lane %d,slot %d)", lane, i, v / 4, v % 4); shown++;
        }
        printf("\n");
    }
    return 0;
}
