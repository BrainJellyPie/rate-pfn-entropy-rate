// Adaptive code length of a DNA sequence under a log-linear mixture of context models of orders 1 to 20 that also count the
// reverse complement. usage: context_mixing_dna FILE FIRST   (uint8 symbols, 0..3 for A, C, G, T; position from which the code length is counted)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#define NM 11
static const int K[NM] = {1, 2, 3, 4, 6, 8, 10, 11, 12, 16, 20};
int main(int argc, char **v) {
  FILE *f = fopen(v[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f); uint8_t *x = malloc(n); if ((long)fread(x, 1, n, f) != n) return 1; long first = atol(v[2]);
  uint16_t *T[NM]; uint32_t M[NM]; float al[NM];
  for (int i = 0; i < NM; i++) { int b = K[i] <= 12 ? 2 * K[i] : 24; M[i] = (1u << b) - 1; T[i] = calloc((size_t)(M[i] + 1ull) * 4, 2); al[i] = K[i] <= 10 ? 1.f : (K[i] == 11 ? 0.5f : (K[i] == 12 ? 0.25f : 0.05f)); }
  static float W[4][NM]; for (int j = 0; j < 4; j++) for (int i = 0; i < NM; i++) W[j][i] = 1.5f / NM;
  double tot = 0, part = 0;
  for (long t = 0; t < n; t++) {
    uint32_t ix[NM]; float in[NM][4]; int hi = 0;
    for (int i = 0; i < NM; i++) {
      uint64_t h = 0; int k = K[i];
      if (t < k) ix[i] = 0; else { for (int j = k; j >= 1; j--) h = h * 4 + x[t - j]; ix[i] = (k <= 12) ? (uint32_t)h : (uint32_t)((h * 0x9E3779B97F4A7C15ull) >> 40) & M[i]; }
      uint16_t *q = &T[i][4ull * ix[i]]; float N = q[0] + q[1] + q[2] + q[3] + 4 * al[i]; for (int s = 0; s < 4; s++) in[i][s] = logf((q[s] + al[i]) / N);
      if (K[i] >= 12 && N > 4 * al[i] + 0.5f) hi = i - 7;
    }
    float *w = W[hi], d[4], mx = -1e9, Z = 0;
    for (int s = 0; s < 4; s++) { d[s] = 0; for (int i = 0; i < NM; i++) d[s] += w[i] * in[i][s]; if (d[s] > mx) mx = d[s]; }
    for (int s = 0; s < 4; s++) { d[s] = expf(d[s] - mx); Z += d[s]; }
    for (int s = 0; s < 4; s++) d[s] = (d[s] / Z) * 0.9996f + 0.0001f;
    int s0 = x[t]; double c = -log(d[s0]); tot += c; if (t >= first) part += c;
    for (int i = 0; i < NM; i++) { float e = in[i][s0]; for (int s = 0; s < 4; s++) e -= d[s] * in[i][s]; w[i] += 0.0015f * e; }
    for (int i = 0; i < NM; i++) {
      int k = K[i]; if (t < k) continue;
      uint16_t *q = &T[i][4ull * ix[i]]; if (++q[s0] > 60000) for (int s = 0; s < 4; s++) q[s] /= 2;
      uint64_t h = 0; for (int j = 0; j < k; j++) h = h * 4 + (3 - x[t - j]);
      uint32_t a = (k <= 12) ? (uint32_t)h : (uint32_t)((h * 0x9E3779B97F4A7C15ull) >> 40) & M[i]; uint16_t *r = &T[i][4ull * a]; if (++r[3 - x[t - k]] > 60000) for (int s = 0; s < 4; s++) r[s] /= 2;
    }
  }
  printf("%ld %.6f %.6f\n", n, tot / n, part / (n - first));
}
