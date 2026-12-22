// Adaptive code length of a symbol sequence under a logistic mixture of context models (orders 0 to 18, word contexts and a
// match model). Each symbol is coded as a sequence of binary decisions, every decision is predicted from preceding symbols only.
// usage: context_mixing FILE A SPACE FIRST   (uint8 symbols 0..A-1, symbol that separates words, position from which the code length is counted)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
typedef struct { uint16_t p; uint8_t n, c; } Slot;
typedef struct { Slot s[8]; } Line;
#define NC 14
static const int ORD[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 18};
static Line *T[NC]; static uint32_t M[NC];
static float SM[NC][12][33], W1[32][2 * NC + 3], W2[128][2 * NC + 3], MM[32];
static inline float st(float p) { return logf(p / (1 - p)); }
static inline float sq(float x) { return 1.f / (1.f + expf(-x)); }
static inline int bucket(int n) { return n == 0 ? 0 : n == 1 ? 1 : n == 2 ? 2 : n == 3 ? 3 : n < 6 ? 4 : n < 9 ? 5 : n < 16 ? 6 : n < 32 ? 7 : n < 64 ? 8 : n < 128 ? 9 : n < 255 ? 10 : 11; }
static inline uint64_t mix(uint64_t h) { h ^= h >> 31; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32; return h; }
static Line *find(int i, uint64_t h) {
  uint32_t a = (uint32_t)h & M[i]; uint16_t ck = (h >> 40) & 0xffff; uint8_t c2 = ((h >> 56) & 0xff) | 1;
  Line *l = &T[i][a], *m = &T[i][a ^ 1];
  if (l->s[0].p == ck && l->s[0].c == c2) return l;
  if (m->s[0].p == ck && m->s[0].c == c2) return m;
  if (l->s[0].c != 0 && (m->s[0].c == 0 || m->s[1].n < l->s[1].n)) l = m;
  for (int j = 0; j < 8; j++) { l->s[j].p = 32768; l->s[j].n = 0; l->s[j].c = 0; }
  l->s[0].p = ck; l->s[0].c = c2; return l;
}
int main(int argc, char **v) {
  int A = atoi(v[2]), sp = atoi(v[3]); long first = atol(v[4]);
  FILE *f = fopen(v[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f); uint8_t *x = malloc(n); if ((long)fread(x, 1, n, f) != n) return 1;
  int nb = 1; while ((1 << nb) < A) nb++; int h1 = nb > 3 ? nb - 3 : 0;
  for (int i = 0; i < NC; i++) { int b = (i < 3) ? 16 : (i == 3 ? 18 : (i == 4 ? 20 : 21)); M[i] = (1u << b) - 1; T[i] = calloc((size_t)M[i] + 1, sizeof(Line)); }
  for (int i = 0; i < NC; i++) for (int a = 0; a < 12; a++) for (int q = 0; q < 33; q++) SM[i][a][q] = sq((q - 16) * 0.5f);
  int NI = 2 * NC + 3;
  for (int i = 0; i < 32; i++) for (int j = 0; j < NI; j++) W1[i][j] = 0.08f;
  for (int i = 0; i < 128; i++) for (int j = 0; j < NI; j++) W2[i][j] = 0.08f;
  for (int i = 0; i < 32; i++) MM[i] = 0.75f;
  int HB = 22; uint32_t *mt = calloc(1u << HB, 4), *mt2 = calloc(1u << HB, 4); long mp = 0; int ml = 0;
  double tot = 0, part = 0; uint64_t wh = 0, pw = 0, hh[NC];
  for (long t = 0; t < n; t++) {
    for (int i = 0; i < 12; i++) { uint64_t h = i + 1; int k = ORD[i]; for (int j = 1; j <= k; j++) h = (h + (t >= j ? x[t - j] + 1 : 0)) * 0x100000001B3ull ^ (h >> 23); hh[i] = mix(h + 77 * i); }
    hh[12] = mix(wh * 31 + 12345); hh[13] = mix(wh * 31 + pw * 0x9E3779B97F4A7C15ull + 999);
    int node = 1, s = x[t], ln = 1, phase = 0, hi = 0, pred = ml > 0 ? x[mp] : -1; Line *l[NC];
    for (int b = nb - 1; b >= 0; b--) {
      if (b == nb - 1 || (h1 > 0 && b == 2)) {
        if (b == 2 && h1 > 0) phase = 1;
        ln = 1; for (int i = 0; i < NC; i++) l[i] = find(i, mix(hh[i] + (phase ? mix(node * 7919 + 3) : 0)));
        hi = 0; for (int i = 0; i < 12; i++) if (l[i]->s[1].n > 0) hi = i + 1;
      }
      float in[2 * NC + 3]; int qa[NC], qc[NC]; Slot *sl[NC];
      for (int i = 0; i < NC; i++) {
        Slot *z = &l[i]->s[ln]; sl[i] = z; float r = st((z->p + 0.5f) / 65536.f); if (r > 7.9f) r = 7.9f; if (r < -7.9f) r = -7.9f;
        qa[i] = bucket(z->n); qc[i] = (int)lrintf(r * 2) + 16;
        if (z->n == 0) in[2 * i] = in[2 * i + 1] = 0; else { in[2 * i] = r; in[2 * i + 1] = st(SM[i][qa[i]][qc[i]]); }
      }
      int bit = (s >> b) & 1, eb = -1, mb = 0; in[2 * NC] = 0; in[2 * NC + 1] = 0.3f; in[2 * NC + 2] = 0;
      if (pred >= 0 && ((pred | (1 << nb)) >> (b + 1)) == node) {
        eb = (pred >> b) & 1; mb = ml < 16 ? ml : (ml < 32 ? 16 + (ml - 16) / 4 : (ml < 400 ? 20 + (ml - 32) / 64 : 26));
        float r = st(MM[mb]); in[2 * NC] = eb ? r : -r; in[2 * NC + 2] = eb ? (ml > 30 ? 1.f : 0.3f) : (ml > 30 ? -1.f : -0.3f);
      }
      float *w1 = W1[hi + (eb >= 0 ? 16 : 0)], *w2 = W2[node & 127], d1 = 0, d2 = 0;
      for (int j = 0; j < NI; j++) { d1 += w1[j] * in[j]; d2 += w2[j] * in[j]; }
      float p1 = sq(d1), p2 = sq(d2), pf = sq(0.5f * (d1 + d2)); if (pf < 1.f / 65536) pf = 1.f / 65536; if (pf > 1 - 1.f / 65536) pf = 1 - 1.f / 65536;
      double c = -log(bit ? pf : 1 - pf); tot += c; if (t >= first) part += c;
      float e1 = (bit - p1) * 0.004f, e2 = (bit - p2) * 0.004f; for (int j = 0; j < NI; j++) { w1[j] += e1 * in[j]; w2[j] += e2 * in[j]; }
      for (int i = 0; i < NC; i++) {
        Slot *z = sl[i]; if (z->n > 0) { float *a = &SM[i][qa[i]][qc[i]]; *a += (bit - *a) * 0.01f; if (*a < 0.0003f) *a = 0.0003f; if (*a > 0.9997f) *a = 0.9997f; }
        float r = 1.f / (z->n + 1.6f); if (r < 0.006f) r = 0.006f; float p = z->p / 65536.f; p += (bit - p) * r; int q = (int)(p * 65536.f); if (q < 32) q = 32; if (q > 65503) q = 65503; z->p = q; if (z->n < 255) z->n++;
      }
      if (eb >= 0) { float *a = &MM[mb]; *a += ((eb == bit) - *a) * 0.005f; if (*a > 0.9998f) *a = 0.9998f; }
      node = node * 2 + bit; ln = ln * 2 + bit;
    }
    if (s == sp) { pw = wh; wh = 0; } else wh = (wh + s + 1) * 0x2F0B4C47ull + 1;
    if (ml > 0 && x[mp] == s) { ml++; mp++; if (ml > 65000) ml = 65000; } else ml = 0;
    if (t >= 12) {
      uint64_t h = 0, g = 0; for (int j = 0; j < 7; j++) h = h * 131 + x[t - j] + 1; for (int j = 0; j < 12; j++) g = g * 131 + x[t - j] + 1;
      h = mix(h) >> (64 - HB); g = mix(g) >> (64 - HB);
      if (ml == 0) { uint32_t m = mt2[g] ? mt2[g] : mt[h]; if (m) { mp = m; while (ml < 64 && mp - 1 - ml >= 0 && x[mp - 1 - ml] == x[t - ml]) ml++; } }
      mt[h] = t + 1; mt2[g] = t + 1;
    }
  }
  printf("%ld %.6f %.6f\n", n, tot / n, part / (n - first));
}
