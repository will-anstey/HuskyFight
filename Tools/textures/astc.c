// ASTC LDR 2D block encoder for square blocks from 4x4 to 8x8, plus Apple's decoder for checking.
//
// macOS can only write 4x4 and 8x8 ASTC (ImageIO and AppleTextureEncoder both refuse 6x6), so this file has its
// own encoder. It searches weight grids, weight ranges, dual planes, two partitions and six endpoint modes, then
// refines the best candidates against the exact integer reconstruction. astc.py compiles and loads it.
//
// Output is raw 16-byte blocks in row order, which is what MTLTexture.replaceRegion takes.
#include <AppleTextureEncoder.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define MAXT 64

// ---------------------------------------------------------------------------------------------------------------
// Integer sequence encoding and quantisation tables

typedef struct { int levels, trits, quints, bits; } Range;
static const Range CR[17] = {{6, 1, 0, 1}, {8, 0, 0, 3}, {10, 0, 1, 1}, {12, 1, 0, 2}, {16, 0, 0, 4}, {20, 0, 1, 2},
                             {24, 1, 0, 3}, {32, 0, 0, 5}, {40, 0, 1, 3}, {48, 1, 0, 4}, {64, 0, 0, 6}, {80, 0, 1, 4},
                             {96, 1, 0, 5}, {128, 0, 0, 7}, {160, 0, 1, 5}, {192, 1, 0, 6}, {256, 0, 0, 8}};
static const Range WR[12] = {{2, 0, 0, 1}, {3, 1, 0, 0}, {4, 0, 0, 2}, {5, 0, 1, 0}, {6, 1, 0, 1}, {8, 0, 0, 3},
                             {10, 0, 1, 1}, {12, 1, 0, 2}, {16, 0, 0, 4}, {20, 0, 1, 2}, {24, 1, 0, 3}, {32, 0, 0, 5}};

static uint8_t trit_code[3][3][3][3][3], quint_code[5][5][5];
static uint8_t c_unq[17][256], c_near[17][256], c_near_msb[17][256];   // c_near_msb never crosses 128
static uint8_t w_unq[12][32], w_near[12][65], w_comp[12][32], w_step[12][32][2];

static int ise_bits(const Range *r, int n) {
  if (r->trits) return r->bits * n + (8 * n + 4) / 5;
  if (r->quints) return r->bits * n + (7 * n + 2) / 3;
  return r->bits * n;
}

static int best_color_range(int n, int bits) {
  for (int q = 16; q >= 0; q--)
    if (ise_bits(&CR[q], n) <= bits) return q;
  return -1;
}

static int unq_color(const Range *r, int v) {
  int m = v & ((1 << r->bits) - 1), D = v >> r->bits, n = r->bits;
  if (!r->trits && !r->quints) {
    int x = v << (8 - n);
    for (int s = n; s < 8; s += n) x |= x >> s;
    return x & 255;
  }
  int A = (m & 1) ? 0x1FF : 0, b = (m >> 1) & 1, c = (m >> 2) & 1, d = (m >> 3) & 1, e = (m >> 4) & 1, f = (m >> 5) & 1, B = 0, C = 0;
  if (r->trits) switch (n) {
    case 1: C = 204; break;
    case 2: C = 93; B = b << 8 | b << 4 | b << 2 | b << 1; break;
    case 3: C = 44; B = c << 8 | b << 7 | c << 3 | b << 2 | c << 1 | b; break;
    case 4: C = 22; B = d << 8 | c << 7 | b << 6 | d << 2 | c << 1 | b; break;
    case 5: C = 11; B = e << 8 | d << 7 | c << 6 | b << 5 | e << 1 | d; break;
    case 6: C = 5; B = f << 8 | e << 7 | d << 6 | c << 5 | b << 4 | f; break;
  } else switch (n) {
    case 1: C = 113; break;
    case 2: C = 54; B = b << 8 | b << 3 | b << 2; break;
    case 3: C = 26; B = c << 8 | b << 7 | c << 2 | b << 1 | c; break;
    case 4: C = 13; B = d << 8 | c << 7 | b << 6 | d << 1 | c; break;
    case 5: C = 6; B = e << 8 | d << 7 | c << 6 | b << 5 | e; break;
  }
  int T = (D * C + B) ^ A;
  return (A & 0x80) | (T >> 2);
}

static int unq_weight(const Range *r, int v) {
  int m = v & ((1 << r->bits) - 1), D = v >> r->bits, n = r->bits, T;
  if (!r->trits && !r->quints) {
    T = 0;
    for (int s = 6 - n; s > -n; s -= n) T |= s >= 0 ? v << s : v >> -s;
    T &= 63;
  } else if (n == 0) {
    static const int t3[3] = {0, 32, 63}, t5[5] = {0, 16, 32, 47, 63};
    T = r->trits ? t3[v] : t5[v];
  } else {
    int A = (m & 1) ? 0x7F : 0, b = (m >> 1) & 1, c = (m >> 2) & 1, B = 0, C = 0;
    if (r->trits) {
      if (n == 1) C = 50;
      if (n == 2) { C = 23; B = b << 6 | b << 2 | b; }
      if (n == 3) { C = 11; B = c << 6 | b << 5 | c << 1 | b; }
    } else {
      if (n == 1) C = 28;
      if (n == 2) { C = 13; B = b << 6 | b << 1; }
    }
    T = (D * C + B) ^ A;
    T = (A & 0x20) | (T >> 2);
  }
  return T > 32 ? T + 1 : T;
}

#define BIT(x, i) (((x) >> (i)) & 1)

static void init_tables(void) {
  for (int T = 255; T >= 0; T--) {
    int C, t0, t1, t2, t3, t4;
    if (((T >> 2) & 7) == 7) { C = ((T >> 5) & 7) << 2 | (T & 3); t4 = t3 = 2; }
    else {
      C = T & 31;
      if (((T >> 5) & 3) == 3) { t4 = 2; t3 = BIT(T, 7); } else { t4 = BIT(T, 7); t3 = (T >> 5) & 3; }
    }
    if ((C & 3) == 3) { t2 = 2; t1 = BIT(C, 4); t0 = BIT(C, 3) << 1 | (BIT(C, 2) & ~BIT(C, 3) & 1); }
    else if (((C >> 2) & 3) == 3) { t2 = 2; t1 = 2; t0 = C & 3; }
    else { t2 = BIT(C, 4); t1 = (C >> 2) & 3; t0 = BIT(C, 1) << 1 | (BIT(C, 0) & ~BIT(C, 1) & 1); }
    if (t0 < 3 && t1 < 3 && t2 < 3 && t3 < 3 && t4 < 3) trit_code[t4][t3][t2][t1][t0] = (uint8_t)T;
  }
  for (int Q = 127; Q >= 0; Q--) {
    int q0, q1, q2, C;
    if (((Q >> 1) & 3) == 3 && ((Q >> 5) & 3) == 0) {
      q2 = BIT(Q, 0) << 2 | (BIT(Q, 4) & ~BIT(Q, 0) & 1) << 1 | (BIT(Q, 3) & ~BIT(Q, 0) & 1);
      q1 = q0 = 4;
    } else {
      if (((Q >> 1) & 3) == 3) { q2 = 4; C = ((Q >> 3) & 3) << 3 | (~(Q >> 5) & 3) << 1 | BIT(Q, 0); }
      else { q2 = (Q >> 5) & 3; C = Q & 31; }
      if ((C & 7) == 5) { q1 = 4; q0 = (C >> 3) & 3; } else { q1 = (C >> 3) & 3; q0 = C & 7; }
    }
    if (q0 < 5 && q1 < 5 && q2 < 5) quint_code[q2][q1][q0] = (uint8_t)Q;
  }
  for (int q = 0; q < 17; q++) {
    for (int v = 0; v < CR[q].levels; v++) c_unq[q][v] = (uint8_t)unq_color(&CR[q], v);
    for (int t = 0; t < 256; t++) {
      int best = 0, bd = 999, bm = 0, bmd = 999;
      for (int v = 0; v < CR[q].levels; v++) {
        int d = abs(c_unq[q][v] - t);
        if (d < bd) { bd = d; best = v; }
        if (((c_unq[q][v] ^ t) & 128) == 0 && d < bmd) { bmd = d; bm = v; }
      }
      c_near[q][t] = (uint8_t)best;
      c_near_msb[q][t] = (uint8_t)bm;
    }
  }
  for (int q = 0; q < 12; q++) {
    int L = WR[q].levels;
    for (int v = 0; v < L; v++) w_unq[q][v] = (uint8_t)unq_weight(&WR[q], v);
    for (int t = 0; t <= 64; t++) {
      int best = 0, bd = 999;
      for (int v = 0; v < L; v++) { int d = abs(w_unq[q][v] - t); if (d < bd) { bd = d; best = v; } }
      w_near[q][t] = (uint8_t)best;
    }
    for (int v = 0; v < L; v++) {
      w_comp[q][v] = w_near[q][64 - w_unq[q][v]];
      int lo = -1, hi = 999, li = v, ui = v;
      for (int u = 0; u < L; u++) {
        int a = w_unq[q][u];
        if (a < w_unq[q][v] && a > lo) { lo = a; li = u; }
        if (a > w_unq[q][v] && a < hi) { hi = a; ui = u; }
      }
      w_step[q][v][0] = (uint8_t)li;
      w_step[q][v][1] = (uint8_t)ui;
    }
  }
}

static inline void put(uint8_t *b, int *pos, unsigned v, int n) {
  for (int i = 0; i < n; i++, (*pos)++)
    if ((v >> i) & 1) b[*pos >> 3] |= (uint8_t)(1 << (*pos & 7));
}

static void ise_write(uint8_t *out, int pos, const uint8_t *v, int n, const Range *r) {
  int mask = (1 << r->bits) - 1;
  if (r->trits) {
    static const int chunk[5] = {2, 2, 1, 2, 1};
    for (int i = 0; i < n; i += 5) {
      int t[5] = {0}, k = n - i < 5 ? n - i : 5;
      for (int j = 0; j < k; j++) t[j] = v[i + j] >> r->bits;
      unsigned T = trit_code[t[4]][t[3]][t[2]][t[1]][t[0]];
      for (int j = 0; j < k; j++) { put(out, &pos, v[i + j] & mask, r->bits); put(out, &pos, T, chunk[j]); T >>= chunk[j]; }
    }
  } else if (r->quints) {
    static const int chunk[3] = {3, 2, 2};
    for (int i = 0; i < n; i += 3) {
      int t[3] = {0}, k = n - i < 3 ? n - i : 3;
      for (int j = 0; j < k; j++) t[j] = v[i + j] >> r->bits;
      unsigned Q = quint_code[t[2]][t[1]][t[0]];
      for (int j = 0; j < k; j++) { put(out, &pos, v[i + j] & mask, r->bits); put(out, &pos, Q, chunk[j]); Q >>= chunk[j]; }
    }
  } else for (int i = 0; i < n; i++) put(out, &pos, v[i], r->bits);
}

// ---------------------------------------------------------------------------------------------------------------
// Block modes, weight grids and partitions for one block size

typedef struct {
  int w, h, n;
  uint8_t idx[MAXT][4], wt[MAXT][4];          // texel -> grid points and their share in 1/16
  uint8_t cnt[MAXT], tx[MAXT][MAXT], tw[MAXT][MAXT];   // grid point -> texels
  float inv[MAXT][MAXT];
} Grid;
typedef struct { int mode, grid, q, dual, bits; } Mode;
typedef struct {
  int n, ngrid, nmode;
  Grid *grid;
  Mode mode[1024];
  uint64_t part[1024];   // bit i set: texel i belongs to subset 1
} Tables;

static int decode_mode(int m, int *gw, int *gh, int *dual, int *q) {
  int r = (m >> 4) & 1, H = (m >> 9) & 1, D = (m >> 10) & 1, A = (m >> 5) & 3, W, Y;
  if (m & 3) {
    r |= (m & 3) << 1;
    int B = (m >> 7) & 3;
    switch ((m >> 2) & 3) {
      case 0: W = B + 4; Y = A + 2; break;
      case 1: W = B + 8; Y = A + 2; break;
      case 2: W = A + 2; Y = B + 8; break;
      default: if (B & 2) { W = (B & 1) + 2; Y = A + 2; } else { W = A + 2; Y = (B & 1) + 6; }
    }
  } else {
    if (((m >> 2) & 3) == 0) return 0;
    r |= ((m >> 2) & 3) << 1;
    int B = (m >> 9) & 3;
    switch ((m >> 7) & 3) {
      case 0: W = 12; Y = A + 2; break;
      case 1: W = A + 2; Y = 12; break;
      case 2: W = A + 6; Y = B + 6; D = 0; H = 0; break;
      default: if (A == 0) { W = 6; Y = 10; } else if (A == 1) { W = 10; Y = 6; } else return 0;
    }
  }
  if (r < 2) return 0;
  *gw = W; *gh = Y; *dual = D; *q = r - 2 + 6 * H;
  return 1;
}

static uint32_t hash52(uint32_t p) {
  p ^= p >> 15; p *= 0xEEDE0891u; p ^= p >> 5; p += p << 16; p ^= p >> 7; p ^= p >> 3; p ^= p << 6; p ^= p >> 17;
  return p;
}

static int select_partition2(int seed, int x, int y, int small) {
  if (small) { x <<= 1; y <<= 1; }
  seed += 1024;
  uint32_t r = hash52((uint32_t)seed);
  int s1 = r & 15, s2 = (r >> 4) & 15, s3 = (r >> 8) & 15, s4 = (r >> 12) & 15, sh1, sh2;
  s1 *= s1; s2 *= s2; s3 *= s3; s4 *= s4;
  if (seed & 1) { sh1 = (seed & 2) ? 4 : 5; sh2 = 5; } else { sh1 = 5; sh2 = (seed & 2) ? 4 : 5; }
  s1 >>= sh1; s2 >>= sh2; s3 >>= sh1; s4 >>= sh2;
  int a = (s1 * x + s2 * y + (int)(r >> 14)) & 63, b = (s3 * x + s4 * y + (int)(r >> 10)) & 63;
  return a >= b ? 0 : 1;
}

static void make_grid(Grid *g, int b, int w, int h) {
  g->w = w; g->h = h; g->n = w * h;
  int N = b * b, n = g->n, D = (1024 + b / 2) / (b - 1);
  double (*A)[MAXT] = calloc(MAXT, sizeof *A), (*M)[2 * MAXT] = calloc(MAXT, sizeof *M);
  for (int t = 0; t < b; t++)
    for (int s = 0; s < b; s++) {
      int i = t * b + s, gs = (D * s * (w - 1) + 32) >> 6, gt = (D * t * (h - 1) + 32) >> 6;
      int js = gs >> 4, fs = gs & 15, jt = gt >> 4, ft = gt & 15, v0 = js + jt * w;
      int w11 = (fs * ft + 8) >> 4, w10 = ft - w11, w01 = fs - w11, w00 = 16 - fs - ft + w11;
      int id[4] = {v0, v0 + 1, v0 + w, v0 + w + 1}, wt[4] = {w00, w01, w10, w11};
      for (int k = 0; k < 4; k++) {
        if (!wt[k]) id[k] = 0;
        g->idx[i][k] = (uint8_t)id[k];
        g->wt[i][k] = (uint8_t)wt[k];
        if (!wt[k]) continue;
        A[i][id[k]] += wt[k] / 16.0;
        int j = id[k], c = g->cnt[j]++;
        g->tx[j][c] = (uint8_t)i;
        g->tw[j][c] = (uint8_t)wt[k];
      }
    }
  for (int r = 0; r < n; r++) {   // least-squares inverse of the infill: (A'A + eps) \ A'
    for (int c = 0; c < n; c++) {
      double s = r == c ? 1e-3 : 0;
      for (int i = 0; i < N; i++) s += A[i][r] * A[i][c];
      M[r][c] = s;
    }
    for (int i = 0; i < N; i++) M[r][n + i] = A[i][r];
  }
  for (int p = 0; p < n; p++) {
    double d = 1 / M[p][p];
    for (int c = p; c < n + N; c++) M[p][c] *= d;
    for (int r = 0; r < n; r++) if (r != p && M[r][p] != 0) {
      double f = M[r][p];
      for (int c = p; c < n + N; c++) M[r][c] -= f * M[p][c];
    }
  }
  for (int r = 0; r < n; r++) for (int i = 0; i < N; i++) g->inv[r][i] = (float)M[r][n + i];
  free(A);
  free(M);
}

static Tables *tables[9];
static pthread_mutex_t table_lock = PTHREAD_MUTEX_INITIALIZER;

static Tables *get_tables(int b) {
  pthread_mutex_lock(&table_lock);
  static int ready;
  if (!ready) { init_tables(); ready = 1; }
  if (!tables[b]) {
    Tables *t = calloc(1, sizeof *t);
    t->n = b * b;
    t->grid = calloc(64, sizeof(Grid));
    int id[13][13];
    static uint8_t seen[64][12][2];
    memset(id, -1, sizeof id);
    memset(seen, 0, sizeof seen);
    for (int m = 0; m < 2048; m++) {
      int w, h, d, q;
      if (!decode_mode(m, &w, &h, &d, &q) || w > b || h > b) continue;
      int cnt = w * h * (d + 1);
      if (cnt > 64) continue;
      int bits = ise_bits(&WR[q], cnt);
      if (bits < 24 || bits > 96) continue;
      if (id[w][h] < 0) { id[w][h] = t->ngrid; make_grid(&t->grid[t->ngrid++], b, w, h); }
      int g = id[w][h];
      if (seen[g][q][d]) continue;
      seen[g][q][d] = 1;
      t->mode[t->nmode++] = (Mode){m, g, q, d, bits};
    }
    for (int s = 0; s < 1024; s++)
      for (int y = 0; y < b; y++) for (int x = 0; x < b; x++)
        if (select_partition2(s, x, y, b * b < 31)) t->part[s] |= 1ull << (y * b + x);
    tables[b] = t;
  }
  pthread_mutex_unlock(&table_lock);
  return tables[b];
}

// ---------------------------------------------------------------------------------------------------------------
// Block encoding

typedef struct { int n, alpha, gray; float c[4][MAXT], cw[4]; } Block;

typedef struct {
  float err;
  int mode, grid, q, dual, ccs, parts, seed, cem, cq, nc;
  uint8_t w[2][MAXT];
  uint8_t ci[16];
} Cand;

enum { CEM_L = 0, CEM_RGBS = 6, CEM_RGB = 8, CEM_RGBO = 9, CEM_RGBA = 12, CEM_RGBAO = 13 };
static inline int cem_ints(int cem) { return cem == CEM_L ? 2 : cem == CEM_RGBS ? 4 : cem >= CEM_RGBA ? 8 : 6; }
static inline float clamp255(float v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
static inline int ri(float v) { return (int)floorf(v + 0.5f); }
static inline int cl(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

static inline void bit_transfer(int *a, int *b) { *b >>= 1; *b |= *a & 0x80; *a >>= 1; *a &= 0x3F; if (*a & 0x20) *a -= 0x40; }

// The decoder's rules, from unquantised integers to two 8-bit endpoints.
static void decode_ep(int cem, const int *v, int e0[4], int e1[4]) {
  if (cem == CEM_L) { for (int k = 0; k < 3; k++) { e0[k] = v[0]; e1[k] = v[1]; } e0[3] = e1[3] = 255; return; }
  if (cem == CEM_RGBS) { for (int k = 0; k < 3; k++) { e0[k] = v[k] * v[3] >> 8; e1[k] = v[k]; } e0[3] = e1[3] = 255; return; }
  int a[4], b[4], na = cem >= CEM_RGBA ? 4 : 3;
  a[3] = b[3] = 255;
  if (cem == CEM_RGB || cem == CEM_RGBA) {
    for (int k = 0; k < na; k++) { a[k] = v[2 * k]; b[k] = v[2 * k + 1]; }
    if (b[0] + b[1] + b[2] >= a[0] + a[1] + a[2]) { memcpy(e0, a, 16); memcpy(e1, b, 16); }
    else {
      e0[0] = (b[0] + b[2]) >> 1; e0[1] = (b[1] + b[2]) >> 1; e0[2] = b[2]; e0[3] = b[3];
      e1[0] = (a[0] + a[2]) >> 1; e1[1] = (a[1] + a[2]) >> 1; e1[2] = a[2]; e1[3] = a[3];
    }
    return;
  }
  int d[4] = {0, 0, 0, 0};
  for (int k = 0; k < na; k++) { a[k] = v[2 * k]; d[k] = v[2 * k + 1]; bit_transfer(&d[k], &a[k]); }
  for (int k = 0; k < 4; k++) b[k] = k < na ? a[k] + d[k] : 255;
  if (d[0] + d[1] + d[2] >= 0) { for (int k = 0; k < 4; k++) { e0[k] = cl(a[k]); e1[k] = cl(b[k]); } }
  else {
    e0[0] = cl((b[0] + b[2]) >> 1); e0[1] = cl((b[1] + b[2]) >> 1); e0[2] = cl(b[2]); e0[3] = cl(b[3]);
    e1[0] = cl((a[0] + a[2]) >> 1); e1[1] = cl((a[1] + a[2]) >> 1); e1[2] = cl(a[2]); e1[3] = cl(a[3]);
  }
}

typedef struct { double a, b, d, x[4], y[4], cc[4]; int n; } Stats;

static void solve_ep(const Stats *s, int chans, float e0[4], float e1[4]) {
  double det = s->a * s->d - s->b * s->b;
  for (int k = 0; k < 4; k++) e0[k] = e1[k] = 255;
  for (int k = 0; k < chans; k++) {
    if (det < 1e-6) e0[k] = e1[k] = clamp255((float)((s->x[k] + s->y[k]) / (s->n ? s->n : 1)));
    else {
      e0[k] = clamp255((float)((s->d * s->x[k] - s->b * s->y[k]) / det));
      e1[k] = clamp255((float)((s->a * s->y[k] - s->b * s->x[k]) / det));
    }
  }
}

// Quantises one endpoint pair for one endpoint mode and returns the exact error. st differs per channel for dual planes.
static float encode_ep(const Block *b, const Stats *const st[4], int cem, int cq, const float f0[4], const float f1[4], uint8_t out[8], int d0[4], int d1[4]) {
  int chans = b->alpha ? 4 : 3, nc = cem_ints(cem), variants = cem == CEM_L || cem == CEM_RGBS ? 1 : 2;
  float best = 1e30f;
  for (int var = 0; var < variants; var++) {
    int raw[8] = {0}, v[8], ok = 1, offs = cem == CEM_RGBO || cem == CEM_RGBAO;
    if (cem == CEM_L) { raw[0] = ri((f0[0] + f0[1] + f0[2]) / 3); raw[1] = ri((f1[0] + f1[1] + f1[2]) / 3); }
    else if (cem == CEM_RGBS) {
      float num = 0, den = 1e-6f;
      for (int k = 0; k < 3; k++) { num += b->cw[k] * f0[k] * f1[k]; den += b->cw[k] * f1[k] * f1[k]; raw[k] = ri(f1[k]); }
      raw[3] = cl(ri(num / den * 256));
    } else {
      float p[4], q[4];
      memcpy(p, f0, 16); memcpy(q, f1, 16);
      if (var)   // blue contraction: more precision for colours close to grey
        for (int k = 0; k < 2; k++) { p[k] = 2 * f0[k] - f0[2]; q[k] = 2 * f1[k] - f1[2]; if (p[k] < 0 || p[k] > 255 || q[k] < 0 || q[k] > 255) ok = 0; }
      for (int k = 0; k < nc / 2 && ok; k++) {
        if (!offs) { raw[2 * k + var] = ri(p[k]); raw[2 * k + 1 - var] = ri(q[k]); }
        else {
          int base = ri(var ? q[k] : p[k]), off = ri(var ? p[k] : q[k]) - base;
          if (off < -32 || off > 31) ok = 0;
          raw[2 * k] = (base << 1) & 255;
          raw[2 * k + 1] = (base & 128) | ((off & 63) << 1);
        }
      }
    }
    if (!ok) continue;
    for (int i = 0; i < nc; i++) { raw[i] = offs && (i & 1) ? c_near_msb[cq][raw[i]] : c_near[cq][cl(raw[i])]; v[i] = c_unq[cq][raw[i]]; }
    int e0[4], e1[4];
    decode_ep(cem, v, e0, e1);
    double e = 0;
    for (int k = 0; k < chans; k++) {
      const Stats *s = st[k];
      e += b->cw[k] * (s->a * e0[k] * e0[k] + s->d * e1[k] * e1[k] + 2 * s->b * e0[k] * e1[k] - 2 * e0[k] * s->x[k] - 2 * e1[k] * s->y[k] + s->cc[k]);
    }
    if (e < best) {
      best = (float)(e < 0 ? 0 : e);
      for (int i = 0; i < nc; i++) out[i] = (uint8_t)raw[i];
      memcpy(d0, e0, 16); memcpy(d1, e1, 16);
    }
  }
  return best;
}

static void infill(const Grid *g, int N, int q, const uint8_t *w, float *out) {
  int u[MAXT];
  for (int i = 0; i < g->n; i++) u[i] = w_unq[q][w[i]];
  for (int i = 0; i < N; i++) {
    int s = 8;
    for (int k = 0; k < 4; k++) s += u[g->idx[i][k]] * g->wt[i][k];
    out[i] = (float)(s >> 4) * (1.0f / 64);
  }
}

static void stats(const Block *b, const float *w, uint64_t mask, int chans, Stats *s) {
  memset(s, 0, sizeof *s);
  for (int i = 0; i < b->n; i++) {
    if (!((mask >> i) & 1)) continue;
    double t = w[i], u = 1 - t;
    s->a += u * u; s->b += u * t; s->d += t * t; s->n++;
    for (int k = 0; k < chans; k++) { double c = b->c[k][i]; s->x[k] += u * c; s->y[k] += t * c; s->cc[k] += c * c; }
  }
}

static void flip(Stats *s, int chans) {
  double t = s->a; s->a = s->d; s->d = t;
  for (int k = 0; k < chans; k++) { t = s->x[k]; s->x[k] = s->y[k]; s->y[k] = t; }
}

// Principal axis of a subset. Returns the mean, a unit axis (in channel-weighted space) and the residual off the axis.
static float principal(const Block *b, uint64_t mask, int chans, const int *use, float mean[4], float axis[4]) {
  double m[4] = {0}, C[4][4] = {{0}}, v[4] = {0}, tr = 0, lam = 0, s = 0;
  int n = 0, big = 0;
  float sw[4];
  for (int k = 0; k < 4; k++) sw[k] = k < chans && use[k] ? sqrtf(b->cw[k]) : 0;
  for (int i = 0; i < b->n; i++) if ((mask >> i) & 1) { n++; for (int k = 0; k < chans; k++) m[k] += b->c[k][i]; }
  for (int k = 0; k < 4; k++) mean[k] = n && k < chans ? (float)(m[k] / n) : 255;
  for (int i = 0; i < b->n; i++) if ((mask >> i) & 1) {
    float d[4];
    for (int k = 0; k < chans; k++) d[k] = (b->c[k][i] - mean[k]) * sw[k];
    for (int r = 0; r < chans; r++) for (int c = r; c < chans; c++) C[r][c] += d[r] * d[c];
  }
  for (int r = 0; r < 4; r++) for (int c = 0; c < r; c++) C[r][c] = C[c][r];
  for (int k = 0; k < chans; k++) { tr += C[k][k]; if (C[k][k] > C[big][big]) big = k; }
  for (int k = 0; k < chans; k++) v[k] = C[k][big];
  for (int it = 0; it < 8; it++) {
    double u[4] = {0}, l = 0;
    for (int r = 0; r < chans; r++) for (int c = 0; c < chans; c++) u[r] += C[r][c] * v[c];
    for (int r = 0; r < chans; r++) l += u[r] * u[r];
    l = sqrt(l);
    if (l < 1e-9) { for (int r = 0; r < chans; r++) v[r] = 0; v[big] = 1; lam = C[big][big]; break; }
    for (int r = 0; r < chans; r++) v[r] = u[r] / l;
    lam = l;
  }
  // The length of C*v is only the eigenvalue once v is a unit vector, so finish with a Rayleigh quotient.
  { double q = 0; for (int r = 0; r < chans; r++) for (int c = 0; c < chans; c++) q += v[r] * C[r][c] * v[c]; lam = q; }
  for (int k = 0; k < chans && k < 3; k++) s += v[k];
  for (int k = 0; k < 4; k++) axis[k] = (float)(s < 0 ? -v[k] : v[k]);   // weights rise with brightness, as the endpoint order needs
  return (float)(tr - lam > 0 ? tr - lam : 0);
}

// Position of every texel of a subset along an axis, scaled to 0...1. Returns the length of the segment.
static float project(const Block *b, uint64_t mask, int chans, const int *use, const float mean[4], const float axis[4], float *t) {
  float sw[4], lo = 1e30f, hi = -1e30f;
  for (int k = 0; k < 4; k++) sw[k] = k < chans && use[k] ? sqrtf(b->cw[k]) : 0;
  for (int i = 0; i < b->n; i++) if ((mask >> i) & 1) {
    float s = 0;
    for (int k = 0; k < chans; k++) s += (b->c[k][i] - mean[k]) * sw[k] * axis[k];
    t[i] = s;
    if (s < lo) lo = s;
    if (s > hi) hi = s;
  }
  float len = hi - lo, inv = len > 1e-4f ? 1 / len : 0;
  for (int i = 0; i < b->n; i++) if ((mask >> i) & 1) t[i] = (t[i] - lo) * inv;
  return len > 0 ? len : 0;
}

static float to_grid(const Grid *g, int N, const float *t, float *gw) {
  for (int r = 0; r < g->n; r++) {
    float s = 0;
    for (int i = 0; i < N; i++) s += g->inv[r][i] * t[i];
    gw[r] = s < 0 ? 0 : s > 1 ? 1 : s;
  }
  float e = 0;
  for (int i = 0; i < N; i++) {
    float s = 0;
    for (int k = 0; k < 4; k++) s += gw[g->idx[i][k]] * g->wt[i][k];
    s = s * (1.0f / 16) - t[i];
    e += s * s;
  }
  return e;
}

typedef struct { const Tables *T; const Block *b; Cand best; } Ctx;
static inline uint64_t all_mask(const Block *b) { return b->n == 64 ? ~0ull : (1ull << b->n) - 1; }

// Given quantised weights, finds the best endpoints. Fills c->err, cem, cq, ci. Reconstructed endpoints go to ep.
static void fit_endpoints(Ctx *x, Cand *c, int bits_left, int ep[2][2][4]) {
  const Block *b = x->b;
  const Grid *g = &x->T->grid[c->grid];
  int chans = b->alpha ? 4 : 3;
  float w[2][MAXT];
  infill(g, b->n, c->q, c->w[0], w[0]);
  if (c->dual) infill(g, b->n, c->q, c->w[1], w[1]);
  uint64_t m1 = c->parts == 2 ? x->T->part[c->seed] : 0;
  Stats s[2][2];
  float f[2][2][4];
  for (int p = 0; p < c->parts; p++) {
    uint64_t mask = p ? m1 : all_mask(b) & ~m1;
    stats(b, w[0], mask, chans, &s[p][0]);
    solve_ep(&s[p][0], chans, f[p][0], f[p][1]);
    if (c->dual) {
      float g0[4], g1[4];
      stats(b, w[1], mask, chans, &s[p][1]);
      solve_ep(&s[p][1], chans, g0, g1);
      f[p][0][c->ccs] = g0[c->ccs]; f[p][1][c->ccs] = g1[c->ccs];
    }
  }
  if (c->parts == 1 && f[0][0][0] + f[0][0][1] + f[0][0][2] > f[0][1][0] + f[0][1][1] + f[0][1][2]) {   // the second endpoint has to be the brighter one
    for (int pl = 0; pl <= c->dual; pl++) { flip(&s[0][pl], chans); for (int i = 0; i < g->n; i++) c->w[pl][i] = w_comp[c->q][c->w[pl][i]]; }
    for (int k = 0; k < 4; k++) { float t = f[0][0][k]; f[0][0][k] = f[0][1][k]; f[0][1][k] = t; }
  }
  int cems[4], nc = 0;
  if (b->alpha) { cems[nc++] = CEM_RGBA; cems[nc++] = CEM_RGBAO; }
  else {
    if (b->gray) cems[nc++] = CEM_L;
    cems[nc++] = CEM_RGB; cems[nc++] = CEM_RGBO;
    if (!c->dual) cems[nc++] = CEM_RGBS;
  }
  c->err = 1e30f;
  for (int i = 0; i < nc; i++) {
    int per = cem_ints(cems[i]), ints = per * c->parts, cq = best_color_range(ints, bits_left), d[2][2][4];
    if (cq < 0) continue;
    float e = 0;
    uint8_t ci[16];
    for (int p = 0; p < c->parts; p++) {
      const Stats *st[4];
      for (int k = 0; k < 4; k++) st[k] = &s[p][c->dual && k == c->ccs];
      e += encode_ep(b, st, cems[i], cq, f[p][0], f[p][1], ci + p * per, d[p][0], d[p][1]);
    }
    if (e < c->err) { c->err = e; c->cem = cems[i]; c->cq = cq; c->nc = ints; memcpy(c->ci, ci, ints); memcpy(ep, d, sizeof d); }
  }
}

// Moves single grid weights up or down while that lowers the error, with fixed endpoints.
static void polish_weights(Ctx *x, Cand *c, int ep[2][2][4]) {
  const Block *b = x->b;
  const Grid *g = &x->T->grid[c->grid];
  int chans = b->alpha ? 4 : 3, N = b->n;
  uint64_t m1 = c->parts == 2 ? x->T->part[c->seed] : 0;
  for (int pl = 0; pl <= c->dual; pl++) {
    int sum[MAXT];
    float base[MAXT][4] = {{0}}, dir[MAXT][4] = {{0}};
    for (int i = 0; i < N; i++) {
      int p = (m1 >> i) & 1, s = 8;
      for (int k = 0; k < 4; k++) s += w_unq[c->q][c->w[pl][g->idx[i][k]]] * g->wt[i][k];
      sum[i] = s;
      for (int k = 0; k < chans; k++) {
        float sw = !c->dual || (k == c->ccs) == pl ? sqrtf(b->cw[k]) : 0;
        base[i][k] = (ep[p][0][k] - b->c[k][i]) * sw;
        dir[i][k] = (ep[p][1][k] - ep[p][0][k]) * sw * (1.0f / 64);
      }
    }
    for (int pass = 0; pass < 2; pass++) {
      int moved = 0;
      for (int j = 0; j < g->n; j++)
        for (int up = 0; up < 2; up++)
          for (;;) {
            int cur = c->w[pl][j], nw = w_step[c->q][cur][up], dw = w_unq[c->q][nw] - w_unq[c->q][cur];
            if (nw == cur) break;
            float de = 0;
            for (int e = 0; e < g->cnt[j]; e++) {
              int i = g->tx[j][e];
              float o = (float)(sum[i] >> 4), n = (float)((sum[i] + dw * g->tw[j][e]) >> 4);
              for (int k = 0; k < 4; k++) { float a = base[i][k] + dir[i][k] * n, q = base[i][k] + dir[i][k] * o; de += a * a - q * q; }
            }
            if (de > -1e-2f) break;
            for (int e = 0; e < g->cnt[j]; e++) sum[g->tx[j][e]] += dw * g->tw[j][e];
            c->w[pl][j] = (uint8_t)nw;
            moved = 1;
          }
      if (!moved) break;
    }
  }
}

// Ideal texel weights for fixed endpoints.
static void reproject(Ctx *x, const Cand *c, int ep[2][2][4], float t[2][MAXT]) {
  const Block *b = x->b;
  int chans = b->alpha ? 4 : 3;
  uint64_t m1 = c->parts == 2 ? x->T->part[c->seed] : 0;
  for (int pl = 0; pl <= c->dual; pl++)
    for (int p = 0; p < c->parts; p++) {
      float d[4], l = 0;
      for (int k = 0; k < chans; k++) {
        d[k] = !c->dual || (k == c->ccs) == pl ? (float)(ep[p][1][k] - ep[p][0][k]) : 0;
        l += d[k] * d[k] * b->cw[k];
      }
      float inv = l > 1e-3f ? 1 / l : 0;
      for (int i = 0; i < b->n; i++) if ((int)((m1 >> i) & 1) == p) {
        float s = 0;
        for (int k = 0; k < chans; k++) s += (b->c[k][i] - ep[p][0][k]) * d[k] * b->cw[k];
        s *= inv;
        t[pl][i] = s < 0 ? 0 : s > 1 ? 1 : s;
      }
    }
}

static void quantise(const Grid *g, int q, const float *gw, uint8_t *w) {
  for (int i = 0; i < g->n; i++) w[i] = w_near[q][(int)(gw[i] * 64 + 0.5f)];
}

typedef struct { float est; int m; } Rank;
static int rank_cmp(const void *a, const void *b) { float d = ((const Rank *)a)->est - ((const Rank *)b)->est; return d < 0 ? -1 : d > 0; }

// Tries the most promising weight modes for one choice of partition and plane split.
static void search(Ctx *x, int parts, int seed, int dual, int ccs, float t[2][MAXT], const float len[2], float residual, int keep, int refine) {
  const Tables *T = x->T;
  const Block *b = x->b;
  float gw[2][64][MAXT], dec[2][64], cwsum = 0;
  uint8_t have[64] = {0};
  Rank r[1024];
  int nr = 0, ntop = 0, chans = b->alpha ? 4 : 3, head = (parts == 2 ? 29 : 17) + (dual ? 2 : 0);
  int least = (b->alpha ? 8 : b->gray ? 2 : dual ? 6 : 4) * parts, usual = (b->alpha ? 8 : b->gray ? 2 : 6) * parts;
  for (int k = 0; k < chans; k++) cwsum += b->cw[k];
  for (int m = 0; m < T->nmode; m++) {
    const Mode *md = &T->mode[m];
    int left = 128 - head - md->bits;
    if (md->dual != dual || best_color_range(least, left) < 0) continue;
    if (!have[md->grid]) {
      have[md->grid] = 1;
      for (int p = 0; p <= dual; p++) dec[p][md->grid] = to_grid(&T->grid[md->grid], b->n, t[p], gw[p][md->grid]);
    }
    int cq = best_color_range(usual, left);
    float lv = WR[md->q].levels - 1.0f, step = 255.0f / (cq < 0 ? 5 : CR[cq].levels - 1), est = residual + step * step * 0.045f * cwsum * b->n;
    for (int p = 0; p <= dual; p++) est += len[p] * len[p] * (dec[p][md->grid] + 0.07f / (lv * lv) * b->n);
    r[nr++] = (Rank){est, m};
  }
  qsort(r, nr, sizeof *r, rank_cmp);
  if (nr > keep) nr = keep;
  Cand top[4];
  for (int i = 0; i < nr; i++) {
    const Mode *md = &T->mode[r[i].m];
    const Grid *g = &T->grid[md->grid];
    Cand c = {.err = 1e30f, .mode = md->mode, .grid = md->grid, .q = md->q, .dual = dual, .ccs = ccs, .parts = parts, .seed = seed};
    int ep[2][2][4];
    for (int p = 0; p <= dual; p++) quantise(g, md->q, gw[p][md->grid], c.w[p]);
    fit_endpoints(x, &c, 128 - head - md->bits, ep);
    if (c.err >= 1e29f) continue;
    if (c.err < x->best.err) x->best = c;
    int at = ntop;
    while (at > 0 && top[at - 1].err > c.err) at--;
    if (at >= refine) continue;
    if (ntop < refine) ntop++;
    for (int j = ntop - 1; j > at; j--) top[j] = top[j - 1];
    top[at] = c;
  }
  for (int i = 0; i < ntop; i++) {
    Cand c = top[i];
    const Grid *g = &T->grid[c.grid];
    int left = 128 - head - ise_bits(&WR[c.q], g->n * (dual + 1)), ep[2][2][4];
    fit_endpoints(x, &c, left, ep);
    for (int it = 0; it < 4; it++) {
      float before = c.err;
      for (int way = it ? 1 : 0; way < 2; way++) {   // new weights from the endpoints, or the old ones, then single steps
        Cand n = c;
        int e2[2][2][4];
        if (way == 0) {
          float tt[2][MAXT], q[MAXT];
          reproject(x, &n, ep, tt);
          for (int p = 0; p <= dual; p++) { to_grid(g, b->n, tt[p], q); quantise(g, n.q, q, n.w[p]); }
        }
        polish_weights(x, &n, ep);
        fit_endpoints(x, &n, left, e2);
        if (n.err < c.err) { c = n; memcpy(ep, e2, sizeof e2); break; }
      }
      if (c.err > before * 0.985f) break;
    }
    if (c.err < x->best.err) x->best = c;
  }
}

static void write_block(const Tables *T, const Cand *c, uint8_t out[16]) {
  memset(out, 0, 16);
  const Grid *g = &T->grid[c->grid];
  int pos = 0, n = g->n * (c->dual + 1), wb = ise_bits(&WR[c->q], n);
  put(out, &pos, c->mode, 11);
  put(out, &pos, c->parts - 1, 2);
  if (c->parts == 2) { put(out, &pos, c->seed, 10); put(out, &pos, c->cem << 2, 6); } else put(out, &pos, c->cem, 4);
  ise_write(out, pos, c->ci, c->nc, &CR[c->cq]);
  uint8_t w[2 * MAXT], tmp[16] = {0};
  if (c->dual) for (int i = 0; i < g->n; i++) { w[2 * i] = c->w[0][i]; w[2 * i + 1] = c->w[1][i]; }
  else memcpy(w, c->w[0], n);
  ise_write(tmp, 0, w, n, &WR[c->q]);   // weights sit at the top of the block with their bits reversed
  for (int i = 0; i < wb; i++) if ((tmp[i >> 3] >> (i & 7)) & 1) out[(127 - i) >> 3] |= (uint8_t)(1 << ((127 - i) & 7));
  if (c->dual) { int p = 128 - wb - 2; put(out, &p, c->ccs, 2); }
}

static void encode_block(const Tables *T, Block *b, int quality, uint8_t out[16]) {
  int chans = b->alpha ? 4 : 3, use[4] = {1, 1, 1, b->alpha}, constant = 1, hq = quality > 1;
  for (int k = 0; k < chans && constant; k++) for (int i = 1; i < b->n; i++) if (b->c[k][i] != b->c[k][0]) { constant = 0; break; }
  if (constant) {   // void extent
    static const uint8_t h[8] = {0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    memcpy(out, h, 8);
    for (int k = 0; k < 4; k++) { uint8_t v = k < chans ? (uint8_t)b->c[k][0] : 255; out[8 + 2 * k] = out[9 + 2 * k] = v; }
    return;
  }
  b->gray = !b->alpha;
  for (int i = 0; i < b->n && b->gray; i++) if (fabsf(b->c[0][i] - b->c[1][i]) > 1.5f || fabsf(b->c[1][i] - b->c[2][i]) > 1.5f) b->gray = 0;
  Ctx x = {T, b, {.err = 1e30f}};
  uint64_t all = all_mask(b);
  float t[2][MAXT] = {{0}}, mean[4], axis[4], len[2] = {0, 0};
  float res = principal(b, all, chans, use, mean, axis);
  len[0] = project(b, all, chans, use, mean, axis, t[0]);
  search(&x, 1, 0, 0, 0, t, len, res, hq ? 14 : 8, hq ? 4 : 2);

  float target = 0.35f * b->n;   // about 0.6 levels RMS: nothing left to win
  if (x.best.err > target) {
    // One channel on its own weight plane, for data that is not on a line (occlusion against roughness, X against Y, alpha).
    for (int ccs = 0; ccs < chans; ccs++) {
      float lo = 1e9f, hi = -1e9f;
      for (int i = 0; i < b->n; i++) { float v = b->c[ccs][i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      int u[4] = {1, 1, 1, b->alpha};
      u[ccs] = 0;
      if (hi - lo < 3 || b->cw[ccs] <= 0) continue;
      float r0 = principal(b, all, chans, u, mean, axis);
      if (r0 > x.best.err) continue;
      len[0] = project(b, all, chans, u, mean, axis, t[0]);
      len[1] = (hi - lo) * sqrtf(b->cw[ccs]);
      for (int i = 0; i < b->n; i++) t[1][i] = (b->c[ccs][i] - lo) / (hi - lo);
      search(&x, 1, 0, 1, ccs, t, len, r0, hq ? 6 : 3, hq ? 2 : 1);
    }
    // Two partitions: cluster the texels, then use the fixed patterns that match the clusters best.
    float ca[4] = {0}, cb[4] = {0}, bestd = -1;
    int far = 0, nl = 0;
    for (int i = 0; i < b->n; i++) { float d = 0; for (int k = 0; k < chans; k++) { float e = b->c[k][i] - mean[k]; d += e * e * b->cw[k]; } if (d > bestd) { bestd = d; far = i; } }
    for (int k = 0; k < chans; k++) { ca[k] = b->c[k][far]; cb[k] = 2 * mean[k] - ca[k]; }
    uint64_t mask = 0;
    for (int it = 0; it < 6; it++) {
      float sa[4] = {0}, sb[4] = {0};
      int na = 0, nb = 0;
      mask = 0;
      for (int i = 0; i < b->n; i++) {
        float da = 0, db = 0;
        for (int k = 0; k < chans; k++) { float p = b->c[k][i] - ca[k], q = b->c[k][i] - cb[k]; da += p * p * b->cw[k]; db += q * q * b->cw[k]; }
        if (db < da) { mask |= 1ull << i; nb++; for (int k = 0; k < chans; k++) sb[k] += b->c[k][i]; }
        else { na++; for (int k = 0; k < chans; k++) sa[k] += b->c[k][i]; }
      }
      if (!na || !nb) break;
      for (int k = 0; k < chans; k++) { ca[k] = sa[k] / na; cb[k] = sb[k] / nb; }
    }
    Rank pr[1024], lr[32];
    for (int s = 0; s < 1024; s++) {
      int d = __builtin_popcountll((T->part[s] ^ mask) & all), c = __builtin_popcountll(T->part[s]);
      pr[s] = (Rank){(float)(d > b->n - d ? b->n - d : d) + (c < 2 || c > b->n - 2 ? 1000 : 0), s};
    }
    qsort(pr, 1024, sizeof *pr, rank_cmp);
    for (int i = 0; i < (hq ? 24 : 8) && pr[i].est < 1000; i++) {
      uint64_t m1 = T->part[pr[i].m];
      float mm[4], ax[4];
      lr[nl++] = (Rank){principal(b, all & ~m1, chans, use, mm, ax) + principal(b, m1, chans, use, mm, ax), pr[i].m};
    }
    qsort(lr, nl, sizeof *lr, rank_cmp);
    for (int i = 0; i < nl && i < (hq ? 4 : 2); i++) {
      if (lr[i].est > x.best.err) break;
      uint64_t m1 = T->part[lr[i].m];
      principal(b, all & ~m1, chans, use, mean, axis);
      float l0 = project(b, all & ~m1, chans, use, mean, axis, t[0]);
      principal(b, m1, chans, use, mean, axis);
      float l1 = project(b, m1, chans, use, mean, axis, t[0]);
      len[0] = sqrtf((l0 * l0 + l1 * l1) * 0.5f);
      search(&x, 2, lr[i].m, 0, 0, t, len, lr[i].est, hq ? 6 : 4, hq ? 2 : 1);
    }
  }
  write_block(T, &x.best, out);
}

// ---------------------------------------------------------------------------------------------------------------
// Entry points

typedef struct { const uint8_t *px; int w, h, b, alpha, quality; float cw[4]; uint8_t *out; atomic_int next; const Tables *T; } Job;

static void *worker(void *p) {
  Job *j = p;
  int nx = (j->w + j->b - 1) / j->b, ny = (j->h + j->b - 1) / j->b;
  for (int by; (by = atomic_fetch_add(&j->next, 1)) < ny;)
    for (int bx = 0; bx < nx; bx++) {
      Block b = {.n = j->b * j->b, .alpha = j->alpha};
      memcpy(b.cw, j->cw, 16);
      for (int y = 0; y < j->b; y++) for (int x = 0; x < j->b; x++) {
        int sx = bx * j->b + x, sy = by * j->b + y;
        if (sx >= j->w) sx = j->w - 1;
        if (sy >= j->h) sy = j->h - 1;
        const uint8_t *s = j->px + ((size_t)sy * j->w + sx) * 4;
        for (int k = 0; k < 4; k++) b.c[k][y * j->b + x] = s[k];
      }
      encode_block(j->T, &b, j->quality, j->out + ((size_t)by * nx + bx) * 16);
    }
  return 0;
}

// rgba: w*h*4 bytes. out: ceil(w/block)*ceil(h/block)*16 bytes. weights: importance of each channel.
int hf_astc_encode(const uint8_t *rgba, int w, int h, int block, int alpha, const float *weights, int quality, int threads, uint8_t *out) {
  if (block < 4 || block > 8 || threads < 1) return -1;
  Job j = {rgba, w, h, block, alpha, quality, {weights[0], weights[1], weights[2], weights[3]}, out, 0, get_tables(block)};
  pthread_t th[16];
  pthread_attr_t at;
  if (threads > 16) threads = 16;
  pthread_attr_init(&at);
  pthread_attr_setstacksize(&at, 8 << 20);
  for (int i = 0; i < threads; i++) pthread_create(&th[i], &at, worker, &j);
  for (int i = 0; i < threads; i++) pthread_join(th[i], 0);
  pthread_attr_destroy(&at);
  return 0;
}

static at_block_format_t apple_format(int block) {
  return block == 4 ? at_block_format_astc_4x4_ldr : block == 5 ? at_block_format_astc_5x5_ldr : block == 6 ? at_block_format_astc_6x6_ldr : at_block_format_astc_8x8_ldr;
}

static int apple(int decode, const uint8_t *in, int w, int h, int block, int alpha, uint8_t *out, float *mse) {
  at_alpha_t a = alpha || decode ? at_alpha_not_premultiplied : at_alpha_opaque;
  at_encoder_t e = at_encoder_create(at_texel_format_rgba8_unorm, a, apple_format(block), a, NULL);
  if (!e) return -100;
  size_t nx = (w + block - 1) / block, ny = (h + block - 1) / block, bytes = nx * ny * 16;
  void *blocks;
  if (posix_memalign(&blocks, 16, bytes)) { os_release(e); return -101; }
  at_block_buffer_t bb = {blocks, nx * 16, bytes};
  at_texel_region_t tr = {decode ? out : (void *)in, {(uint32_t)w, (uint32_t)h, 1}, (size_t)w * 4, (size_t)w * h * 4};
  int r;
  if (decode) { memcpy(blocks, in, bytes); r = (int)at_encoder_decompress_texels(e, &bb, &tr, at_flags_default); }
  else { *mse = at_encoder_compress_texels(e, &tr, &bb, 0.0f, at_flags_default); memcpy(out, blocks, bytes); r = *mse < 0 ? (int)*mse : 0; }
  free(blocks);
  os_release(e);
  return r;
}

// Independent decoder from macOS (linear 8-bit values, no sRGB conversion). Returns 0 on success.
int hf_astc_decode(const uint8_t *blocks, int w, int h, int block, uint8_t *rgba) { return apple(1, blocks, w, h, block, 1, rgba, 0); }
// Apple's own encoder, 4x4 and 8x8 only, as a reference to compare against.
int hf_apple_encode(const uint8_t *rgba, int w, int h, int block, int alpha, uint8_t *out) { float m; return apple(0, rgba, w, h, block, alpha, out, &m); }
