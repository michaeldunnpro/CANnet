/* Gibbs sampling of a discrete pair model; built by joint.py.
   n nodes with C classes, U[n*C] log-weights; neighbours of i: nb[ptr[i] .. ptr[i+1]], each with an edge kind and a weight.
   Edge kind k adds w * psi[k][class of i][class of the neighbour] (psi is stored for both directions by the caller).
   out[n*C]: mean over the kept sweeps of each node's conditional class probabilities. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static uint64_t s[2];
static double unif(void) {
    uint64_t a = s[0], b = s[1];
    s[0] = b;
    a ^= a << 23;
    s[1] = a ^ b ^ (a >> 17) ^ (b >> 26);
    return ((s[1] + b) >> 11) * (1.0 / 9007199254740992.0);
}

void gibbs(int n, int C, const double *U, const int *ptr, const int *nb, const int *kind, const double *w, const double *psi,
           int burn, int keep, int chains, uint64_t seed, double *out) {
    int *z = malloc(n * sizeof(int));
    double p[16];
    s[0] = seed * 0x9E3779B97F4A7C15ULL + 1;
    s[1] = seed ^ 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 20; i++) unif();
    for (int i = 0; i < n * C; i++) out[i] = 0;
    for (int ch = 0; ch < chains; ch++) {
        for (int it = -1; it < burn + keep; it++) {
            for (int i = 0; i < n; i++) {
                double mx = -1e300, sum = 0;
                for (int c = 0; c < C; c++) {
                    double e = U[i * C + c];
                    if (it >= 0) /* the first pass draws from the marks alone */
                        for (int k = ptr[i]; k < ptr[i + 1]; k++) e += w[k] * psi[(kind[k] * C + c) * C + z[nb[k]]];
                    p[c] = e;
                    if (e > mx) mx = e;
                }
                for (int c = 0; c < C; c++) sum += (p[c] = exp(p[c] - mx));
                double u = unif() * sum;
                int c = 0;
                while (c < C - 1 && (u -= p[c]) > 0) c++;
                z[i] = c;
                if (it >= burn)
                    for (int q = 0; q < C; q++) out[i * C + q] += p[q] / sum;
            }
        }
    }
    for (int i = 0; i < n * C; i++) out[i] /= (double)keep * chains;
    free(z);
}
