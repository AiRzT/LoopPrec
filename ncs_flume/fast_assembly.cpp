// CPU kernels for fixed-grid, eight-node, double-precision time systems.
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using I = std::int32_t;

// One CSR reduction for all six components. A changed particle triggers a
// fresh dot product in the same order as ElasticUpdate, never a running delta.
API void elastic(int nt, int n, int check, const I* ptr, const I* col,
                 const double* g, const double* prev, const double* penalty,
                 const double* w0, const double* w1, const double* w2,
                 const double* w3, const double* w4, const double* w5, double* out) {
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < n; ++i) {
        const int lo = ptr[i], hi = ptr[i+1];
        if (check) {
            int j = lo;
            while (j < hi && g[col[j]] == prev[col[j]]) ++j;
            if (j == hi) continue;
        }
        double a=0, b=0, c=0, d=0, e=0, f=0;
        for (int j = lo; j < hi; ++j) {
            const double x = g[col[j]];
            a += w0[j] * x;
            b += w1[j] * x;
            c += w2[j] * x;
            d += w3[j] * x;
            e += w4[j] * x;
            f += w5[j] * x;
        }
        out[i] = a + penalty[i];
        out[i+n] = b;
        out[i+2*n] = c;
        out[i+3*n] = d + penalty[i];
        out[i+4*n] = e;
        out[i+5*n] = f + penalty[i];
    }
}

// U is the left prefix of each top row of A. The other entries never change
// for a given BDF coefficient. Both outputs own their numeric memory.
API void pack(int nt, int nu, int ntail, const I* up, const I* ap, const I* slots,
              const double* values, const double* C, const double* tail,
              double* U, double* A) {
    #pragma omp parallel num_threads(nt)
    {
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < nu; ++i) {
            int k = ap[i];
            for (int j = up[i]; j < up[i+1]; ++j) {
                U[j] = A[k++] = values[slots[j]];
            }
            if (k < ap[i+1])
                std::memcpy(A+k, C+(ap[i]-up[i]), (ap[i+1]-k)*sizeof(double));
        }
        #pragma omp for schedule(static)
        for (int i = 0; i < ntail; ++i) A[ap[nu]+i] = tail[i];
    }
}

// Replicate NumPy's pairwise reduction over the last dimension of size 8.
static inline double dot8(const double* v, const double* x) {
    return ((v[0]*x[0]+v[1]*x[1]) + (v[2]*x[2]+v[3]*x[3]))
         + ((v[4]*x[4]+v[5]*x[5]) + (v[6]*x[6]+v[7]*x[7]));
}

API void g2p(int nt, int n, const std::int64_t* conn,
             const double* N, const double* dx, const double* dy, const double* dz,
             const double* u, const double* v, const double* w, const double* q,
             const double* g, double* qp, double* ev, double* tau) {
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int i = 0; i < n; ++i) {
        const int k = i*8;
        double a[8], b[8], c[8], p[8];
        for (int j = 0; j < 8; ++j) {
            const auto id = conn[k+j];
            a[j]=u[id]; b[j]=v[id]; c[j]=w[id]; p[j]=q[id];
        }
        const double ux = dot8(a,dx+k), vy = dot8(b,dy+k), wz = dot8(c,dz+k);
        const double xy = dot8(a,dy+k)+dot8(b,dx+k);
        const double xz = dot8(a,dz+k)+dot8(c,dx+k);
        const double yz = dot8(b,dz+k)+dot8(c,dy+k);
        qp[i] = dot8(p,N+k);
        ev[i] = ux + vy + wz;
        const double third=ev[i]/3.0;
        const double xx=ux-third, yy=vy-third, zz=wz-third;
        const double t=2.0*(xx*xx+yy*yy+zz*zz)+xy*xy+xz*xz+yz*yz;
        tau[i] = g[i]*std::sqrt(t < 0.0 ? 0.0 : t);
    }
}
