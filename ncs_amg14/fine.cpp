// Scalar H8 assembly for fine.py. Gather incident cells into a stack-local
// stencil, so concurrent rows never write to the same CSR entry.
#include <cstdint>

using Id = std::int32_t;
constexpr int corner[8] = {0,1,3,4,9,10,12,13};

extern "C" int assemble_component(int nx, int ny, int nz, int threads, int mode,
                                  int i, int j, double lam, double mass, void **p) {
    const Id *rows = (Id*)p[0], *cols = (Id*)p[1], *ptr = (Id*)p[2];
    Id *indices = (Id*)p[3];
    double *data = (double*)p[4];
    const double *vol = (double*)p[5], *kr = (double*)p[6];
    const double *hx = (double*)p[7], *hy = (double*)p[8], *hz = (double*)p[9];
    const double *table = (double*)p[10];
    const Id *penptr = (Id*)p[11], *order = (Id*)p[12];
    const double *N = (double*)p[13], *weight = (double*)p[14];
    const int sx = nx+2, plane = sx*(ny+2);
    const int terms = mode == 0 ? 3 : mode == 1 ? 2 : 4;
    int bad = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:bad)
    for (int z=0; z<nz; ++z) {
        for (int y=0; y<ny; ++y) for (int x=0; x<nx; ++x) {
            const int node = (z*ny+y)*nx+x;
            const int row = rows[node];
            if (row < 0) continue;
            double acc[4][27] = {};
            // Descending local corner corresponds to ascending global cell
            // index, matching the summation order of the reference bincount.
            for (int a=7; a>=0; --a) {
                const int X=x-(a&1), Y=y-((a>>1)&1), Z=z-(a>>2);
                if (X<0 || X>=nx-1 || Y<0 || Y>=ny-1 || Z<0 || Z>=nz-1) continue;
                const int m = 8*((Z*(ny-1)+Y)*(nx-1)+X);
                const double *v = vol+m;
                const double h[3] = {hx[X],hy[Y],hz[Z]};
                bool cut = false;
                double flow[8];
                for (int q=0; q<8; ++q) {
                    cut |= v[q] != v[0];
                    if (mode>=2) flow[q] = v[q]*kr[m+q];
                }
                for (int k=0; k<terms; ++k) {
                    const double factor = mode==1 ? h[i]*h[j] : k==3 ? 1. : h[k]*h[k];
                    const bool hydraulic = mode>=2 && k<3;
                    const double *t = table+(8*k+a)*72;
                    double local[8] = {};
                    if (hydraulic || cut) {
                        const double *w = hydraulic ? flow : v;
                        for (int q=0; q<8; ++q)
                            for (int b=0; b<8; ++b) local[b] += w[q]*t[q*8+b];
                        for (double &u : local) u *= factor;
                    } else {
                        const double w = v[0]*factor;
                        for (int b=0; b<8; ++b) local[b] = w*t[64+b];
                    }
                    for (int b=0; b<8; ++b)
                        acc[k][13+corner[b]-corner[a]] += local[b];
                }
            }
            if (mode==0) {
                for (int d=0; d<27; ++d) acc[3][d] = acc[0][d]+acc[1][d]+acc[2][d];
                for (int l=penptr[node]; l<penptr[node+1]; ++l) {
                    const int idx = order[l], a = idx%8, q = idx/8;
                    const double w = weight[q]*N[idx];
                    for (int b=0; b<8; ++b) acc[3][13+corner[b]-corner[a]] += w*N[8*q+b];
                }
            }
            int pos = ptr[row];
            const int base = z*plane+y*sx+x;
            for (int d=0; d<27; ++d) {
                const Id col = cols[base+(d/9)*plane+(d/3%3)*sx+d%3];
                if (col<0) continue;
                if (pos>=ptr[row+1]) {bad=1; break;}
                indices[pos] = col;
                if (mode==0)
                    data[pos] = acc[3][d]+(lam+1.)*acc[i][d];
                else if (mode==1)
                    data[pos] = lam*acc[0][d]+acc[1][d];
                else {
                    const double real = acc[0][d]+acc[1][d]+acc[2][d];
                    const double imag = mass*acc[3][d];
                    if (mode==3) data[pos] = real+imag;
                    else {
                        data[2LL*pos] = real;
                        data[2LL*pos+1] = imag;
                    }
                }
                ++pos;
            }
            bad |= pos!=ptr[row+1];
        }
    }
    return bad;
}
