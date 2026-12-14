// Full H8 particle integration, independent of the CUDA operator and Krylov basis.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <omp.h>

namespace {
using C = std::complex<double>;
using I = std::int64_t;

struct Reference {
    double N[8][8], G[8][3][8];
    Reference() {
        // p and a both use x as the fastest index. Particles are at 1/4 and 3/4.
        for (int p = 0; p < 8; ++p) for (int a = 0; a < 8; ++a) {
            double b[3];
            for (int d = 0; d < 3; ++d)
                b[d] = ((p ^ a) & (1 << d)) ? 0.25 : 0.75;
            N[p][a] = b[0]*b[1]*b[2];
            for (int d = 0; d < 3; ++d)
                G[p][d][a] = ((a & (1 << d)) ? 1.0 : -1.0)*b[(d+1)%3]*b[(d+2)%3];
        }
    }
};

struct System {
    int nx, ny, nz;
    double lambda, cp, ce, az;
    const double *x, *y, *z, *vol, *kr;
    const C *solution, *prescribed;
    const Reference ref;

    // A mudline lift has only pressure on the top plane. Its product is
    // supported on two planes, so the second pass never allocates a full field.
    template<bool Lift> void apply(C *out, int threads) const {
        const I plane = I(nx)*ny, n = plane*nz;
        const I start = Lift ? nz-2 : 0;
        const I pitch = Lift ? 2*plane : n;
        const I off[8] = {0,1,nx,nx+1,plane,plane+1,plane+nx,plane+nx+1};
        // Adjacent layers share nodes. Alternate layers, with a barrier between
        // colors, so each scatter has one writer and no private full-grid copies.
        for (int color = 0; color < 2; ++color) {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (I iz = start+color; iz < nz-1; iz += 2) {
                const double sz = 1.0/(z[iz+1]-z[iz]);
                for (int iy = 0; iy < ny-1; ++iy) {
                    const double sy = 1.0/(y[iy+1]-y[iy]);
                    for (int ix = 0; ix < nx-1; ++ix) {
                        const double sx = 1.0/(x[ix+1]-x[ix]);
                        const I base = iz*plane+iy*nx+ix;
                        const I first = 8*((iz*(ny-1)+iy)*(nx-1)+ix);
                        C local[4][8] = {}, integrated[4][8] = {};
                        for (int a = 0; a < 8; ++a) {
                            const I node = base+off[a];
                            if (Lift) local[3][a] = prescribed[node];
                            else for (int i = 0; i < 4; ++i)
                                local[i][a] = solution[i*n+node];
                        }
                        for (int p = 0; p < 8; ++p) {
                            const double volume = vol[first+p];
                            if (volume == 0.) continue;
                            C grad[4][3] = {}, q = {};
                            for (int a = 0; a < 8; ++a) {
                                q += ref.N[p][a]*local[3][a];
                                for (int i = 0; i < 4; ++i) {
                                    grad[i][0] += ref.G[p][0][a]*local[i][a];
                                    grad[i][1] += ref.G[p][1][a]*local[i][a];
                                    grad[i][2] += ref.G[p][2][a]*local[i][a];
                                }
                            }
                            for (auto &g: grad) {
                                g[0] *= sx;
                                g[1] *= sy;
                                g[2] *= sz;
                            }
                            const C div = grad[0][0]+grad[1][1]+grad[2][2];
                            C flux[4][3];
                            for (int d = 0; d < 3; ++d) {
                                for (int i = 0; i < 3; ++i)
                                    flux[i][d] = grad[i][d]+grad[d][i];
                                flux[d][d] += lambda*div-q;
                                flux[3][d] = (d == 2 ? az : 1.)*kr[first+p]*grad[3][d];
                            }
                            const C mass = volume*(cp*q+ce*div);
                            const C storage(-mass.imag(),mass.real());
                            for (int i = 0; i < 4; ++i) {
                                const C fx = (volume*sx)*flux[i][0];
                                const C fy = (volume*sy)*flux[i][1];
                                const C fz = (volume*sz)*flux[i][2];
                                for (int a = 0; a < 8; ++a)
                                    integrated[i][a] += fx*ref.G[p][0][a]+fy*ref.G[p][1][a]
                                                       +fz*ref.G[p][2][a];
                            }
                            for (int a = 0; a < 8; ++a)
                                integrated[3][a] += storage*ref.N[p][a];
                        }
                        for (int i = 0; i < 4; ++i)
                            for (int a = 0; a < 8; ++a)
                                out[i*pitch+base-start*plane+off[a]] += integrated[i][a];
                    }
                }
            }
        }
    }
};
}  // namespace

extern "C" void biot_check(int nx, int ny, int nz, int threads, I npen,
    double lambda, double cp, double ce, double az, const double *x, const double *y,
    const double *z, const double *vol, const double *kr, const C *solution,
    const C *prescribed, const C *fw, const I *pen, const double *N, const double *w,
    const std::uint8_t *uf, const std::uint8_t *vf, const std::uint8_t *wf,
    const std::uint8_t *qf, C *product, C *lift, double *result) {
    const System sys{nx,ny,nz,lambda,cp,ce,az,x,y,z,vol,kr,solution,prescribed,{}};
    sys.apply<false>(product,threads);
    sys.apply<true>(lift,threads);
    const I plane = I(nx)*ny, n = plane*nz;
    // The surface samples need not respect the cell coloring. Apply the
    // relatively small cylinder integral serially in quadrature-point order.
    for (I p = 0; p < npen; ++p) {
        for (int d = 0; d < 3; ++d) {
            C u = {};
            for (int a = 0; a < 8; ++a)
                u += N[8*p+a]*solution[d*n+pen[8*p+a]];
            for (int a = 0; a < 8; ++a)
                product[d*n+pen[8*p+a]] += (w[p]*N[8*p+a])*u;
        }
    }
    const std::uint8_t *free_mask[] = {uf,vf,wf,qf};
    double ru = 0., rq = 0., bu = 0., bq = 0., err = 0.;
    int bad = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:ru,rq,bu,bq) reduction(max:err,bad)
    for (I i = 0; i < 4*n; ++i) {
        const int d = i/n;
        const I j = i%n;
        const C expected = d == 3 ? prescribed[j] : C{};
        if (d == 3 && j < n-plane && expected != C{}) bad = 1;
        if (!free_mask[d][j]) {
            const double delta = std::abs(solution[i]-expected);
            if (!std::isfinite(delta)) bad = 1;
            err = std::max(err,delta);
            continue;
        }
        const C load = d == 2 ? fw[j] : C{};
        const C lifted = j < n-2*plane ? C{} : lift[(d+1)*2*plane+j-n];
        const double rhs = std::norm(load-lifted), res = std::norm(load-product[i]);
        if (d == 3) { rq += res; bq += rhs; }
        else { ru += res; bu += rhs; }
    }
    result[0] = std::sqrt(ru);
    result[1] = std::sqrt(rq);
    result[2] = std::sqrt(bu);
    result[3] = std::sqrt(bq);
    result[4] = err;
    result[5] = bad;
}
