// Independent double-precision residual for the body-fitted harmonic Biot problem.
// Reference coordinates run from 0 to 1. The quadrilateral lies in x,z.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>
#include <omp.h>

namespace {
using C = std::complex<double>;
using Size = std::int64_t;
constexpr double G[] = {0.21132486540518711775, 0.78867513459481288225};

struct Segment { int i; double t; };

Segment locate(const double* axis, int n, double coord) {
    if (coord <= axis[0]) return {0, 0.};
    if (coord >= axis[n-1]) return {n-2, 1.};
    int j = int(std::upper_bound(axis,axis+n,coord)-axis)-1;
    return {j,(coord-axis[j])/(axis[j+1]-axis[j])};
}

struct Material {
    int nx, ny, nz;
    const double *x, *y, *z, *logk;
    double factor;

    double diffusion(Segment a, Segment b, Segment c) const {
        double lk=0.;
        for(int k=0; k<2; ++k) for(int j=0; j<2; ++j) {
            const double* pair = logk + ((c.i+k)*ny+b.i+j)*nx+a.i;
            lk += (k ? c.t : 1.-c.t)*(j ? b.t : 1.-b.t)
                    *((1.-a.t)*pair[0]+a.t*pair[1]);
        }
        return factor*std::pow(10.,lk);
    }
};

struct CrossSection {
    double n[4], dx[4], dz[4], jac;
    Segment xseg, zseg;

    bool build(const double *x,const double *z,double r,double s,const Material& mat) {
        const double dr[4]={s-1.,1.-s,s,-s};
        const double ds[4]={r-1.,-r,r,1.-r};
        n[0]=(1.-r)*(1.-s); n[1]=r*(1.-s); n[2]=r*s; n[3]=(1.-r)*s;
        double xr=0., xs=0., zr=0., zs=0., X=0., Z=0.;
        for (int a=0;a<4;++a) {
            xr+=x[a]*dr[a]; xs+=x[a]*ds[a];
            zr+=z[a]*dr[a]; zs+=z[a]*ds[a];
            X+=n[a]*x[a]; Z+=n[a]*z[a];
        }
        jac=xr*zs-xs*zr;
        if (!(jac>0.)) return false;
        for (int a=0;a<4;++a) {
            dx[a]=(zs*dr[a]-zr*ds[a])/jac;
            dz[a]=(xr*ds[a]-xs*dr[a])/jac;
        }
        xseg=locate(mat.x,mat.nx,X);
        zseg=locate(mat.z,mat.nz,Z);
        return true;
    }
};

inline C phase(double x,double y,double kx,double ky) {
    double t=kx*x+ky*y;
    return C(std::cos(t),-std::sin(t));
}

struct Gauss {
    double value[8], derivative[3][8], volume;
    void build(const CrossSection& cross, double t, double h) {
        volume=cross.jac*h/8.;
        for(int a=0;a<8;++a) {
            int v=a%4;
            double ny=a<4 ? 1.-t : t;
            value[a]=cross.n[v]*ny;
            derivative[0][a]=cross.dx[v]*ny;
            derivative[1][a]=(a<4 ? -1. : 1.)*cross.n[v]/h;
            derivative[2][a]=cross.dz[v]*ny;
        }
    }
    void integrate(const C (&nodal)[4][8],const C (&top)[8],bool on_top,
                   double lambda,double storage,double diffusion,
                   C (&r)[4][8], C (&lift)[4][8]) const {
        C grad[4][3]={}, pressure={};
        for(int a=0;a<8;++a) {
            pressure+=value[a]*nodal[3][a];
            for(int d=0;d<4;++d) for(int j=0;j<3;++j)
                grad[d][j]+=derivative[j][a]*nodal[d][a];
        }
        C div=grad[0][0]+grad[1][1]+grad[2][2];
        C hydro=lambda*div-pressure;
        C mass=(storage*pressure+div)*volume;
        C imass(-mass.imag(),mass.real());
        C flux[4][3];
        for(int j=0;j<3;++j) {
            for(int d=0;d<3;++d) {
                C stress=grad[d][j]+grad[j][d];
                if(j==d) stress+=hydro;
                flux[d][j]=volume*stress;
            }
            flux[3][j]=(volume*diffusion)*grad[3][j];
        }
        for(int d=0;d<4;++d) for(int a=0;a<8;++a)
            r[d][a]+=derivative[0][a]*flux[d][0]+derivative[1][a]*flux[d][1]
                       +derivative[2][a]*flux[d][2];
        for(int a=0;a<8;++a) r[3][a]+=imass*value[a];
        if (on_top) {
            C p={}, dq[3]={};
            for(int a=0;a<8;++a) {
                p+=value[a]*top[a];
                for(int d=0;d<3;++d) dq[d]+=derivative[d][a]*top[a];
            }
            C sm=(-p.imag()+C(0.,p.real()))*(storage*volume);
            for(int a=0;a<8;++a) {
                C dot={};
                for(int d=0;d<3;++d) {
                    lift[d][a]-=(volume*derivative[d][a])*p;
                    dot+=derivative[d][a]*dq[d];
                }
                lift[3][a]+=(volume*diffusion)*dot+value[a]*sm;
            }
        }
    }
};
} // namespace

// r holds A(field)-load. lift holds A(prescribed)-load, whose free entries
// give the negative right hand side after elimination of essential conditions.
extern "C" int fem_audit(int np,int nq,int ny,int threads,int mx,int my,int mz,
    const double *points,const int *quads,const double *ys,const double *physical,
    const double *ax,const double *ay,const double *az,const double *logk,
    const C *field,C *r,C *lift) {
    const double lambda=physical[0], storage=physical[1], kx=physical[3],
                 ky=physical[4], H=physical[5];
    Material mat{mx,my,mz,ax,ay,az,logk,physical[2]};
    const Size pitch=Size(np)*ny;
    // Color the 2D elements once. Disjoint columns can be integrated in parallel.
    std::vector<unsigned> used(np);
    std::vector<std::vector<int>> colors;
    for (int e=0;e<nq;++e) {
        const int *q=quads+4*e;
        unsigned mask=used[q[0]]|used[q[1]]|used[q[2]]|used[q[3]];
        unsigned c=0;
        while(c<32 && (mask&(1u<<c))) ++c;
        if(c==32) return 1;
        if(c==colors.size()) colors.emplace_back();
        colors[c].push_back(e);
        for(int a=0;a<4;++a) used[q[a]]|=(1u<<c);
    }
    std::vector<Segment> seg(2*(ny-1));
    for(int j=0;j+1<ny;++j) for(int b=0;b<2;++b)
        seg[2*j+b]=locate(ay,my,ys[j]+G[b]*(ys[j+1]-ys[j]));
    int bad=0;
    for(const auto& group:colors) {
        int count=int(group.size());
        #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:bad)
        for(int k=0;k<count;++k) {
            const int *q=quads+4*group[k];
            double x[4],z[4]; int face[4],nt=0;
            bool is_top[4];
            for(int a=0;a<4;++a) {
                x[a]=points[2*q[a]]; z[a]=points[2*q[a]+1];
                is_top[a]=std::abs(z[a]-H)<1.e-11;
                if(is_top[a]) face[nt++]=a;
            }
            if(nt>2) {++bad; continue;}
            CrossSection column[4]; bool valid=true;
            for(int f=0;f<4;++f)
                valid=column[f].build(x,z,G[f%2],G[f/2],mat) && valid;
            if(!valid) {++bad; continue;}
            Gauss gp[8];
            for(int j=0;j+1<ny;++j) {
                const double h=ys[j+1]-ys[j];
                if(!j || h!=ys[j]-ys[j-1])
                    for(int f=0;f<8;++f) gp[f].build(column[f%4],G[f/4],h);
                Size ids[8];
                C nodal[4][8], top[8]={}, local[4][8]={}, part[4][8]={};
                for(int a=0;a<8;++a) {
                    ids[a]=Size(q[a%4])*ny+j+a/4;
                    for(int d=0;d<4;++d) nodal[d][a]=field[d*pitch+ids[a]];
                    if(is_top[a%4]) top[a]=phase(x[a%4],ys[j+a/4],kx,ky);
                }
                for(int f=0;f<8;++f) {
                    auto& c=column[f%4];
                    double diff=mat.diffusion(c.xseg,seg[2*j+f/4],c.zseg);
                    gp[f].integrate(nodal,top,nt>0,lambda,storage,diff,local,part);
                }
                if(nt==2) {
                    const int left=face[0],right=face[1];
                    const double weight=std::abs(x[right]-x[left])*h/4.;
                    for(double s:G) for(double t:G) {
                        C force=weight*phase((1.-s)*x[left]+s*x[right],ys[j]+t*h,kx,ky);
                        for(int a=0;a<4;++a) {
                            int v=face[a%2]+4*(a/2);
                            C value=force*((a%2 ? s : 1.-s)*(a/2 ? t : 1.-t));
                            local[2][v]+=value;
                            part[2][v]+=value;
                        }
                    }
                }
                for(int d=0;d<4;++d) for(int a=0;a<8;++a) {
                    r[d*pitch+ids[a]]+=local[d][a];
                    if(nt) lift[d*pitch+ids[a]]+=part[d][a];
                }
            }
        }
    }
    return bad ? 2 : 0;
}
