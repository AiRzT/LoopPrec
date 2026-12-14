"""Common-step tests. Nothing calculated from the reference enters a solver."""
from core import *
from math import pi
METHODS=("full","no_cross","no_q_to_u","no_u_to_q","wrong_k","no_deep",
         "skip","head","jac","don","same","complex_part")
STAGES=(0,1,9,24)
EPS=1.e-11

def form(x,d):
    """f(a) = ||x-a*d||² / ||x||² = 1-2Re(conj(a)*c)+h|a|²."""
    t=np.vdot(x,x).real
    assert t>0
    return np.vdot(d,x)/t, np.vdot(d,d).real/t

def opt(form):
    c,h=form
    return c/h if h else 0j

def decrease(form,a):
    c,h=form
    return 2*(np.conj(a)*c).real - h*abs(a)**2

def shared(forms):
    """The shortest open sector containing all correlations has width < pi
    exactly when some complex scalar strictly reduces every corresponding norm.
    The step uses the sector bisector and half the shortest radial interval.
    """
    c,h=np.array([v[0] for v in forms]),np.array([v[1] for v in forms])
    if np.any(abs(c)==0) or np.any(h==0):return 0j,-180.
    th=np.sort(np.angle(c))
    gaps=np.diff(np.r_[th,th[0]+2*pi])
    j=np.argmax(gaps)
    width=2*pi-gaps[j]
    margin=180.-np.degrees(width)
    if margin<=1.e-9:return 0j,margin
    p=np.exp(1j*(th[(j+1)%len(th)]+.5*width))
    a=p*np.min(np.real(np.conj(p)*c)/h)
    assert all(decrease(f,a)>-1e-12 for f in forms)
    return a,margin

def evaluate(p,i,x,r,z,key):
    e=p.ref-x
    az=p.A@z
    t=p.nu
    rw,fw=form(r/p.W,az/p.W),form(e/p.E,z/p.E)
    S=np.where(np.arange(len(r))<t,DISP_SCALE,1.)/p.diag
    train=form(S*r,S*az)
    blocks=[form(r[:t],az[:t]),form(r[t:],az[t:])]
    errors=[form(e[:t],z[:t]),form(e[t:],z[t:])]
    units=[form(e[mask],z[mask]) for mask in [p.idx//9600==j for j in range(3)]]
    raw=(blocks+errors)
    alpha_r=opt(rw)
    alpha_e=opt(fw)
    alpha_b,margin=shared(blocks)
    _,r_and_e=shared(raw)
    _,six=shared(blocks+units+[errors[-1]])
    common=dict(**p.base,prior_jac=i,method=key)
    direction=dict(**common,
          best_r_sq_pct=100*decrease(rw,alpha_r),best_e_sq_pct=100*decrease(fw,alpha_e),
          r_opt_re=alpha_r.real,r_opt_im=alpha_r.imag,e_opt_re=alpha_e.real,e_opt_im=alpha_e.imag,
          margin_r_deg=margin,margin_r_and_e_deg=r_and_e,margin_six_deg=six,
          pre_ru=p.rel(r,p.W)[0],pre_rq=p.rel(r,p.W)[1],
          pre_eu_pct=100*p.rel(e,p.E)[0],pre_eq_pct=100*p.rel(e,p.E)[1])
    rows=[]
    for rule,a in [("weighted",alpha_r),("balanced",alpha_b),("training",opt(train)),("unit",1+0j)]:
        residual=r-a*az
        error=e-a*z
        vals=[decrease(h,a) for h in [rw,fw]+raw+units]
        r2=all(y>EPS for y in vals[2:4])
        e2=all(y>EPS for y in vals[4:6])
        e4=all(y>EPS for y in vals[5:9])
        # Direct vector computation checks both the sign and the scalar identity.
        post=[norm(residual/p.W)**2/norm(r/p.W)**2,norm(error/p.E)**2/norm(e/p.E)**2]
        assert np.allclose(post,1-np.array(vals[:2]),rtol=1.e-11,atol=1.e-12)
        ru,rq=p.rel(residual,p.W)
        eu,eq=p.rel(error,p.E)
        rows.append(dict(**common,rule=rule,alpha_re=a.real,alpha_im=a.imag,
                    res_sq_pct=100*vals[0],field_sq_pct=100*vals[1],
                    ru_sq_pct=100*vals[2],rq_sq_pct=100*vals[3],
                    eu_sq_pct=100*vals[4],eq_sq_pct=100*vals[5],
                    ux_sq_pct=100*vals[6],uy_sq_pct=100*vals[7],uz_sq_pct=100*vals[8],
                    both_r=int(r2),both_e=int(e2),both_r_and_e=int(r2 and e2),
                    all_four_fields=int(e4),all_six=int(e4 and r2),
                    post_ru=ru,post_rq=rq,post_eu_pct=100*eu,post_eq_pct=100*eq))
    return direction,rows

def diagnostics(p,r,z,iz,base):
    net=z["full"]
    # Test real-linearity independently, with a non-collinear input and mixed sign.
    mix=p.correct(.3*r-.7j*r,"full")
    wt=p.E
    ratio=lambda y:norm(y/wt)/norm(net/wt)
    zero=norm(p.correct(0*r,"full"))
    test=ratio(mix-(.3*net-.7*iz))
    split=ratio(z["no_q_to_u"]+z["no_u_to_q"]-z["no_cross"]-net)
    additive=ratio(z["head"]+z["skip"]-net)
    assert zero==0 and max(test,split,additive)<1e-4
    return dict(**base,zero_norm=zero,real_linearity_defect=test,split_defect=split,
          skip_defect=additive,phase_defect=ratio(iz-1j*net),
          q_to_u_fraction=norm((net-z["no_q_to_u"])[:p.nu])/norm(net[:p.nu]),
          u_to_q_fraction=norm((net-z["no_u_to_q"])[p.nu:])/norm(net[p.nu:]),
          independent_matvec_gap=p.mulerr,ref_ru=p.refres[0],ref_rq=p.refres[1])

@torch.inference_mode()
def main():
    t=time.perf_counter()
    torch.set_num_threads(2)
    models=Models(with_don=True)
    direct, common, diag=[],[],[]
    for name in IDS:
        p=Problem(models,name)
        x=p.x0.copy()
        for i in range(max(STAGES)+1):
            r=p.f-p.A@x
            if i in STAGES:
                z={k:p.correct(r,k) for k in METHODS if k!="complex_part"}
                iz=p.correct(1j*r,"full")
                z["complex_part"]=.5*(z["full"]-1j*iz)
                diag.append(diagnostics(p,r,z,iz,{**p.base,"prior_jac":i}))
                for key,v in z.items():
                    row,steps=evaluate(p,i,x,r,v,key)
                    direct.append(row)
                    common.extend(steps)
            x+=.3*r/p.dc
        print(name, round(time.perf_counter()-t,1),flush=True)
        del p
    dump("directions.csv",direct)
    dump("common_step.csv",common)
    dump("linearity.csv",diag)

if __name__=="__main__":
    main()
