"""Static and kinematic terrain contacts, sharing the engine's primitive and convex routines."""
import re


def device(forest=False, m=None):
    from nablaengine.dual import DUAL_DEVICE, RF_DEVICE
    from nablaengine.g1_engine import cylccd, cylinder
    from nablaengine.forest_engine import model_hooks
    # A private CCD instance: terrain need not occur in the model's pair table.
    from nablaengine.terrain import MESH_CAPACITY, MESH_LAYOUT
    iterations = int(m.opt.ccd_iterations) if m is not None else 64
    core = cylccd.instantiate('cycr', 'D64').replace('typedef float flt;', 'typedef double flt;')
    # Share the large polygon and EPA scratch frame between forward and replay.
    core = core.replace('__device__ void cy_pair(', '__device__ __noinline__ void cy_pair(')
    core = core.replace('  f3 ld = rtmul(g.R, dir);', '  f3 ld = rtmul(g.R, dir);' + ELLIPSOID_SUPPORT, 1)
    src = ('#define CY_HAS_MESH 1\n#define CY_NT 1\n#define CY_REC 0\n'
           f'#define CY_NPOLY {MESH_CAPACITY}\n#define CY_NDEG {MESH_CAPACITY}\n'
           f'#define CY_GJK_ITERATIONS {iterations}\n#define CY_EPA_ITERATIONS {iterations}\n'
           '#define CY_CCD_TOLERANCE 1e-10\n' + cylccd.CYREC + core + '\nnamespace cycd = cycr;\n'
           + cylccd.GLOBAL.replace('@CSINK@', '').replace('RF', 'D64') + cylinder.DEVICE)
    # Redirect this instance only. Model mesh constants can coexist in the same unit.
    for key, _, _ in MESH_LAYOUT:
        src = re.sub(rf'\b{key}\b', 'g_ter.' + key, src)
    src = double_dual() + SINK + src.replace('CSink', 'RoundSink')
    src = re.sub(r'\bCY_([A-Z_0-9]+)', r'TCY_\1', src)
    prefix = DUAL_DEVICE + '#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n' + RF_DEVICE + '#endif\n'
    return prefix + 'namespace terrain_ccd {\n' + src + ELLIPSOID + CYL_ANALYTIC + '\n}\n' + 'namespace terrain_cb {\n' + model_hooks.capbox_source() + model_hooks.CB_DIR_VJP + '\n}\n' + CAPSULE + FORWARD.replace('@@CAPSULE@@', CAPSULE_CALL)


ELLIPSOID = r'''
// GJK/EPA identifies the robot feature. In the subspace perpendicular to that
// feature, solve for the closest point of the projected ellipsoid. For shape
// matrix A and offset x, v=(A+lambda I)^-1 x, v' A v=1. A Newton correction
// at the root differentiates this constraint implicitly, avoiding derivatives
// of the nearly coincident support points of a converged smooth GJK simplex.
__device__ __noinline__ bool ellipsoid_feature(int gt, const float* p, const float* q, const float* sz,
    const float* b, const float* n, float depth, int j, D64& dist, D64* pos, D64* normal) {
  float rf[9], local[3];
  quat2mat(q,rf);
  mtv3(rf,n,local);
  D64 R[9], offset[3], T[9], x[3], A[9];
  double radius=gt==3 ? 0. : sz[0];
  bool fixed[3];
  for(int i=0;i<3;i++) {
    offset[i]=D64(double(p[i])-b[i],j==i);
    float col[3]={rf[i],rf[3+i],rf[6+i]}, axis[3]={0,0,0}, dc[3];
    if(j>=3) axis[j-3]=1.f;
    cross(axis,col,dc);
    for(int k=0;k<3;k++) R[3*k+i]=D64(col[k],dc[k]);
    fixed[i]=(gt==1 || (gt==2 && i!=2) || fabsf(local[i])>1e-6f);
  }
  t_mtv3(R,offset,x);
  for(int i=0;i<3;i++) {
    double extent=gt==3 ? sz[i] : (gt==2 && i==2 ? sz[1] : 0.);
    x[i]=fixed[i] ? x[i]+(local[i]<0.f ? extent : -extent) : D64(0.);
    for(int k=0;k<3;k++) {
      T[3*i+k]=D64(0.);
      for(int l=0;l<3;l++) T[3*i+k]+=R[3*l+i]*b[3+3*l+k];
      T[3*i+k]*=b[12+k];
    }
  }
  double support2=0.;
  for(int i=0;i<3;i++) for(int k=0;k<3;k++) {
    A[3*i+k]=fixed[i] && fixed[k] ? t_dot3(T+3*i,T+3*k) : D64(0.);
    support2+=local[i]*A[3*i+k].v*local[k];
  }
  if(!(support2>1e-28)) return false;
  D64 lambda((depth+radius)*sqrt(support2)), v[3];
  for(int it=0;it<6;it++) {
    // Symmetric inverse by cofactors, with identity on excluded dimensions.
    D64 a=fixed[0]?A[0]+lambda:D64(1.), e=fixed[1]?A[4]+lambda:D64(1.);
    D64 h=fixed[2]?A[8]+lambda:D64(1.), c=A[1], f=A[2], g=A[5];
    D64 inv[9]={e*h-g*g,f*g-c*h,c*g-e*f,
                f*g-c*h,a*h-f*f,c*f-a*g,
                c*g-e*f,c*f-a*g,a*e-c*c};
    D64 det=a*inv[0]+c*inv[1]+f*inv[2];
    if(!(fabs(det.v)>1e-40)) return false;
    for(int k=0;k<9;k++) inv[k]/=det;
    D64 y[3], u[3];
    t_mv3(inv,x,v);
    t_mv3(A,v,y);
    t_mv3(inv,v,u);
    D64 residual=t_dot3(v,y)-1., denom=2.*t_dot3(y,u);
    if(it==5) { if(!(fabs(residual.v)<1e-8)) return false; break; }
    if(!(fabs(denom.v)>1e-20)) return false;
    lambda+=residual/denom;
  }
  D64 norm=t_sqrt(t_dot3(v,v));
  if(!(norm.v>1e-15)) return false;
  dist=lambda*norm-radius;
  D64 scaled[3], point[3];
  t_mtv3(T,v,scaled);
  t_mv3(T,scaled,point);
  t_mv3(R,v,normal);
  t_mv3(R,point,pos);
  double alignment=0.;
  for(int i=0;i<3;i++) {
    normal[i]/=norm;
    pos[i]+=D64(b[i])+.5*dist*normal[i];
    alignment+=normal[i].v*n[i];
  }
  return alignment>.99 && dist.v<0.;
}
'''

ELLIPSOID_SUPPORT = r'''
  if (g.type == 7) {
    // Maximise d.x on x = diag(r) u, |u| = 1.
    f3 u = nz3(mk3(g.size.x*ld.x, g.size.y*ld.y, g.size.z*ld.z));
    sp.point = rmul(g.R, mk3(g.size.x*u.x, g.size.y*u.y, g.size.z*u.z)) + g.pos;
    return sp;
  }
'''

FORWARD = r'''
__device__ const float* terrain_round_row(int e, int* type) {
  int i = e - int(g_ter.grid[5]) - int(g_ter.grid[6]);
  if (i < int(g_ter.grid[7])) { *type=2; return g_ter.cap+19*i; }
  i -= int(g_ter.grid[7]);
  if (i < int(g_ter.grid[8])) { *type=5; return g_ter.cyl+19*i; }
  i -= int(g_ter.grid[8]);
  if (i < int(g_ter.grid[9])) { *type=1; return g_ter.spheres+19*i; }
  i -= int(g_ter.grid[9]);
  if (i < int(g_ter.grid[10])) { *type=7; return g_ter.ellipsoids+19*i; }
  *type=6; return g_ter.meshes+19*(i-int(g_ter.grid[10]));
}
// Slot size encoding in terrain.py. Positive half extents retain the box ABI.
__device__ int terrain_object_type(const float* o) {
  return o[14]<0.f ? int(-o[14]) : (o[13]<0.f ? 7 : 3);
}
__device__ bool terrain_is_box(int e) {
  return e>=OBJ_E0 ? terrain_object_type(ter_box(e))==3 : g_ter.grid && e<int(g_ter.grid[5]);
}
// Recover the quaternion from the current substep matrix. Select the largest
// component to keep the conversion stable through half turns.
__device__ void terrain_quat(const float* R, float* q) {
  const float trace=R[0]+R[4]+R[8];
  int i=R[0]>R[4]?0:1;
  if(R[8]>R[4*i]) i=2;
  if(trace>R[4*i]) {
    q[0]=1.f+trace; q[1]=R[7]-R[5]; q[2]=R[2]-R[6]; q[3]=R[3]-R[1];
  } else {
    int j=(i+1)%3, k=(i+2)%3;
    q[0]=R[3*k+j]-R[3*j+k];
    q[1+i]=1.f+2.f*R[4*i]-trace;
    q[1+j]=R[3*i+j]+R[3*j+i];
    q[1+k]=R[3*i+k]+R[3*k+i];
  }
  float inv=rsqrtf(q[0]*q[0]+dot3(q+1,q+1));
  for(int k=0;k<4;k++) q[k]*=inv;
}
// Decode only candidate slots. Static rows already include a cached quaternion.
__device__ const float* terrain_contact_row(int e, int* type, float* row) {
#if TERRAIN_NOBJ > 0
  if(e>=OBJ_E0) {
    const float* o=ter_box(e);
    *type=terrain_object_type(o);
    for(int i=0;i<13;i++) row[i]=o[i];
    row[13]=fabsf(o[13]);
    row[14]=*type==7 ? o[14] : 0.f;
    if(*type==6) { row[12]=g_ter.grid[13+int(o[13])]; row[13]=0.f; }
    terrain_quat(row+3,row+15);
    return row;
  }
#endif
  return terrain_round_row(e,type);
}
__device__ int terrain_mesh_index(int e, const float* b) {
  return e>=OBJ_E0 ? int(ter_box(e)[13]) : int((b-g_ter.meshes)/19);
}
// MuJoCo orders sphere and capsule before ellipsoid/cylinder, box before mesh.
__device__ bool terrain_flip(int gt, int tt) {
  return tt == 6 || (gt < tt && gt != 3);
}
__device__ void terrain_round_contacts(int gt, const float* p, const float* q, const float* sz,
                                      int e, terrain_ccd::RoundSink& o) {
  int tt; float row[19]; const float* b=terrain_contact_row(e,&tt,row);
  if(gt==2 && sz[1]<=1e-12f)gt=1;
  o.n = 0; o.unsupported = 0;
  @@CAPSULE@@
  if (tt == 5 && gt == 1) {
    float axis[3] = {b[5], b[8], b[11]}, d, pos[3], n[3], fr[9];
    terrain_ccd::cyl_sphere(p, sz[0], b, axis, b[12], b[13], &d, pos, n);
    for (int k=0;k<3;k++) n[k] = -n[k];
    make_frame(n, fr);
    if (d < 0.f) add_contact(o, 0, 0, d, pos, fr);
    return;
  }
  if(tt==5 && (gt==2 || gt==3)) {
    terrain_ccd::D64 P[3],A[3],R[9],D[8],X[24],N[24];
    float rf[9];quat2mat(q,rf);
    for(int k=0;k<3;k++){P[k]=terrain_ccd::D64(p[k]);A[k]=terrain_ccd::D64(rf[3*k+2]);}
    for(int k=0;k<9;k++)R[k]=terrain_ccd::D64(rf[k]);
    int count=gt==2?terrain_ccd::cyl_capsule_t(P,A,sz,b,D,X,N):terrain_ccd::cyl_box_cap_t(P,R,sz,b,D,X,N);
    if(count>=0) {
      for(int i=0;i<count;i++)if(D[i].v<0.) {
        float pos[3],n[3],fr[9];for(int k=0;k<3;k++){pos[k]=float(X[3*i+k].v);n[k]=float(N[3*i+k].v);}
        make_frame(n,fr);add_contact(o,0,i,float(D[i].v),pos,fr);
      }
      return;
    }
  }
  const bool flip = terrain_flip(gt,tt);
  int mi=tt==6 ? terrain_mesh_index(e,b) : 0;
  if (flip) terrain_ccd::cyc_pair_r(gt, 0, p, q, sz, tt, mi, b, b+15, b+12, o);
  else terrain_ccd::cyc_pair_r(tt, mi, b, b+15, b+12, gt, 0, p, q, sz, o);
  if (flip) for (int i=0;i<o.n;i++) {
    float n[3]; for (int k=0;k<3;k++) n[k]=-o.fr[i][k];
    make_frame(n, o.fr[i]);
  }
  if (tt==7 && o.n==1) {
    terrain_ccd::D64 d, x[3], n[3];
    if(terrain_ccd::ellipsoid_feature(gt,p,q,sz,b,o.fr[0],o.dist[0],-1,d,x,n)) {
      float axis[3];
      o.dist[0]=float(d.v);
      for(int k=0;k<3;k++) {o.pos[0][k]=float(x[k].v);axis[k]=float(n[k].v);}
      make_frame(axis,o.fr[0]);
    }
  }
}
template<class S>
__device__ void terrain_round(S& s, int pair, int g, int e) {
  int tt;
  const float* b;
  float rb;
#if TERRAIN_NOBJ > 0
  if(e>=OBJ_E0) {
    b=ter_box(e);
    tt=terrain_object_type(b);
    if(tt==6) {
      // Validate before any template access, including when no terrain is uploaded.
      if(!g_ter.grid || !(b[13]>=0.f && b[13]<g_ter.grid[12]) || b[13]!=floorf(b[13])) {
        atomicOr(&s.unsupported,4); return;
      }
      rb=g_ter.grid[13+int(b[13])];
    } else if(tt==7) rb=sqrtf(dot3(b+12,b+12));
    else if(tt==1 || tt==2 || tt==5) rb=b[12]+b[13];
    else { atomicOr(&s.unsupported,4); return; }
  } else
#endif
  {
    b=terrain_round_row(e,&tt);
    rb=(tt==6 || tt==7) ? sqrtf(dot3(b+12,b+12)) : b[12]+b[13];
  }
  rb+=c_grbound[g];
  float dif[3]; for (int k=0;k<3;k++) dif[k]=s.gx[g][k]-b[k];
  if (dot3(dif,dif)>rb*rb) return;
  terrain_ccd::RoundSink o;
  terrain_round_contacts(c_gtype[g], s.gx[g], s.gq[g], c_gsize+3*g, e, o);
  for (int i=0;i<o.n;i++) add_contact(s, pair, (e<<8)|o.slot[i], o.dist[i], o.pos[i], o.fr[i]);
  if(o.unsupported) atomicOr(&s.unsupported,o.unsupported);
}
// Exact ray intersections: lateral quadratic, then flat caps or spherical ends.
__device__ float terrain_round_ray(int e, const float* p, const float* v, float* normal) {
  int tt; const float* b=terrain_round_row(e,&tt);
  float delta[3], x[3], d[3], bn[3]={0,0,0}, best=-1.f;
  for(int k=0;k<3;k++) delta[k]=p[k]-b[k];
  mtv3(b+3,delta,x); mtv3(b+3,v,d);
  if (tt==6) {
    // Clip the ray to the outward half-spaces of the collision hull.
    int m=g_ter.c_gmesh[terrain_mesh_index(e,b)], pa=g_ter.c_mpadr[m];
    float lo=-1e30f, hi=1e30f;
    int enter=-1, leave=-1;
    for(int i=pa; i<pa+g_ter.c_mpnum[m]; i++) {
      const float* n=g_ter.c_mpnorm+3*i;
      int vi=g_ter.c_mvadr[m]+g_ter.c_mpvert[g_ter.c_mpvadr[i]];
      const float* a=g_ter.c_mvert+3*vi;
      float gap=dot3(n,a)-dot3(n,x), den=dot3(n,d);
      if(fabsf(den)<1e-15f) { if(gap<0.f) return -1.f; continue; }
      float t=gap/den;
      if(den<0.f && t>lo) {lo=t;enter=i;}
      if(den>0.f && t<hi) {hi=t;leave=i;}
      if(lo>hi) return -1.f;
    }
    int face=lo>=0.f?enter:leave;
    if(face<0 || hi<0.f) return -1.f;
    mv3(b+3,g_ter.c_mpnorm+3*face,normal);
    return lo>=0.f?lo:hi;
  }
  if (tt==1 || tt==7) {
    double A=0., B=0., C=-1., scale[3];
    for(int k=0;k<3;k++) {
      double r=b[tt==1?12:12+k];
      if(!(r>0.)) return -1.f;
      scale[k]=1./(r*r);
      A+=scale[k]*d[k]*d[k]; B+=scale[k]*x[k]*d[k]; C+=scale[k]*x[k]*x[k];
    }
    double disc=B*B-A*C;
    if(A<=1e-30 || disc<0.) return -1.f;
    double t=(-B-sqrt(disc))/A;
    if(t<0.) t=(-B+sqrt(disc))/A;
    if(t<0.) return -1.f;
    double norm=0.;
    for(int k=0;k<3;k++) {scale[k]*=x[k]+t*d[k]; norm+=scale[k]*scale[k];}
    if(norm<=1e-30) return -1.f;
    for(int k=0;k<3;k++) bn[k]=float(scale[k]/sqrt(norm));
    mv3(b+3,bn,normal);
    return float(t);
  }
  float r=b[12], h=b[13], A=d[0]*d[0]+d[1]*d[1], B=x[0]*d[0]+x[1]*d[1];
  float C=x[0]*x[0]+x[1]*x[1]-r*r, disc=B*B-A*C;
  if(A>1e-20f && disc>=0.f) for(int sign=-1;sign<=1;sign+=2) {
    float t=(-B+sign*sqrtf(disc))/A, z=x[2]+t*d[2];
    if(t>=0.f && fabsf(z)<=h && (best<0.f || t<best)) {
      best=t; bn[0]=(x[0]+t*d[0])/r; bn[1]=(x[1]+t*d[1])/r; bn[2]=0.f;
    }
  }
  for(int sign=-1;sign<=1;sign+=2) {
    if(tt==5) {
      if(fabsf(d[2])<1e-20f) continue;
      float t=(sign*h-x[2])/d[2], a=x[0]+t*d[0], c=x[1]+t*d[1];
      if(t>=0.f && a*a+c*c<=r*r && (best<0.f || t<best)) {best=t; bn[0]=bn[1]=0.f; bn[2]=float(sign);}
    } else {
      float z=x[2]-sign*h, aa=dot3(d,d), bb=B+z*d[2], cc=C+z*z, dd=bb*bb-aa*cc;
      if(aa<=1e-20f || dd<0.f) continue;
      for(int s=-1;s<=1;s+=2) {
        float t=(-bb+s*sqrtf(dd))/aa;
        if(t>=0.f && sign*(x[2]+t*d[2])>=h && (best<0.f || t<best)) {
          best=t; bn[0]=(x[0]+t*d[0])/r; bn[1]=(x[1]+t*d[1])/r; bn[2]=(z+t*d[2])/r;
        }
      }
    }
  }
  mv3(b+3,bn,normal); return best;
}
'''


def adjoint():
    from nablaengine.g1_engine import cylccd
    code = cylccd.ADJ_FN.replace('int cyc_adj(int t1,', 'int cyc_adj(int e, int t1,')
    code = code.replace('const int g1 = (int)(s1 - c_gsize) / 3, g2 = (int)(s2 - c_gsize) / 3;',
                                 'const int g1 = t1 == 6 ? terrain_mesh_index(e, p1) : 0, g2 = t2 == 6 ? terrain_mesh_index(e, p2) : 0;')
    code = code.replace('CSink', 'RoundSink').replace('D1', 'D64')
    code = re.sub(r'\bCY_([A-Z_0-9]+)', r'TCY_\1', code)
    return 'namespace terrain_ccd {\n' + code + '\n}\n' + ADJOINT


ADJOINT = r'''
__device__ int adj_terrain_round(int e, int slot, int gt, const float* sz, const float* p,
                                const float* q, float* dist, float* pos, float* fr,
                                float* nu, const float* cot, float* gb) {
  int tt; float row[19]; const float* b=terrain_contact_row(e,&tt,row);
  if(gt==2 && sz[1]<=1e-12f)gt=1;
  terrain_ccd::RoundSink o; terrain_round_contacts(gt,p,q,sz,e,o);
  int ci=-1; for(int i=0;i<o.n;i++) if(o.slot[i]==slot) ci=i;
  if(ci<0) return -1;
  *dist=o.dist[ci];
  for(int k=0;k<3;k++) pos[k]=o.pos[ci][k];
  for(int k=0;k<9;k++) fr[k]=o.fr[ci][k];
  *nu=__int_as_float(0x7f800000);
  int br=(-.5f<fr[1] && fr[1]<.5f)?0:ADJ_BR_FRAME_Z;
  if(!cot) return br;
  for(int k=0;k<12;k++) gb[k]=0.f;
  if(tt==7) {
    float nb[3]; make_frame_vjp(fr,cot+4,nb);
    bool solved=true;
    for(int j=0;j<6;j++) {
      terrain_ccd::D64 d,x[3],n[3];
      if(!terrain_ccd::ellipsoid_feature(gt,p,q,sz,b,fr,*dist,j,d,x,n)) {solved=false;break;}
      double value=cot[0]*d.d;
      for(int k=0;k<3;k++) value+=cot[k+1]*x[k].d+nb[k]*n[k].d;
      gb[6+j]=float(value);
    }
    if(solved) return br;
  }
  if((tt==1 || tt==2) && gt==3) {
    float R[9], axis[3]={b[5],b[8],b[11]}, nb[3];
    quat2mat(q,R); make_frame_vjp(fr,cot+4,nb);
    for(int j=0;j<6;j++) gb[6+j]=terrain_cb::cb_dir_vjp(b[13]<=1e-12f?1:2,slot,6+j,b,axis,b+12,p,R,sz,cot,nb);
    return br;
  }
  if(tt==1 || (tt==2 && b[13]<=1e-12f)) {
    float temp[12];
    int result=adj_contact_geom(1,gt,slot,b,b+15,b+12,p,q,sz,dist,pos,fr,nu,cot,temp);
    for(int j=0;j<6;j++)gb[6+j]=temp[6+j];
    return result;
  }
  if(tt==5 && gt==1) {
    float nb[3]; make_frame_vjp(fr,cot+4,nb);
    for(int j=0;j<3;j++) {
      D1 S[3], C[3], A[3], dd, pp[3], nn[3];
      for(int k=0;k<3;k++){ S[k]=D1(p[k],k==j?1.f:0.f); C[k]=D1(b[k]); A[k]=D1(b[5+3*k]); }
      terrain_ccd::cyl_sphere_t<D1>(S,D1(sz[0]),C,A,D1(b[12]),D1(b[13]),&dd,pp,nn);
      float v=cot[0]*dd.d;
      for(int k=0;k<3;k++) v+=cot[k+1]*pp[k].d-nb[k]*nn[k].d;
      gb[6+j]=v;
    }
    return br;
  }
  if(tt==5 && (gt==2 || gt==3)) {
    float rf[9],nb[3];quat2mat(q,rf);make_frame_vjp(fr,cot+4,nb);
    bool analytic=true;
    for(int j=0;j<6;j++) {
      terrain_ccd::D64 P[3],A[3],R[9],D[8],X[24],N[24];
      float ea[3]={0,0,0};ea[j%3]=1.f;
      for(int k=0;k<3;k++)P[k]=terrain_ccd::D64(p[k],j==k?1.:0.);
      for(int c=0;c<3;c++) {
        float col[3]={rf[c],rf[3+c],rf[6+c]},dc[3];cross(ea,col,dc);
        for(int k=0;k<3;k++)R[3*k+c]=terrain_ccd::D64(rf[3*k+c],j>=3?dc[k]:0.);
      }
      for(int k=0;k<3;k++)A[k]=R[3*k+2];
      int count=gt==2?terrain_ccd::cyl_capsule_t(P,A,sz,b,D,X,N):terrain_ccd::cyl_box_cap_t(P,R,sz,b,D,X,N);
      if(count<0){analytic=false;break;}
      if(slot>=count)return -1;
      double v=cot[0]*D[slot].d;
      for(int k=0;k<3;k++)v+=cot[1+k]*X[3*slot+k].d+nb[k]*N[3*slot+k].d;
      gb[6+j]=float(v);
    }
    if(analytic)return br;
  }
  const bool flip=terrain_flip(gt,tt);
  float cc[13], out[12], dd, pp[3], ff[9];
  for(int k=0;k<13;k++) cc[k]=cot[k];
  if(flip) {
    float nb[3]; make_frame_vjp(fr,cot+4,nb);
    for(int k=4;k<13;k++) cc[k]=0.f;
    for(int k=0;k<3;k++) cc[4+k]=-nb[k];
#if TERRAIN_FOREST_CAPSULE
    if(tt==2) adj_contact_geom(gt,tt,slot,p,q,sz,b,b+15,b+12,&dd,pp,ff,nu,cc,out);
    else
#endif
    terrain_ccd::cyc_adj(e,gt,p,q,sz,tt,b,b+15,b+12,slot,cc,out,&dd,pp,ff,nullptr);
  } else {
#if TERRAIN_FOREST_CAPSULE
    if(tt==2) adj_contact_geom(tt,gt,slot,b,b+15,b+12,p,q,sz,&dd,pp,ff,nu,cc,out);
    else
#endif
    terrain_ccd::cyc_adj(e,tt,b,b+15,b+12,gt,p,q,sz,slot,cc,out,&dd,pp,ff,nullptr);
  }
  for(int k=0;k<6;k++) gb[6+k]=out[(flip?0:6)+k];
  return br;
}
'''


CAPSULE = r'''// The existing sphere-capsule, capsule-capsule and capsule-box narrow phases.
#define TERRAIN_FOREST_CAPSULE 1
__device__ void terrain_capsule_contacts(int gt, const float* p, const float* q, const float* sz,
                                         const float* b, terrain_ccd::RoundSink& o) {
  if(gt==1) {
    float axis[3]={b[5],b[8],b[11]}, a[3],ab[3],ap[3],gam,t,pt[3],d,pos[3],n[3],fr[9];
    if(b[13]==0.f) {for(int k=0;k<3;k++)pt[k]=b[k];}
    else segment_point(p,b,axis,b[13],a,ab,ap,&gam,&t,pt);
    sphere_sphere(pt,b[12],p,sz[0],&d,pos,n);
    make_frame(n,fr); if(d<0.f) add_contact(o,0,0,d,pos,fr);
  } else if(gt==2 && b[13]<=1e-12f) {
    float axis[3],a[3],ab[3],ap[3],gam,t,pt[3],d,pos[3],n[3],fr[9];zaxis_rn(q,axis);
    segment_point(b,p,axis,sz[1],a,ab,ap,&gam,&t,pt);
    sphere_sphere(b,b[12],pt,sz[0],&d,pos,n);make_frame(n,fr);
    if(d<0.f)add_contact(o,0,0,d,pos,fr);
  } else if(gt==2) {
    CapCap cc; capcap_setup(b,b+15,b[13],p,q,sz[1],cc);
    float d,pos[3],n[3],fr[9],x1,x2,raw; bool f1,f2;
    int count=0;
    for(int i=0;i<(fabsf(cc.det)>=1e-15f?1:4) && count<2;i++) {
      if(fabsf(cc.det)>=1e-15f) capcap_params(cc,&x1,&x2,&f1,&f2,&raw);
      else capcap_candidate(cc,i,&x1,&x2,&f1,&f2,&raw);
      capcap_core(b,p,cc,x1,x2,b[12],sz[0],&d,pos,n);
      if(d<=0.f) count++;
      make_frame(n,fr); if(d<0.f) add_contact(o,0,i,d,pos,fr);
    }
  } else if(gt==3) {
    float axis[3]={b[5],b[8],b[11]}, R[9]; quat2mat(q,R);
    terrain_cb::cb_contacts(o,0,b[13]<=1e-12f?1:2,b,axis,b+12,p,R,sz);
  }
}
'''
CAPSULE_CALL = 'if(tt==1 || tt==2) { terrain_capsule_contacts(gt,p,q,sz,b,o); return; }'


SINK = r'''
struct RoundSink {
  int n, unsupported;
  int slot[8]; float dist[8], pos[8][3], fr[8][9];
};
__device__ bool add_contact(RoundSink& o, int pair, int slot, float dist, const float* pos, const float* fr) {
  if(o.n>=8) {o.unsupported|=4;return false;}
  int i=o.n++; o.slot[i]=slot;o.dist[i]=dist;
  for(int k=0;k<3;k++) o.pos[i][k]=pos[k];
  for(int k=0;k<9;k++) o.fr[i][k]=fr[k];
  return true;
}
__device__ void flag_unsupported(RoundSink& o,int bits) {o.unsupported|=bits;}
'''


def double_dual():
    """Double arithmetic for curved GJK/EPA features and their directional derivatives."""
    from nablaengine.dual import DUAL_DEVICE
    body = DUAL_DEVICE[DUAL_DEVICE.index('struct D1'):DUAL_DEVICE.index('// the math')]
    body = body.replace('D1', 'D64').replace('float', 'double')
    for a,b in [('__fadd_rn','__dadd_rn'),('__fsub_rn','__dsub_rn'),('__fmul_rn','__dmul_rn'),('__fdiv_rn','__ddiv_rn')]:
        body=body.replace(a,b)
    for divisor in ("b.v", "b"):
        pattern = f"return D64(__ddiv_rn(a.v, {divisor})"
        body = body.replace(pattern, f"if ({divisor} == 0.) return D64(0.); " + pattern)
    body = body.replace("return D64(__ddiv_rn(a, b.v)", "if (b.v == 0.) return D64(0.); return D64(__ddiv_rn(a, b.v)")
    return body + r'''
using ::t_fabs; using ::t_sqrt; using ::t_fmin; using ::t_fmax;
__device__ D64 t_fabs(D64 a) {return a.v<0?-a:a;}
__device__ D64 t_sqrt(D64 a) {double r=sqrt(fmax(0.,a.v));return D64(r,r>0?.5*a.d/r:0.);}
__device__ D64 t_fmin(D64 a,D64 b) {return b.v<a.v?b:a;}
__device__ D64 t_fmax(D64 a,D64 b) {return b.v>a.v?b:a;}
'''

CYL_ANALYTIC = r'''
__device__ double round_value(double x) {return x;}
__device__ double round_value(D64 x) {return x.v;}
// Exact segment minimization of the cylinder signed distance. The final Newton
// correction differentiates the stationary point implicitly; bisection only
// chooses its value and active feature. Endpoints retain their exact derivative.
template<class T>
__device__ int cyl_capsule_t(const T* p,const T* a,const float* sz,const float* b,
                             T* dist,T* pos,T* normal) {
  T c[3],z[3],v[3],ar[3],vr[3];
  for(int k=0;k<3;k++){c[k]=T(b[k]);z[k]=T(b[5+3*k]);v[k]=p[k]-c[k];}
  T az=cyl_dot(a,z),vz=cyl_dot(v,z);
  // A capsule nearly parallel to a cap has an edge/face contact manifold.
  // Let CCD clip that edge against the cap with its own alignment tolerance
  // and replay the same manifold in the adjoint. Minimizing signed distance
  // alone selects one endpoint on any tilt and loses the second contact.
  if(fabs(round_value(az))<CV_EDGE_TOL && fabs(round_value(vz))>=b[13])return -1;
  for(int k=0;k<3;k++){ar[k]=a[k]-az*z[k];vr[k]=v[k]-vz*z[k];}
  T aa=cyl_dot(ar,ar),bb=cyl_dot(ar,vr),cc=cyl_dot(vr,vr)-T(b[12]*b[12]);
  T ts[2];int count=1;double hl=sz[1];
  if(round_value(aa)<1e-14 && fabs(round_value(az))>1e-7 && round_value(cc)>0.) {
    T t0=(T(-b[13])-vz)/az,t1=(T(b[13])-vz)/az;
    ts[0]=t_fmax(T(-hl),t_fmin(t0,t1));ts[1]=t_fmin(T(hl),t_fmax(t0,t1));
    if(ts[1]>ts[0]) count=2;else count=0;
  } else count=0;
  if(!count) {
    double P[3],A[3],C[3],Z[3],SP[3],dd,pp[3],nn[3];
    for(int k=0;k<3;k++){P[k]=round_value(p[k]);A[k]=round_value(a[k]);C[k]=b[k];Z[k]=b[5+3*k];}
    double lo=-hl,hi=hl,fl=0.,fh=0.;
    for(int end=0;end<2;end++) {
      for(int k=0;k<3;k++)SP[k]=P[k]+(end?hi:lo)*A[k];
      cyl_sphere_t<double>(SP,double(sz[0]),C,Z,double(b[12]),double(b[13]),&dd,pp,nn);
      double f=-cyl_dot(nn,A);if(end)fh=f;else fl=f;
    }
    bool interior=fl<0. && fh>0.;
    double t=fl>=0.?lo:hi;
    if(interior) {
      for(int it=0;it<60;it++) {
        t=.5*(lo+hi);for(int k=0;k<3;k++)SP[k]=P[k]+t*A[k];
        cyl_sphere_t<double>(SP,double(sz[0]),C,Z,double(b[12]),double(b[13]),&dd,pp,nn);
        if(-cyl_dot(nn,A)>0.)hi=t;else lo=t;
      }
      t=.5*(lo+hi);
    }
    ts[0]=T(t);count=1;
    if(interior) {
      D64 S[3],center_dual[3],ZD[3],DD,PP[3],NN[3];
      for(int k=0;k<3;k++){S[k]=D64(P[k]+t*A[k],A[k]);center_dual[k]=D64(C[k]);ZD[k]=D64(Z[k]);}
      cyl_sphere_t<D64>(S,D64(sz[0]),center_dual,ZD,D64(b[12]),D64(b[13]),&DD,PP,NN);
      double denom=0.;for(int k=0;k<3;k++)denom-=NN[k].d*A[k];
      if(denom>1e-12) {
        T sp[3],d,pt[3],n[3];for(int k=0;k<3;k++)sp[k]=p[k]+ts[0]*a[k];
        cyl_sphere_t<T>(sp,T(sz[0]),c,z,T(b[12]),T(b[13]),&d,pt,n);
        ts[0]=ts[0]+cyl_dot(n,a)/T(denom);
      }
    }
  }
  for(int i=0;i<count;i++) {
    T sp[3],n[3];for(int k=0;k<3;k++)sp[k]=p[k]+ts[i]*a[k];
    cyl_sphere_t<T>(sp,T(sz[0]),c,z,T(b[12]),T(b[13]),dist+i,pos+3*i,n);
    for(int k=0;k<3;k++)normal[3*i+k]=-n[k];
  }
  return count;
}
// A box support feature entirely inside a flat cap: exact plane contacts,
// including the two vertices of a tilted support edge (no polygonal rim).
template<class T>
__device__ int cyl_box_cap_t(const T* p,const T* R,const float* sz,const float* b,
                             T* dist,T* pos,T* normal) {
  T z[3],v[3];for(int k=0;k<3;k++){z[k]=T(b[5+3*k]);v[k]=p[k]-T(b[k]);}
  T vz=cyl_dot(v,z);if(t_fabs(vz)<T(b[13]))return -1;
  T sg=vz>T(0.)?T(1.):T(-1.);for(int k=0;k<3;k++)z[k]=z[k]*sg;
  T local[3];t_mtv3(R,z,local);
  int count=0;
  for(int mask=0;mask<8;mask++) {
    bool support=true;
    for(int k=0;k<3;k++)if(fabs(round_value(local[k]))>1e-7 && ((mask>>k)&1)!=(round_value(local[k])<0.))support=false;
    if(!support)continue;
    T vertex[3],lv[3];for(int k=0;k<3;k++)lv[k]=T(((mask>>k)&1)?sz[k]:-sz[k]);
    t_mv3(R,lv,vertex);for(int k=0;k<3;k++){vertex[k]=vertex[k]+p[k];v[k]=vertex[k]-T(b[k]);}
    T h=cyl_dot(v,z),rad2=cyl_dot(v,v)-h*h;
    if(rad2>T(b[12]*b[12]-1e-8f))return -1;
    dist[count]=h-T(b[13]);
    for(int k=0;k<3;k++){pos[3*count+k]=vertex[k]-z[k]*dist[count]*T(.5);normal[3*count+k]=z[k];}
    count++;
  }
  return count;
}
'''
