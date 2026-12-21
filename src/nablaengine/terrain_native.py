"""Static and kinematic terrain contacts, sharing the engine's primitive and convex routines."""
import re


def device(forest=False, m=None):
    from nablaengine.dual import DUAL_DEVICE, RF_DEVICE, dn_device
    from nablaengine.g1_engine import cylccd, cylinder
    from nablaengine.forest_engine import model_hooks
    # A private CCD instance: terrain need not occur in the model's pair table.
    from nablaengine.terrain import MESH_CAPACITY, MESH_LAYOUT
    iterations = int(m.opt.ccd_iterations) if m is not None else 64
    tolerance = float(m.opt.ccd_tolerance) if m is not None else 1e-6
    # One DN pass for all six robot tangents, independent of DK_CCD_NT on model pairs.
    # Keep the large EPA and clipping routines out of line. Inlining all
    # their support queries and simplex subproblems overwhelms ptxas on DN.
    common = ('cv_epa_c', 'cy_multicontact', 'cy_polygon_clip', 'polytope3', 'cv_support', 'attach_face')
    dual = common + ('S1D', 'S2D', 'S3D', 'cy_box_face', 'cy_cylinder_face', 'cy_vertex',
                     'cy_box_normals', 'cy_box_edge_normals', 'epa_witness', 'ray_triangle', 'epa_support')
    core = (cylccd.instantiate('cycr', 'RF', common, split_mesh=True)
            + cylccd.instantiate('cycd', 'DN', dual, split_mesh=True))
    anchor = '  f3 ld = rtmul(g.R, dir);'
    if core.count(anchor) != 2:
        raise RuntimeError('cylccd: missing support direction')
    core = core.replace(anchor, anchor + ELLIPSOID_SUPPORT)
    src = ('#define CY_HAS_MESH 1\n#define CY_NT 6\n#define CY_REC 1\n'
           f'#define CY_NPOLY {MESH_CAPACITY}\n#define CY_NDEG {MESH_CAPACITY}\n'
           f'#define CY_GJK_ITERATIONS {iterations}\n#define CY_EPA_ITERATIONS {iterations}\n'
           f'#define CY_CCD_TOLERANCE {tolerance:.9g}f\n' + cylccd.CYREC
           + '#define DN_K CY_NT\n' + dn_device((6,)) + core
           + cylccd.GLOBAL.replace('@CSINK@', '') + cylinder.DEVICE)
    # ADL also sees model-pair helpers in the enclosing namespace for RF
    # and D1. Qualify these calls when the model itself contains cylinders.
    src = src.replace('cyc_geom<RF>', 'terrain_ccd::cyc_geom<RF>')
    src = src.replace('cyc_cgeom<cycr::', 'terrain_ccd::cyc_cgeom<cycr::')
    src = src.replace('cyl_const', 'terrain_const')
    src = src.replace('cyl_dot', 'terrain_dot').replace('cyl_safe_div', 'terrain_safe_div')
    src = src.replace('DN_K', 'TCY_NT_WIDTH').replace('DK_DN_DEVICE', 'DK_TERRAIN_DN_DEVICE')
    src = src.replace('DN_SIGNED_TANGENTS', 'TCY_SIGNED_TANGENTS')
    # Redirect this instance only. Model mesh constants can coexist in the same unit.
    for key, _, _ in MESH_LAYOUT:
        src = re.sub(rf'\b{key}\b', 'g_ter.' + key, src)
    src = SINK + src.replace('CSink', 'RoundSink')
    src = re.sub(r'\bCY_([A-Z_0-9]+)', r'TCY_\1', src)
    prefix = DUAL_DEVICE + '#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n' + RF_DEVICE + '#endif\n'
    prefix += '__device__ __forceinline__ void make_frame_vjp(const float*, const float*, float*);\n'
    # RF and D1 also find the model's capsule-box templates via ADL.
    cb = model_hooks.capbox_source() + model_hooks.CB_DIR_VJP
    cb = re.sub(r'\b(cb_\w+_t)<', r'terrain_cb::\1<', cb)
    return (prefix + 'namespace terrain_ccd {\n' + src + ELLIPSOID + CYL_ANALYTIC + '\n}\n'
            + 'namespace terrain_cb {\n' + cb + '\n}\n'
            + CAPSULE + FORWARD.replace('@@CAPSULE@@', CAPSULE_CALL))


ELLIPSOID = r'''
// GJK/EPA selects the robot feature. Project onto its fixed axes P in
// robot coordinates R. With C the world ellipsoid shape matrix and
// A=P R' C R P, solve v=(A+lambda I)^-1 x, v' A v=1 on that subspace.
struct EllipsoidHit {
  float inv[9], v[3], h[3], lambda, length;
};

__device__ __forceinline__ void ellipsoid_mul(const float* b, const float* x, float* y) {
  float u[3]; mtv3(b+3,x,u);
  for(int i=0;i<3;i++) u[i]*=b[12+i]*b[12+i];
  mv3(b+3,u,y);
}

__device__ __noinline__ bool ellipsoid_feature(int gt, const float* p, const float* q, const float* sz,
    const float* b, RoundSink& o, EllipsoidHit* save) {
  const float* n=o.fr[0];
  const float radius=gt==3 ? 0.f : sz[0];
  float R[9], local[3], delta[3], offset[3], witness[3], x[3];
  quat2mat(q,R);
  mtv3(R,n,local);
  // The GJK normal may have a residual component along a supporting edge.
  // Use the robot witness to distinguish a free axis from an endpoint.
  for(int k=0;k<3;k++) {
    delta[k]=(o.pos[0][k]-p[k])+(radius+.5f*o.dist[0])*n[k];
    offset[k]=p[k]-b[k];
  }
  mtv3(R,delta,witness);
  mtv3(R,offset,x);
  bool fixed[3];
  float T[9], A[9];
  for(int i=0;i<3;i++) {
    float extent=gt==3 ? sz[i] : (gt==2 && i==2 ? sz[1] : 0.f);
    fixed[i]=fabsf(local[i])>1e-3f || fabsf(witness[i])>=extent-1e-6f;
    x[i]=fixed[i] ? x[i]+(witness[i]>0.f ? extent : -extent) : 0.f;
    for(int k=0;k<3;k++) {
      float t=0.f;
      for(int l=0;l<3;l++) t+=R[3*l+i]*b[3+3*l+k];
      T[3*i+k]=fixed[i] ? t*b[12+k] : 0.f;
    }
  }
  float support2=0.f;
  for(int i=0;i<3;i++) for(int k=0;k<3;k++) {
    A[3*i+k]=dot3(T+3*i,T+3*k);
    support2+=local[i]*A[3*i+k]*local[k];
  }
  if(!(support2>1e-28f)) return false;
  float lambda=(o.dist[0]+radius)*sqrtf(support2), inv[9], v[3], hv[3];
  for(int it=0;it<6;it++) {
    float a=fixed[0]?A[0]+lambda:1.f, e=fixed[1]?A[4]+lambda:1.f;
    float h=fixed[2]?A[8]+lambda:1.f, c=A[1], f=A[2], g=A[5];
    inv[0]=e*h-g*g; inv[1]=inv[3]=f*g-c*h; inv[2]=inv[6]=c*g-e*f;
    inv[4]=a*h-f*f; inv[5]=inv[7]=c*f-a*g; inv[8]=a*e-c*c;
    float det=a*inv[0]+c*inv[1]+f*inv[2];
    if(!(fabsf(det)>1e-35f)) return false;
    float scale=1.f/det;
    for(int k=0;k<9;k++) inv[k]*=scale;
    for(int k=0;k<3;k++) if(!fixed[k]) inv[4*k]=0.f;
    float y[3];
    mv3(inv,x,v); mv3(A,v,y); mv3(inv,y,hv);
    float residual=dot3(v,y)-1.f, denom=2.f*dot3(hv,v);
    if(!(fabsf(denom)>1e-20f)) return false;
    if(fabsf(residual)<5e-7f || it==5) {
      if(!(fabsf(residual)<1e-5f)) return false;
      break;
    }
    lambda+=residual/denom;
  }
  float length=sqrtf(dot3(v,v)), dist=lambda*length-radius;
  if(!(length>1e-15f && dist<0.f)) return false;
  float w[3], normal[3], z[3];
  mv3(R,v,w);
  for(int i=0;i<3;i++) normal[i]=w[i]/length;
  if(!(dot3(normal,n)>.99f)) return false;
  ellipsoid_mul(b,w,z);
  o.dist[0]=dist;
  for(int i=0;i<3;i++) o.pos[0][i]=b[i]+z[i]+.5f*dist*normal[i];
  ::make_frame(normal,o.fr[0]);
  if(save) {
    for(int k=0;k<9;k++) save->inv[k]=inv[k];
    for(int k=0;k<3;k++) { save->v[k]=v[k]; save->h[k]=hv[k]; }
    save->lambda=lambda;
    save->length=length;
  }
  return true;
}

// Reverse the normal N=Rv/|v|, gap D=lambda |v|-radius and midpoint
// b+C Rv+D N/2. The feature and the terrain pose are held fixed.
__device__ __noinline__ void ellipsoid_vjp(const EllipsoidHit& hit, const float* p, const float* q,
    const float* b, float dist, const float* fr, const float* cot, float* gb) {
  const float *v=hit.v, *inv=hit.inv;
  float R[9], w[3], z[3], nb[3], wb[3], vb[3];
  quat2mat(q,R);
  mv3(R,v,w);
  ellipsoid_mul(b,w,z);
  make_frame_vjp(fr,cot+4,nb);
  float db=cot[0]+.5f*dot3(fr,cot+1), il=1.f/hit.length;
  ellipsoid_mul(b,cot+1,wb);
  for(int k=0;k<3;k++) {
    nb[k]+=.5f*dist*cot[k+1];
    wb[k]+=il*nb[k];
  }
  mtv3(R,wb,vb);
  float lb=hit.lambda*db-il*dot3(nb,fr);
  for(int k=0;k<3;k++) vb[k]+=il*lb*v[k];

  // Differentiate (A+lambda I)v=x and v' A v=1 together. Eliminating
  // d(lambda) gives x_bar=g+2 alpha inv A v, A_bar=(alpha v-x_bar)v'.
  // inv is zero on free axes. Reuse h=inv A v and Newton's checked denominator.
  const float* h=hit.h;
  float g[3], xb[3];
  mv3(inv,vb,g);
  float alpha=(hit.length*db-dot3(g,v))/(2.f*dot3(h,v));
  for(int k=0;k<3;k++) xb[k]=g[k]+2.f*alpha*h[k];
  mv3(R,xb,gb+6);

  // Rotate the robot basis about its center, d(Ra)=omega x Ra.
  float cx[3], arm[3], torque[3];
  ellipsoid_mul(b,gb+6,cx);
  for(int k=0;k<3;k++) {
    wb[k]+=2.f*alpha*z[k]-cx[k];
    arm[k]=(p[k]-b[k])-z[k];
  }
  cross(w,wb,torque);
  cross(gb+6,arm,gb+9);
  for(int k=0;k<3;k++) gb[9+k]+=torque[k];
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
#if TERRAIN_HF_NATIVE
// The native contact tape already has an auxiliary word per contact.
// For the inflated GJK path, save the last subdistance input, including
// dropped vertices. Seven bits per pair (mesh vertex and capsule end),
// three for the count. Zero selects the ordinary checked RF replay.
__device__ unsigned terrain_simplex(const terrain_ccd::CyRec& rec) {
  if(rec.kind!=2 || rec.n<1 || rec.n>4) return 0;
  unsigned word=unsigned(rec.n)<<28;  // bits 28..30, never a NaN in float tape storage
  for(int i=0;i<rec.n;i++) {
    if(unsigned(rec.v2[i])>=64) return 0;
    word|=unsigned(rec.v2[i] | (rec.v1[i]==-3 ? 64 : 0)) << (7*i);
  }
  return word;
}
template<class S>
__device__ __forceinline__ int add_contact_aux(S&, int, int, float, const float*, const float*);
#endif
// MuJoCo orders sphere and capsule before ellipsoid/cylinder, box before mesh.
__device__ bool terrain_flip(int gt, int tt) {
  return tt == 6 || (gt < tt && gt != 3);
}
__device__ void terrain_round_contacts(int gt, const float* p, const float* q, const float* sz,
                                      int e, terrain_ccd::RoundSink& o,
                                      terrain_ccd::EllipsoidHit* hit=nullptr) {
  int tt; float row[19]; const float* b=terrain_contact_row(e,&tt,row);
  if(gt==2 && sz[1]<=1e-12f)gt=1;
  o.n = 0; o.unsupported = 0; o.aux = 0;
  @@CAPSULE@@
  if (tt == 5 && gt == 1) {
    float axis[3] = {b[5], b[8], b[11]}, d, pos[3], n[3], fr[9];
    terrain_ccd::cyl_sphere(p, sz[0], b, axis, b[12], b[13], &d, pos, n);
    for (int k=0;k<3;k++) n[k] = -n[k];
    make_frame(n, fr);
    if (d < 0.f) add_contact(o, 0, 0, d, pos, fr);
    return;
  }
  if (tt==5 && gt==2 && terrain_ccd::cyl_capsule(p,q,sz,b,o,-1,nullptr,nullptr,nullptr)) return;
  if (tt==5 && gt==3 && terrain_ccd::cyl_box(p,q,sz,b,o,-1,nullptr,nullptr)) return;
  const bool flip = terrain_flip(gt,tt);
  int mi=tt==6 ? terrain_mesh_index(e,b) : 0;
#if TERRAIN_HF_NATIVE
  if(tt==6 && (gt==1 || gt==2)) {
    terrain_ccd::CyRec rec;
    terrain_ccd::cyc_pair_x(gt,0,p,q,sz,tt,mi,b,b+15,b+12,o,&rec,false);
    if(o.n) o.aux=terrain_simplex(rec);
  } else
#endif
  if (flip) terrain_ccd::cyc_pair_r(gt, 0, p, q, sz, tt, mi, b, b+15, b+12, o);
  else terrain_ccd::cyc_pair_r(tt, mi, b, b+15, b+12, gt, 0, p, q, sz, o);
  if (flip) for (int i=0;i<o.n;i++) {
    float n[3]; for (int k=0;k<3;k++) n[k]=-o.fr[i][k];
    make_frame(n, o.fr[i]);
  }
  if(tt==7 && o.n==1) terrain_ccd::ellipsoid_feature(gt,p,q,sz,b,o,hit);
}
template<class S>
__device__ void terrain_round(S& s, int pair, int g, int e) {
  int tt;
  const float* b;
  float rb;
  int mi=0;
#if TERRAIN_NOBJ > 0
  if(e>=OBJ_E0) {
    b=ter_box(e);
    tt=terrain_object_type(b);
    if(tt==6) {
      // Validate before any template access, including when no terrain is uploaded.
      if(!g_ter.grid || !(b[13]>=0.f && b[13]<g_ter.grid[12]) || b[13]!=floorf(b[13])) {
        atomicOr(&s.unsupported,4); return;
      }
      mi=int(b[13]);
      rb=g_ter.grid[13+mi];
    } else if(tt==7) rb=sqrtf(dot3(b+12,b+12));
    else if(tt==1 || tt==2 || tt==5) rb=b[12]+b[13];
    else { atomicOr(&s.unsupported,4); return; }
  } else
#endif
  {
    b=terrain_round_row(e,&tt);
    if(tt==6) {
      mi=int((b-g_ter.meshes)/19);
      rb=g_ter.grid[13+mi];
    } else rb=tt==7 ? sqrtf(dot3(b+12,b+12)) : b[12]+b[13];
  }
  rb+=c_grbound[g];
  float dif[3]; for (int k=0;k<3;k++) dif[k]=s.gx[g][k]-b[k];
  // Reject before decoding the slot quaternion or querying any support
  // vertices. The bounds are in the compiled geom frame, not the source
  // mesh frame. Allow for FP32 world translation and rotation roundoff.
  float pad=0.f;
  if(tt==6) {
    pad=4e-6f*(1.f+rb+fmaxf(fabsf(b[0]),fmaxf(fabsf(b[1]),fabsf(b[2]))));
    rb+=pad;
  }
  if (dot3(dif,dif)>rb*rb) return;
  if(tt==6) {
    const float* limits=g_ter.grid+13+int(g_ter.grid[12])+6*mi;
    float x[3]; mtv3(b+3,dif,x);
    for(int k=0;k<3;k++) x[k]=fmaxf(0.f,fmaxf(limits[k]-x[k],x[k]-limits[k+3]));
    float bound=c_grbound[g]+pad;
    if(dot3(x,x)>bound*bound) return;
    if(c_gtype[g]==2) {
      // Project the whole capsule core onto the hull axes. The remaining
      // coordinate gaps bound the distance to every point on the segment.
      float axis[3], u[3];
      zaxis_rn(s.gq[g],axis);
      mtv3(b+3,axis,u);
      for(int k=0;k<3;k++) x[k]=fmaxf(0.f,x[k]-c_gsize[3*g+1]*fabsf(u[k]));
      bound=c_gsize[3*g]+pad;
      if(dot3(x,x)>bound*bound) return;
    } else if(c_gtype[g]==3) {
      // Tight separating-axis test of the oriented box against the hull's local AABB.
      float Rb[9];
      quat2mat(s.gq[g], Rb);
      const float* sz = c_gsize + 3 * g;
#pragma unroll
      for(int k=0;k<3;k++) {
        float ex = 0.f;
#pragma unroll
        for(int j=0;j<3;j++) {
          const float rkj = b[3+k]*Rb[j] + b[6+k]*Rb[3+j] + b[9+k]*Rb[6+j];
          ex += fabsf(rkj) * sz[j];
        }
        if(x[k] > ex + pad) return;
      }
    }
  }
  // Distance to the finite cylinder or capsule core in its local frame.
  // The small allowance covers rotation and subtraction roundoff on long rungs.
  if (tt==2 || tt==5 || tt==7) {
    float x[3]; mtv3(b+3,dif,x);
    float bound=c_grbound[g]+1e-6f*(1.f+rb);
    if (tt==7) {
      for (int k=0;k<3;k++) x[k]=fmaxf(0.f,fabsf(x[k])-fabsf(b[12+k]));
      if (dot3(x,x)>bound*bound) return;
    } else {
      float dz=fmaxf(0.f,fabsf(x[2])-b[13]), rr=x[0]*x[0]+x[1]*x[1];
      if (tt==2) {
        bound+=b[12];
        if (rr+dz*dz>bound*bound) return;
      } else {
        if (dz>bound) return;
        float dr=fmaxf(0.f,sqrtf(rr)-b[12]);
        if (dr*dr+dz*dz>bound*bound) return;
      }
    }
  }
  terrain_ccd::RoundSink o;
  terrain_round_contacts(c_gtype[g], s.gx[g], s.gq[g], c_gsize+3*g, e, o);
  for (int i=0;i<o.n;i++) {
#if TERRAIN_HF_NATIVE
    int c=add_contact_aux(s,pair,(e<<8)|o.slot[i],o.dist[i],o.pos[i],o.fr[i]);
    if(c>=0) s.con_aux[c]=o.aux;
#else
    add_contact(s, pair, (e<<8)|o.slot[i], o.dist[i], o.pos[i], o.fr[i]);
#endif
  }
  if(o.unsupported) atomicOr(&s.unsupported,o.unsupported);
}
// Exact ray intersections: lateral quadratic, then flat caps or spherical ends.
__device__ float terrain_round_ray(int e, const float* p, const float* v, float* normal, float tmax=1e30f) {
  int tt; const float* b=terrain_round_row(e,&tt);
  float delta[3], x[3], d[3], bn[3]={0,0,0}, best=-1.f;
  for(int k=0;k<3;k++) delta[k]=p[k]-b[k];
  mtv3(b+3,delta,x); mtv3(b+3,v,d);
  if (tt==6) {
    // Reject a miss of the compiled local box before loading polygon data.
    // Parallel rays inside a slab leave its interval unconstrained.
    int mi=terrain_mesh_index(e,b);
    const float* box=g_ter.grid+13+int(g_ter.grid[12])+6*mi;
    float near_t=0.f, far_t=tmax;
    #pragma unroll
    for(int k=0;k<3;k++) {
      float pad=1e-5f*(1.f+fabsf(x[k])+g_ter.grid[13+mi]);
      float a=box[k]-pad-x[k], z=box[k+3]+pad-x[k];
      if(d[k]==0.f) {
        if(a>0.f || z<0.f) return -1.f;
      } else {
        float inv=1.f/d[k], t0=a*inv, t1=z*inv;
        near_t=fmaxf(near_t,fminf(t0,t1));
        far_t=fminf(far_t,fmaxf(t0,t1));
      }
    }
    if(near_t>far_t) return -1.f;
    // Clip the ray to the outward half-spaces of the collision hull (clamped by tmax).
    const int m=__ldg(g_ter.c_gmesh+mi), pa=__ldg(g_ter.c_mpadr+m), np=__ldg(g_ter.c_mpnum+m), va=__ldg(g_ter.c_mvadr+m);
    float lo=-1e30f, hi=tmax;
    int enter=-1, leave=-1;
    for(int i=pa; i<pa+np; i++) {
      const float nx=__ldg(g_ter.c_mpnorm+3*i), ny=__ldg(g_ter.c_mpnorm+3*i+1), nz=__ldg(g_ter.c_mpnorm+3*i+2);
      const int vi=va+__ldg(g_ter.c_mpvert+__ldg(g_ter.c_mpvadr+i));
      const float ax=__ldg(g_ter.c_mvert+3*vi), ay=__ldg(g_ter.c_mvert+3*vi+1), az=__ldg(g_ter.c_mvert+3*vi+2);
      const float gap=(nx*ax+ny*ay+nz*az)-(nx*x[0]+ny*x[1]+nz*x[2]);
      const float den=nx*d[0]+ny*d[1]+nz*d[2];
      if(fabsf(den)<1e-15f) { if(gap<0.f) return -1.f; continue; }
      const float t=gap/den;
      if(den<0.f && t>lo) {lo=t;enter=i;}
      if(den>0.f && (t<hi || (leave<0 && t==hi))) {hi=t;leave=i;}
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
  if(tt==5) {
    // A parallel ray outside the radial slab cannot hit. Warp's BVH
    // rejects these before the cancellation-prone quadratic on thin rungs.
    if((d[0]==0.f && fabsf(x[0])>r) || (d[1]==0.f && fabsf(x[1])>r)) return -1.f;
    // Match Warp ray_cylinder / _ray_quad rounding near tangency. Contracting
    // the other product changes which side of a silhouette the ray hits.
    C=__fmaf_rn(x[0],x[0],__fmul_rn(x[1],x[1]))-__fmul_rn(r,r);
    disc=__fmaf_rn(B,B,-__fmul_rn(A,C));
  }
  if(A>1e-20f && disc>=(tt==5 ? 1e-15f : 0.f)) for(int sign=-1;sign<=1;sign+=2) {
    float t=(-B+sign*sqrtf(disc))*(1.f/A), z=x[2]+t*d[2];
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
    code = cylccd.ADJ_FN.replace(
        "// the forward's contact `slot` of a convex pair with a cylinder",
        "// terrain_native: forward's contact `slot` of a convex pair with a cylinder",
    )
    code = code.replace('int cyc_adj(int t1,', 'int cyc_adj(int e, bool robot_first, int t1,')
    code = code.replace('const int g1 = (int)(s1 - c_gsize) / 3, g2 = (int)(s2 - c_gsize) / 3;',
                                 'const int g1 = t1 == 6 ? terrain_mesh_index(e, p1) : 0, g2 = t2 == 6 ? terrain_mesh_index(e, p2) : 0;')
    code = code.replace('CSink', 'RoundSink')
    # A taped simplex uses exactly the shrunk core's support features.
    # Keep the RF validation for records inferred by the backward search.
    search = '    cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, false);'
    validate = 'if (rec->kind > 0) {'
    if code.count(search) != 1 or code.count(validate) != 1:
        raise RuntimeError('cylccd: missing RF search or record validation')
    code = code.replace(search, '''
    const bool taped = rec->kind == -2;
    if (taped) rec->kind = 2;
    cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, taped);''')
    code = code.replace(validate, 'if (!taped && rec->kind > 0) {')
    # MuJoCo orders the robot first for mesh and capsule-cylinder, second for cylinder-box.
    loop = 'for (int j0 = 0; j0 < 12; j0 += CY_NT) {'
    if code.count(loop) != 1:
        raise RuntimeError('cylccd: missing pose tangent loop')
    code = code.replace(loop, '''const int first = robot_first ? 0 : 6;
  // Sphere support uses only its center and radius. Return exact zeros for rotations.
  const bool sphere = (robot_first ? t1 : t2) == 1;
  const int end = first + (sphere ? 3 : 6);
  if (sphere) for (int k = 3; k < 6; k++) gb[first + k] = 0.f;
  for (int j0 = first; j0 < end; j0 += CY_NT) {''')
    code = code.replace('k < CY_NT; k++', 'k < CY_NT && j0 + k < end; k++')
    code = re.sub(r'\bCY_([A-Z_0-9]+)', r'TCY_\1', code)
    return 'namespace terrain_ccd {\n' + code + '\n}\n' + ADJOINT


ADJOINT = r'''
struct RoundRec : terrain_ccd::CyRec {
  union {
    terrain_ccd::SegmentHit hit;
    terrain_ccd::EllipsoidHit ellipsoid;
  };
  __device__ RoundRec() { kind=-1; }
};

__device__ __noinline__ int adj_round_ccd(int e, int slot, int gt, const float* sz, const float* p, const float* q,
    int tt, const float* b, float* dist, float* pos, float* fr, float* nu, const float* cot, float* gb,
    RoundRec* saved) {
  RoundRec local;
  if(!saved) saved=&local;
  const bool flip=terrain_flip(gt,tt);
  auto replay = [&](const float* cc, float* out) {
    if(flip) return terrain_ccd::cyc_adj(e,true,gt,p,q,sz,tt,b,b+15,b+12,slot,cc,out,dist,pos,fr,saved);
    return terrain_ccd::cyc_adj(e,false,tt,b,b+15,b+12,gt,p,q,sz,slot,cc,out,dist,pos,fr,saved);
  };
  if(saved->kind<0 && replay(nullptr,nullptr)<0) return -1;
  float n[3];
  for(int k=0;k<3;k++) n[k]=-saved->fr[k];
  if(cot) {
    float cc[13]={}, out[12];
    if(flip) {
      float nb[3]; make_frame(n,fr); make_frame_vjp(fr,cot+4,nb);
      for(int k=0;k<4;k++) cc[k]=cot[k];
      for(int k=0;k<3;k++) cc[4+k]=-nb[k];
    }
    if(replay(flip ? cc : cot,out)<0) return -1;
    for(int k=0;k<6;k++) gb[6+k]=out[(flip?0:6)+k];
  }
  if(flip) make_frame(n,fr);
  *nu=__int_as_float(0x7f800000);
  return (-.5f<fr[1] && fr[1]<.5f) ? 0 : ADJ_BR_FRAME_Z;
}

__device__ int adj_terrain_round(int e, int slot, unsigned aux, int gt, const float* sz, const float* p,
                                const float* q, float* dist, float* pos, float* fr,
                                float* nu, const float* cot, float* gb, RoundRec* saved=nullptr) {
  int tt; float row[19]; const float* b=terrain_contact_row(e,&tt,row);
  if(gt==2 && sz[1]<=1e-12f)gt=1;
  terrain_ccd::RoundSink o;
  o.n=0; o.unsupported=0;
  if(cot) for(int k=0;k<12;k++) gb[k]=0.f;
  bool analytic=false;
  if(tt==5 && gt==2) {
    if(!saved || saved->kind<0)
      analytic=terrain_ccd::cyl_capsule(p,q,sz,b,o,slot,saved ? &saved->hit : nullptr,cot,gb);
  } else if(tt==5 && gt==3)
    analytic=terrain_ccd::cyl_box(p,q,sz,b,o,slot,cot,gb);
  if(!analytic && (tt==6 || (tt==5 && gt!=1))) {
    // The shrunk sphere is a point and the shrunk capsule support is
    // exactly one of its two ends. The mesh support is a local vertex.
    // Reconstruct these discrete inputs before the first RF evaluation.
    const unsigned count=aux>>28;
    if(tt==6 && count>=1 && count<=4 && saved && !cot && (gt==1 || gt==2)) {
      saved->kind=-2;  // taped simplex, no cached contact values yet
      saved->n=count;
      for(int i=0;i<saved->n;i++) {
        int pair=aux>>(7*i);
        saved->v1[i]=gt==1 ? -1 : (pair&64 ? -3 : -2);
        saved->v2[i]=pair&63;
      }
    }
    // The replay records the RF contact and (for discrete supports) the
    // verified simplex/face. The second call only propagates the robot VJP.
    return adj_round_ccd(e,slot,gt,sz,p,q,tt,b,dist,pos,fr,nu,cot,gb,saved);
  }
  if(tt==7) {
    // Reuse the replay's selected feature, Newton solution and inverse for
    // the VJP. A failed refinement leaves the original CCD contact intact.
    terrain_ccd::EllipsoidHit local;
    auto* hit=saved ? &saved->ellipsoid : &local;
    if(saved && saved->kind==3) {
      *dist=saved->dist;
      for(int k=0;k<3;k++) pos[k]=saved->pos[k];
      for(int k=0;k<9;k++) fr[k]=saved->fr[k];
    } else {
      hit->length=0.f;
      terrain_round_contacts(gt,p,q,sz,e,o,hit);
      if(o.n!=1 || o.slot[0]!=slot || !hit->length)
        return adj_round_ccd(e,slot,gt,sz,p,q,tt,b,dist,pos,fr,nu,cot,gb,saved);
      *dist=o.dist[0];
      for(int k=0;k<3;k++) pos[k]=o.pos[0][k];
      for(int k=0;k<9;k++) fr[k]=o.fr[0][k];
      if(saved) {
        saved->kind=3;
        saved->dist=*dist;
        for(int k=0;k<3;k++) saved->pos[k]=pos[k];
        for(int k=0;k<9;k++) saved->fr[k]=fr[k];
      }
    }
    if(cot) terrain_ccd::ellipsoid_vjp(*hit,p,q,b,*dist,fr,cot,gb);
    *nu=__int_as_float(0x7f800000);
    return (-.5f<fr[1] && fr[1]<.5f)?0:ADJ_BR_FRAME_Z;
  }
  if(!analytic) terrain_round_contacts(gt,p,q,sz,e,o);
  int ci=-1; for(int i=0;i<o.n;i++) if(o.slot[i]==slot) ci=i;
  if(ci<0) return -1;
  *dist=o.dist[ci];
  for(int k=0;k<3;k++) pos[k]=o.pos[ci][k];
  for(int k=0;k<9;k++) fr[k]=o.fr[ci][k];
  *nu=__int_as_float(0x7f800000);
  int br=(-.5f<fr[1] && fr[1]<.5f)?0:ADJ_BR_FRAME_Z;
  if(!cot || analytic) return br;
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
  // The engine orders sphere-capsule with the sphere first.
  float out[12], dd, pp[3], ff[9];
  if(gt==1) {
    float nb[3], cc[13]={}; make_frame_vjp(fr,cot+4,nb);
    for(int k=0;k<4;k++) cc[k]=cot[k];
    for(int k=0;k<3;k++) cc[4+k]=-nb[k];
    if(adj_contact_geom(gt,tt,slot,p,q,sz,b,b+15,b+12,&dd,pp,ff,nu,cc,out)<0) return -1;
    for(int k=0;k<6;k++) gb[6+k]=out[k];
    return br;
  }
  if(adj_contact_geom(tt,gt,slot,b,b+15,b+12,p,q,sz,&dd,pp,ff,nu,cot,out)<0) return -1;
  for(int k=0;k<6;k++) gb[6+k]=out[6+k];
  return br;
}
'''


CAPSULE = r'''// The existing sphere-capsule, capsule-capsule and capsule-box narrow phases.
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
using ::t_fabs; using ::t_sqrt; using ::t_fmin; using ::t_fmax;
struct RoundSink {
  unsigned aux;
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


CYL_ANALYTIC = r'''
// Work relative to the cylinder, so a distant world origin does not enter
// the distance, normal or stationary-point solve.
struct SegmentHit {
  float t;
  enum Mode { End, Stationary, Clipped } mode;
};

// The finite cylinder SDF at x, its gradient n and (optionally) Hessian
// times a vector. The rim has two curvatures, along and around the rim.
struct CylinderPoint {
  float n[3], d, circum, meridian;
  __device__ void eval(const float* v, const float* a, float t, float r, float h) {
    float x=v[0]+t*a[0], y=v[1]+t*a[1], z=v[2]+t*a[2];
    float rho=sqrtf(x*x+y*y), dr=rho-r, dz=fabsf(z)-h;
    float sign=z>0.f ? 1.f : -1.f;
    meridian=0.f;
    if(dr>0.f && dz>0.f) {
      d=sqrtf(dr*dr+dz*dz);
      meridian=1.f/d;
      circum=(dr/d)/rho;
      n[2]=sign*dz/d;
    } else if(dz>dr) {
      d=dz; circum=0.f; n[2]=sign;
    } else {
      d=dr; circum=rho>0.f ? 1.f/rho : 0.f; n[2]=0.f;
    }
    n[0]=x*circum; n[1]=y*circum;
    if(rho==0.f && n[2]==0.f) n[0]=1.f;
  }
  __device__ void hess(const float* u, float* w) const {
    // Principal direction around the axis. On the side the other curvature is zero.
    float xy=n[0]*n[0]+n[1]*n[1];
    float s=xy>0.f ? (circum-meridian)*(n[0]*u[1]-n[1]*u[0])/xy : 0.f;
    float nu=terrain_dot(n,u);
    for(int k=0;k<3;k++) w[k]=meridian*(u[k]-nu*n[k]);
    w[0]-=s*n[1]; w[1]+=s*n[0];
  }
};

__device__ int capsule_minima(const float* v, const float* a, float hl, float r, float h, SegmentHit* hits) {
  // Near a cap CCD clips the whole edge, retaining both witnesses on small tilts.
  if(fabsf(a[2])<CV_EDGE_TOL && fabsf(v[2])>=h) return -1;
  float aa=a[0]*a[0]+a[1]*a[1], av=a[0]*v[0]+a[1]*v[1];
  if(aa<1e-14f && fabsf(a[2])>1e-7f && v[0]*v[0]+v[1]*v[1]>r*r) {
    float t0=(-h-v[2])/a[2], t1=(h-v[2])/a[2];
    float lo=fmaxf(-hl,fminf(t0,t1)), hi=fminf(hl,fmaxf(t0,t1));
    if(hi>lo) {
      hits[0]={lo,lo>-hl ? SegmentHit::Clipped : SegmentHit::End};
      hits[1]={hi,hi< hl ? SegmentHit::Clipped : SegmentHit::End};
      return 2;
    }
  }
  // The radial minimum is the global minimum whenever the side is active.
  float t=aa>0.f ? fminf(hl,fmaxf(-hl,-av/aa)) : -hl;
  CylinderPoint pt;
  pt.eval(v,a,t,r,h);
  if(pt.n[2]==0.f) {
    hits[0]={t,fabsf(t)<hl ? SegmentHit::Stationary : SegmentHit::End};
    return 1;
  }
  // Convex 1D solve for the remaining rim / cap cases. Bracket first,
  // safeguard Newton at flat caps and non-smooth interior feature switches.
  float lo=-hl, hi=hl;
  for(int end=0;end<2;end++) {
    float u=end ? hi : lo;
    pt.eval(v,a,u,r,h);
    if((end ? -1.f : 1.f)*terrain_dot(pt.n,a)>=0.f) {
      hits[0]={u,SegmentHit::End};
      return 1;
    }
  }
  t=0.f;
  for(int it=0;it<26;it++) {
    pt.eval(v,a,t,r,h);
    float f=terrain_dot(pt.n,a), ha[3];
    if(f==0.f) break;
    if(f>0.f) hi=t; else lo=t;
    pt.hess(a,ha);
    float denom=terrain_dot(a,ha);
    float next=denom>1e-12f ? t-f/denom : t;
    if(denom>1e-12f && next==t) break;
    if(!(lo<next && next<hi) || it>=6) next=.5f*(lo+hi);
    if(next==t) break;
    t=next;
  }
  // A core crossing the medial axis has no unique SDF normal. Use the
  // penetration witnesses from EPA instead of differentiating the switch.
  pt.eval(v,a,t,r,h);
  if(pt.d<0.f) return -1;
  hits[0]={t,SegmentHit::Stationary};
  return 1;
}

// Reverse the midpoint and normal once. At an interior minimum F=n.a=0,
// dt=-(Ha.(dv+t da)+n.da)/(a.Ha). A clipped endpoint instead holds z fixed.
__device__ void capsule_vjp(const CylinderPoint& pt, const SegmentHit& hit, const float* a,
                            const float* axis, const float* R, float scale, const float* cot,
                            const float* fr, float* gb) {
  float nb[3], w[3], pb[3], xb[3], ha[3], ab[3], world[3];
  ::make_frame_vjp(fr,cot+4,nb);
  for(int k=0;k<3;k++) nb[k]-=scale*cot[k+1];
  mtv3(R,nb,w); mtv3(R,cot+1,pb);
  pt.hess(w,xb);
  float db=cot[0]-.5f*terrain_dot(pt.n,pb);
  for(int k=0;k<3;k++) xb[k]+=pb[k]+db*pt.n[k];
  float tb=terrain_dot(xb,a), multiplier=0.f;
  if(hit.mode==SegmentHit::Stationary) {
    pt.hess(a,ha);
    float denom=terrain_dot(a,ha);
    if(denom>1e-12f) multiplier=tb/denom;
    for(int k=0;k<3;k++) xb[k]-=multiplier*ha[k];
  } else if(hit.mode==SegmentHit::Clipped) xb[2]-=tb/a[2];
  for(int k=0;k<3;k++) ab[k]=hit.t*xb[k]-multiplier*pt.n[k];
  mv3(R,xb,gb+6); mv3(R,ab,world); cross(axis,world,gb+9);
}

__device__ bool cyl_capsule(const float* p, const float* q, const float* sz, const float* b,
                            RoundSink& o, int slot, SegmentHit* saved, const float* cot, float* gb) {
  float axis[3], delta[3], v[3], a[3];
  zaxis_rn(q,axis);
  for(int k=0;k<3;k++) delta[k]=p[k]-b[k];
  mtv3(b+3,delta,v); mtv3(b+3,axis,a);
  SegmentHit hits[2];
  int count;
  if(saved && cot) {
    hits[0]=*saved; count=1;
  } else {
    count=capsule_minima(v,a,sz[1],b[12],b[13],hits);
    if(count<0) return false;
    if(saved && slot>=0 && slot<count) *saved=hits[slot];
  }
  for(int i=0;i<count;i++) {
    int id=saved && cot ? slot : i;
    CylinderPoint pt;
    pt.eval(v,a,hits[i].t,b[12],b[13]);
    float d=pt.d-sz[0], scale=sz[0]+.5f*d;
    if(d>=0.f) continue;
    float n[3], pos[3], fr[9];
    mv3(b+3,pt.n,n);
    for(int k=0;k<3;k++) pos[k]=p[k]+(hits[i].t*axis[k]-scale*n[k]);
    ::make_frame(n,fr);
    add_contact(o,0,id,d,pos,fr);
    if(cot && id==slot) capsule_vjp(pt,hits[i],a,axis,b+3,scale,cot,fr,gb);
  }
  return true;
}

// A unique supporting vertex on the side can be resolved without EPA.
// Its radial direction must support the box and the side must be closer
// than either cap. Leave possible face-edge manifolds to the CCD clipper.
__device__ bool cyl_box_side(const float* p, const float* R, const float* sz, const float* b,
                             const float* v, const float* z, const float* local, RoundSink& o,
                             const float* cot, float* gb) {
  for(int k=0;k<3;k++) if(fabsf(local[k])<CV_EDGE_TOL) return false;
#pragma unroll 1
  for(int mask=0;mask<8;mask++) {
    float lv[3], arm[3], x[3], n[3], ln[3];
    for(int k=0;k<3;k++) lv[k]=((mask>>k)&1)?sz[k]:-sz[k];
    mv3(R,lv,arm);
    for(int k=0;k<3;k++) x[k]=v[k]+arm[k];
    float h=terrain_dot(x,z);
    for(int k=0;k<3;k++) x[k]-=h*z[k];
    float rho=sqrtf(terrain_dot(x,x)), d=rho-b[12];
    if(rho<=1e-8f || d<=fabsf(h)-b[13]) continue;
    for(int k=0;k<3;k++) n[k]=x[k]/rho;
    mtv3(R,n,ln);
    if(ln[0]*lv[0]>=0.f || ln[1]*lv[1]>=0.f || ln[2]*lv[2]>=0.f) continue;
    if(d>=0.f) return true;
    float pos[3], fr[9];
    for(int k=0;k<3;k++) pos[k]=p[k]+(arm[k]-.5f*d*n[k]);
    ::make_frame(n,fr);
    add_contact(o,0,0,d,pos,fr);
    if(cot) {
      float w[3]; ::make_frame_vjp(fr,cot+4,w);
      for(int k=0;k<3;k++) w[k]-=.5f*d*cot[k+1];
      float wn=terrain_dot(w,n), wz=terrain_dot(w,z), db=cot[0]-.5f*terrain_dot(cot+1,n);
      for(int k=0;k<3;k++) gb[6+k]=cot[1+k]+db*n[k]+(w[k]-wn*n[k]-wz*z[k])/rho;
      cross(arm,gb+6,gb+9);
    }
    return true;
  }
  return false;
}

// A box support feature entirely inside a flat cap: exact plane contacts.
// Discard the tentative points if any support vertex fails the rim test.
__device__ bool cyl_box(const float* p, const float* q, const float* sz, const float* b,
                        RoundSink& o, int slot, const float* cot, float* gb) {
  float z[3]={b[5],b[8],b[11]}, v[3], R[9], local[3];
  for(int k=0;k<3;k++) v[k]=p[k]-b[k];
  float vz=terrain_dot(v,z);
  quat2mat(q,R);
  if(fabsf(vz)<b[13]) {
    mtv3(R,z,local);
    return cyl_box_side(p,R,sz,b,v,z,local,o,cot,gb);
  }
  if(vz<0.f) for(int k=0;k<3;k++) z[k]=-z[k];
  mtv3(R,z,local);
  int count=0;
  for(int mask=0;mask<8;mask++) {
    bool support=true;
    for(int k=0;k<3;k++) if(fabsf(local[k])>1e-7f && ((mask>>k)&1)!=(local[k]<0.f)) support=false;
    if(!support) continue;
    float lv[3], arm[3], x[3], pos[3], fr[9];
    for(int k=0;k<3;k++) lv[k]=((mask>>k)&1)?sz[k]:-sz[k];
    mv3(R,lv,arm);
    for(int k=0;k<3;k++) x[k]=v[k]+arm[k];
    float h=terrain_dot(x,z), d=h-b[13];
    for(int k=0;k<3;k++) x[k]-=h*z[k];
    if(terrain_dot(x,x)>b[12]*b[12]-1e-8f) { o.n=0; return false; }
    if(d<0.f) {
      for(int k=0;k<3;k++) pos[k]=p[k]+(arm[k]-.5f*d*z[k]);
      ::make_frame(z,fr);
      add_contact(o,0,count,d,pos,fr);
      if(cot && slot==count) {
        float db=cot[0]-.5f*terrain_dot(z,cot+1);
        for(int k=0;k<3;k++) gb[6+k]=cot[1+k]+db*z[k];
        cross(arm,gb+6,gb+9);
      }
    }
    count++;
  }
  return true;
}
'''


def apply_record(src):
    """Pass the replay's lane-local record to its VJP after the model pair hooks."""
    for name in ('adj_terrain_geom', 'adj_pair_geom', 'adj_pair_geom_aux'):
        head = 'int ' + name + '('
        if head not in src:
            continue
        end = src.index(') {', src.index(head))
        src = src[:end] + ', RoundRec* round_rec=nullptr' + src[end:]
    src = re.sub(r'(return adj_terrain_(?:geom|round)\([^;]+)\);', r'\1, round_rec);', src)
    src, n = re.subn(r'(const int br = adj_pair_geom(?:_aux)?\(pair, slot, [^\n]+)\);',
                     r'RoundRec round_rec;\n  \1, &round_rec);', src)
    src, m = re.subn(r'(adj_pair_geom(?:_aux)?\(pair, slot, [^\n]+&nu2, cot, gb[^\n]*)\);',
                     r'\1, &round_rec);', src)
    if (n, m) != (1, 1):
        raise RuntimeError(f'terrain_native: expected one replay and one VJP, found {n}, {m}')
    return src


# Dense CSR starts at zero. A negative first word signals the cropped CSR
# layout in Terrain.pack. Merge the two sorted runs to keep element order
# (including equal-distance ray hits). No change to TerrainPtrs.
CELL_ITERATOR = r"""
struct TerrainCell {
  const int* ids;
  int i, end, j, ng;
  __device__ TerrainCell(const int* start, const int* items, int nx, int r, int c, bool globals=true)
      : ids(items), i(0), end(0), j(0), ng(0) {
    if (start[0] < 0) {
      if (globals && c <= start[1] && r <= start[2]) ng = -start[0];
      c -= start[3]; r -= start[4]; nx = start[5];
      if ((unsigned)c >= (unsigned)nx || (unsigned)r >= (unsigned)start[6]) return;
      start += 7;
    }
    i = start[r * nx + c]; end = start[r * nx + c + 1];
  }
  __device__ bool more() const { return i < end || j < ng; }
  __device__ int next() {
    return (j < ng && (i == end || ids[j] < ids[i])) ? ids[j++] : ids[i++];
  }
};
"""


def scene_unit(src, cfg, *, compact_grid=False):
    """Specialize only opt-in translation units, after forest and G1 hooks."""
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"Expected one scene hook {old!r}")
        src = src.replace(old, new)

    if cfg.z_cull:
        bounds = "const float* zi = g_ter.grid + 13 + 7 * int(g_ter.grid[12]) + 2 * e;"
        a = "          int e = g_ter.citems[k];"
        edit(a, a + "\n          " + bounds + """
          if (p[2] + rb < zi[0] || p[2] - rb > zi[1]) continue;""")
        a = "          const int e = g_ter.citems[k];"
        edit(a, a + "\n          " + bounds + """
          float endz = p[2] + (best >= 0.f ? fminf(best, maxd) : maxd) * v[2];
          if (fmaxf(p[2], endz) < zi[0] || fminf(p[2], endz) > zi[1]) continue;""")
    if compact_grid:
        # Use the exact same cell traversal as dense terrain. A covering box
        # first intersects a collision query at its clamped lower-left cell.
        marker = "#define TR_PAD 1e-3f"
        edit(marker, CELL_ITERATOR + marker)
        loop = "for (int k = g_ter.cstart[r * nx + c]; k < g_ter.cstart[r * nx + c + 1]; k++) {"
        for decl, extra in (("int", ", c == c0 && r == r0"), ("const int", "")):
            edit(loop + "\n          " + decl + " e = g_ter.citems[k];",
                 "for (TerrainCell it(g_ter.cstart, g_ter.citems, nx, r, c" + extra + "); it.more();) {"
                 "\n          " + decl + " e = it.next();")
    if cfg.terrain_bank:
        # Physics and reverse kernels launch one block per world. Keep X as
        # the world dimension for rays too, tiling the pattern along Y.
        edit("__device__ TerrainPtrs g_ter;", """
struct TerrainBank { const TerrainPtrs* rows; const int* ids; int count; };
__device__ TerrainBank dk_bank;
__device__ __forceinline__ const TerrainPtrs& world_terrain() {
  unsigned id = dk_bank.ids[blockIdx.x];
  return dk_bank.rows[id < unsigned(dk_bank.count) ? id : 0];
}""")
        edit("cudaMemcpyToSymbol(g_ter, p, sizeof(TerrainPtrs))", "cudaMemcpyToSymbol(dk_bank, p, sizeof(TerrainBank))")
        if cfg.terrain_material:
            edit("__device__ const float* g_tmat;", "")
            edit("  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, (const void* const*)p + 10, sizeof(const float*));", "")
            src = src.replace("g_tmat", "g_ter.material")
        src = src.replace("g_ter.", "world_terrain().")
        edit("  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i >= n) return;\n  const float *p = pnt",
             """  int jray = blockIdx.y * blockDim.x + threadIdx.x;
  if (jray >= n) return;
  const int i = blockIdx.x * n + jray;
  const float *p = pnt""")
        edit("float* nrm) {\n  if (n > 0) k_terrain_rays<<<(n + 127) / 128,",
             "float* nrm, int worlds) {\n  if (n > 0) k_terrain_rays<<<dim3(worlds, (n + 127) / 128),")
    return src


def sensor_rays():
    """Share the exact native intersection math with the standalone software ray caster."""
    rows = FORWARD[FORWARD.index("__device__ const float* terrain_round_row"):FORWARD.index("__device__ bool terrain_is_box")]
    rows = rows.replace("terrain_round_row(int e", "terrain_round_row(const Scene& g_ter, int e")
    body = FORWARD[FORWARD.index("  float delta[3]", FORWARD.index("__device__ float terrain_round_ray")):]
    body = body.replace("int mi=terrain_mesh_index(e,b);", "")
    return rows + """
__device__ __noinline__ float shape_ray(const Scene& g_ter, int tt, const float* b, int mi,
                                       const float* p, const float* v, float* normal, float tmax=1e30f) {
  if (tt == 6 && (!g_ter.grid || mi < 0 || mi >= int(g_ter.grid[12]))) return -1.f;
  float ell[15];
  if (tt == 7 && b[13] < 0.f) {
    for (int i=0; i<15; ++i) ell[i]=b[i];
    ell[13]=-ell[13];
    b=ell;
  }
""" + body
