#include "prod.inc"
using V=std::vector<float>;static unsigned seed=907;static int cases=0;
V vgen(size_t n,float scale=1.f){
 V v(n);for(auto& x:v){seed=seed*1664525u+1013904223u;x=(int(seed>>16)-32768)*(scale/32768.f);}return v;
}
template<class T> void eq(const std::vector<T>& a,const std::vector<T>& b,const char* name){
 if(a.size()!=b.size()||std::memcmp(a.data(),b.data(),a.size()*sizeof(T))){
  for(size_t i=0;i<a.size();++i) if(std::memcmp(&a[i],&b[i],sizeof(T))){std::fprintf(stderr,"%s[%zu] different\n",name,i);break;}
  throw std::runtime_error(name);
 }
}
void gdp(int rows,int heads,int vd,unsigned mask){
 const int dim=128,r=3;size_t kd=heads*dim,vr=heads*vd,ss=vr*dim,st=ss+23;
 auto q=vgen(rows*kd,.08),k=vgen(rows*r*kd,.09),v=vgen(rows*r*vr,.4),a=vgen(rows*heads,25),b=vgen(rows*r*heads,6),dt=vgen(heads,.7),ssm=vgen(heads,.1);
 for(auto&x:ssm)x=-fabsf(x);
 V s0=vgen(ss,.25),s1=s0,y0(vr*rows,-18),y1(vr*rows,-19);
 V x0(st*std::max(1,__builtin_popcount(mask)),-666),x1=x0;
 run(heads*(vd/16),1,256,[&]{gdp_recurrence_kernel<4>(q.data(),k.data(),v.data(),a.data(),b.data(),dt.data(),ssm.data(),s0.data(),y0.data(),rows,heads,dim,vd,r,mask?x0.data():nullptr,st,mask);});
 run(vd/16,heads,256,[&]{gdp_recurrence_stage3_128_kernel(q.data(),k.data(),v.data(),a.data(),b.data(),dt.data(),ssm.data(),s1.data(),y1.data(),rows,heads,vd,mask?x1.data():nullptr,st,mask);});
 eq(s0,s1,"GDP state");eq(y0,y1,"GDP output");eq(x0,x1,"GDP snapshot");++cases;
}
void gate(int vd,bool zero){
 const int heads=2,rows=1,n=heads*vd;
 V o=vgen(n,zero?0.0:1.),g=vgen(n,20),w=vgen(n), y0(n,-10),y1(n,-11);
 std::vector<Q81BlockM> q0(n/32),q1(n/32);std::memset(q0.data(),0x55,q0.size()*36);std::memset(q1.data(),0xaa,q1.size()*36);
 run(rows,heads,128,[&]{gdp_gate_norm_q8_kernel(o.data(),g.data(),w.data(),y0.data(),q0.data(),rows,heads,vd,1e-6f);});
 run(rows,heads,128,[&]{gdp_gate_norm_q8_narrow_kernel(o.data(),g.data(),w.data(),y1.data(),q1.data(),heads,vd,1e-6f);});
 eq(y0,y1,"gate floats");eq(q0,q1,"gate q8");++cases;
}
void combine(int splits,int mode){
 const int heads=2,dim=256;
 V m=vgen(heads*splits,20),l=vgen(heads*splits,1),p=vgen(heads*splits*dim),y0(heads*dim,-11),y1(heads*dim,-9);
 for(size_t i=0;i<m.size();++i) {l[i]=std::abs(l[i]);if(mode==2||(mode==1&&i%3==0)){m[i]=-INFINITY;l[i]=0;}}
 run(heads,1,dim,[&]{attend_split_combine_kernel(m.data(),l.data(),p.data(),heads,splits,dim,y0.data());});
 run(heads,1,dim,[&]{attend_split_combine_warp_kernel(m.data(),l.data(),p.data(),splits,y1.data());});
 eq(y0,y1,"attention");++cases;
}
void hc3(int rows,bool dual,bool norm,bool q8,bool zero){
 const int dim=3072,n=rows*dim,nb=n/32;
 V p0=vgen(n*3,zero?0:1),p1=p0,wa=vgen(3),wb=vgen(3),na=vgen(dim),nm=vgen(dim),w=vgen(3),mix=vgen(9),up=vgen(n);
 V ya0(n,-11),ya1(n,-12),yb0(n,-7),yb1(n,dual?-6:-7);
 std::vector<Q81BlockM> aq0(nb),aq1(nb),bq0(nb),bq1(nb);
 auto set=[](auto& v,int b){std::memset(v.data(),b,v.size()*sizeof(v[0]));};
 set(aq0,0x55);set(aq1,q8?0xaa:0x55);set(bq0,0x55);set(bq1,q8&&dual?0xaa:0x55);
 run(rows,1,1024,[&]{
  if(dual) hc3_pre_norm_kernel<true>(p0.data(),wa.data(),norm?na.data():nullptr,wb.data(),norm?nm.data():nullptr,ya0.data(),yb0.data(),q8?aq0.data():nullptr,q8?bq0.data():nullptr,dim,rows,1e-6f);
  else hc3_pre_norm_kernel<false>(p0.data(),wa.data(),norm?na.data():nullptr,nullptr,nullptr,ya0.data(),nullptr,q8?aq0.data():nullptr,nullptr,dim,rows,1e-6f);
 });
 run(rows,1,1024,[&]{
  if(dual)hc3_pre_regs_kernel<true>(p1.data(),wa.data(),norm?na.data():nullptr,wb.data(),norm?nm.data():nullptr,ya1.data(),yb1.data(),q8?aq1.data():nullptr,q8?bq1.data():nullptr,1e-6f);
  else hc3_pre_regs_kernel<false>(p1.data(),wa.data(),norm?na.data():nullptr,nullptr,nullptr,ya1.data(),nullptr,q8?aq1.data():nullptr,nullptr,1e-6f);
 });
 eq(ya0,ya1,"hc3 pre A");eq(yb0,yb1,"hc3 pre B");eq(aq0,aq1,"hc3 pre AQ");eq(bq0,bq1,"hc3 pre BQ");
 run(rows,1,1024,[&]{hc3_write_ffn_norm_kernel(p0.data(),mix.data(),w.data(),up.data(),wa.data(),norm?na.data():nullptr,ya0.data(),q8?aq0.data():nullptr,dim,rows,1e-6f);});
 run(rows,1,1024,[&]{hc3_write_ffn_regs_kernel(p1.data(),mix.data(),w.data(),up.data(),wa.data(),norm?na.data():nullptr,ya1.data(),q8?aq1.data():nullptr,1e-6f);});
 eq(p0,p1,"hc3 write residual");eq(ya0,ya1,"hc3 write float");eq(aq0,aq1,"hc3 write Q8");++cases;
}
int main(){
 try{
  for(modex=0;modex<2;++modex){
   for(int width:{32,96,128,160,256})for(bool zero:{false,true})gate(width,zero);
   for(int splits:{1,3,7,17,32})for(int mode=0;mode<3;++mode)combine(splits,mode);
   for(int t: {1,2,7})for(int vd:{32,64})gdp(t,2,vd,1u|(1u<<(t-1)));
   gdp(9,1,32,0); // no snapshots
   for(bool dual:{false,true})for(bool norm:{false,true})for(bool q8:{false,true})hc3(1,dual,norm,q8,false);
   hc3(3,true,true,true,true);hc3(2,true,true,true,false);
  }
  std::printf("PASS: %d old/new host-SIMT comparisons, %d emulated CTAs, forward+reverse lane scheduler. Not a GPU throughput or GPU accuracy measurement.\n",cases,launched);
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
