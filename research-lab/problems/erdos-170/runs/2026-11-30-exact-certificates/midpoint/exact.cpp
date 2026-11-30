#include <isl/cpp.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using S=std::string;
struct P{S u,v;};
struct B{S b;P p;};
P sub(P a,P b){return {"("+a.u+")-("+b.u+")","("+a.v+")-("+b.v+")"};}
P M={"3*r+1","-r-1"}, P1={"5*r+2","-r"}, Z={"3*r+2","-r-2"}, H={"6*r+2","0"};
S eq(P a,P b){return "("+a.u+"="+b.u+" and "+a.v+"="+b.v+")";}
// Compare a raw doubled length with its Euclidean representative.
S normalize(P a){
 return "("+eq(a,{"u","v"})+" or "+eq(a,{"u+1","v-4*r-3"})+" or "+eq(a,{"u-1","v+4*r+3"})+")";
}
std::vector<B> marks(S i,int phase){
 std::vector<B> b={
  {"0<="+i+"<=r",{"0","2*"+i}},
  {"1<="+i+"<=r",{i,"-"+i}},
  {"0<="+i+"<=2*r",{"r+1+2*"+i,"-r-1"}},
  {"1<="+i+"<=r",{"5*r+1+"+i,i+"-r-1"}},
  {"0<="+i+"<=r",{"6*r+2","2*"+i}}};
 if(phase){b[2].b+=" and "+i+"!=r";b[3].b+=" and "+i+"!=1";}
 if(phase==2)b.push_back({i+"=0",Z});
 return b;
}
int main(){
 auto raw=isl_ctx_alloc();
 try{
  auto ctx=isl::ctx(raw);
  S set="{ [r,u,v] : ";
  auto empty=isl::set(ctx,set+"r<r }");
  auto all=isl::set(ctx,set+"r>=2 and 0<=v<=4*r+2 and u>=0 and (u>0 or v>0) and (u<6*r+2 or (u=6*r+2 and v<=2*r)) and (u+v) mod 2 = 0 }");
  auto is=[&](isl::set s,S desc){if(!s.is_empty()){std::cerr<<desc<<" FAIL "<<s.sample_point().to_set()<<"\n";throw std::runtime_error(desc);}std::cout<<desc<<" PASS\n";};
  std::vector<B> post={
   {"1<=i<=r",{"2*r+i","i"}},
   {"0<=i<=r",sub(P1,{"i","-i"})},
   {"0<=i<r",sub(P1,{"r+1+2*i","-r-1"})}};
  std::vector<B> repair={
   {"0<=i<=r",sub(M,{"0","2*i"})},
   {"1<=i<=r",sub(M,{"i","-i"})},
   {"0<=i<=r",sub({"6*r+2","2*i"},M)},
   {"1<=i<r",{"2*i+1","1"}}};
  auto expected=empty;
  for(auto b:post){auto fam=isl::set(ctx,set+"r>=2 and 0<=v<=4*r+2 and exists (i : "+b.b+" and "+normalize(b.p)+") }");is(fam.subtract(all),"post family inside positive length domain");is(fam.intersect(expected),"post families disjoint");expected=expected.unite(fam);}
  auto expected_post=expected;
  for(auto b:repair){auto fam=isl::set(ctx,set+"r>=2 and 0<=v<=4*r+2 and exists (i : "+b.b+" and "+normalize(b.p)+") }");is(fam.subtract(all),"repair family inside positive length domain");is(fam.intersect(expected),"repair families disjoint");expected=expected.unite(fam);}
  for(int phase=0;phase<=2;++phase){
   auto support=empty;
   for(auto x:marks("i",phase))for(auto y:marks("j",phase))
    support=support.unite(isl::set(ctx,set+"exists (i,j : "+x.b+" and "+y.b+" and "+normalize(sub(x.p,y.p))+") }").intersect(all));
   auto missing=all.subtract(support.coalesce());
   auto want=phase==0?empty:(phase==1?expected:expected_post);
   is(missing.subtract(want),"no unpredicted holes phase "+std::to_string(phase));
   is(want.subtract(missing),"no erroneously predicted holes phase "+std::to_string(phase));
  }
 }catch(const std::exception &e){std::cerr<<e.what()<<"\n";isl_ctx_free(raw);return 1;}
 isl_ctx_free(raw);
}
