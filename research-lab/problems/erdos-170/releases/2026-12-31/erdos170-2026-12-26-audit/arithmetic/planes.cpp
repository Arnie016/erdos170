// Separate implementation. Unpacked column arrays. A clipped convex polygon
// proposes dual multipliers. Only all-column integer comparisons can pass.
// Build with the supplied script, including signed overflow instrumentation.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
using Z=__int128_t;
using R=long double;
struct Point{R x,y;};
static Z get(const unsigned char *q){Z n;std::memcpy(&n,q,16);return n;}
static void put(unsigned char *p,Z a){std::memcpy(p,&a,16);}
static inline Z mag(Z a){return a<0?-a:a;}
static void cut(std::vector<Point>& p,R a,R b,R c){
    if(p.empty())return;
    Point v=p.back();
    R dv=a*v.x+b*v.y+c;
    std::vector<Point> q;
    for(auto u:p){
        R du=a*u.x+b*u.y+c;
        if((du>=0)!=(dv>=0)){
            R t=dv/(dv-du);
            q.push_back({v.x+t*(u.x-v.x),v.y+t*(u.y-v.y)});
        }
        if(du>=0)q.push_back(u);
        v=u;dv=du;
    }
    p.swap(q);
}
extern "C" int plane(int n,int m,const int64_t* table,const unsigned char* weights,
                     const int64_t* h,const int64_t* limits,unsigned char* io,int search){
    if(n!=2447||m<1||m>120)return -1;
    // Python bounds sum_i |weight_i| max_j |table_ij| < 2^122.
    std::vector<Z> w(n,0);
    for(int k=0;k<m;k++){
        auto a=get(weights+16*k);
        auto col=table+k*n;
        if(a==0)continue;
        for(int j=0;j<n;j++) w[j]+=a*col[j];
    }
    auto test=[&](Z x,Z y,int iteration)->int{
        if(mag(x)>=(Z(1)<<83)||mag(y)>=(Z(1)<<83))return -3;
        auto a=limits[x<0?2:0],b=limits[y<0?3:1];
        Z val=Z(1)<<126;int bad=-1;
        for(int j=0;j<n;j++){
            // Inputs satisfy |limit|, |h| < 2^34, so corrections fit 120 bits.
            Z score=w[j]+x*(a-h[j])+y*(b-h[j+n]);
            if(score<val){val=score;bad=j;}
        }
        put(io,x);put(io+16,y);put(io+32,val);put(io+48,bad);put(io+64,iteration);
        return val>0?n:bad;
    };
    int bad=test(get(io),get(io+16),0);
    if(bad==n)return 1;
    if(!search || bad<0)return bad<0?-3:0;
    // Each failing column generates all 4 corner constraints. Working
    // scale normalizes a unit of slope to 10^18 (scores are 10^27).
    int it=0;
    for(R bound:{16.L,16384.L}){
        std::vector<Point> p={{-bound,-bound},{bound,-bound},{bound,bound},{-bound,bound}};
        for(int k=0;k<90&&bad>=0;k++){
            for(int a:{0,2})for(int b:{1,3})
                cut(p,R(limits[a]-h[bad])/1e9L,R(limits[b]-h[bad+n])/1e9L,R(w[bad])/1e27L);
            if(p.empty())break;
            R x=0,y=0;
            for(auto v:p){x+=v.x;y+=v.y;}
            x*=1e18L/p.size();y*=1e18L/p.size();
            if(!std::isfinite(x)||!std::isfinite(y)||std::abs(x)>1e24L||std::abs(y)>1e24L)return -4;
            int last=bad;
            bad=test(Z(std::round(x)),Z(std::round(y)),++it);
            if(bad==n)return 1;
            if(bad==last)break;
        }
    }
    return 0;
}
