// FH adaptive graph segmentation; RGB-D edge construction is in color_superpoints.py.
// Reference: Felzenszwalb & Huttenlocher, Efficient Graph-Based Image Segmentation.
#include <vector>
#include <numeric>
#include <cstdint>
#include <algorithm>
static int64_t root(std::vector<int64_t>& p,int64_t x){
    while(p[x]!=x){p[x]=p[p[x]];x=p[x];}return x;
}
extern "C" void segment(const int32_t* a,const int32_t* b,const float* w,
        int64_t edges,int64_t count,double k,int64_t minimum,int64_t* out){
    std::vector<int64_t> p(count),size(count,1);
    std::iota(p.begin(),p.end(),0);std::vector<double> t(count,k);
    for(int64_t j=0;j<edges;++j){
        auto u=root(p,a[j]),v=root(p,b[j]);
        if(u!=v && w[j]<=t[u] && w[j]<=t[v]){
            if(size[u]<size[v])std::swap(u,v);
            p[v]=u;size[u]+=size[v];t[u]=w[j]+k/size[u];
        }
    }
    for(int64_t j=0;j<edges;++j){
        auto u=root(p,a[j]),v=root(p,b[j]);
        if(u!=v && (size[u]<minimum || size[v]<minimum)){
            if(size[u]<size[v])std::swap(u,v);
            p[v]=u;size[u]+=size[v];
        }
    }
    for(int64_t j=0;j<count;++j)out[j]=root(p,j);
}
