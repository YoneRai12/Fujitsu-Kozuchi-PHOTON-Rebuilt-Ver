// Minimal arithmetic reproduction of top-p cutoff differences.
// PHOTON Rebuilt main 8b9275e, hiergen_model.h:462-506;
// llama.cpp 527b671, llama-sampler.cpp:266-320,1556-1608.
// Not a linked llama.cpp or photon-core integration test.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
#include <cassert>

std::vector<double> photon_distribution(const std::vector<float>& logits, float t, float top_p) {
    const float peak = *std::max_element(logits.begin(), logits.end());
    const double inv_temp = 1.0 / static_cast<double>(t);
    std::vector<double> p(logits.size()); double sum=0;
    for(size_t i=0;i<logits.size();++i){p[i]=std::exp((static_cast<double>(logits[i])-peak)*inv_temp);sum+=p[i];}
    for(auto& x:p) x*=1.0/sum;
    std::vector<size_t> order(p.size()); std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return p[a]>p[b];});
    double kept=0;size_t cutoff=0;
    for(;cutoff<order.size();++cutoff){kept+=p[order[cutoff]];if(kept>=static_cast<double>(top_p)){++cutoff;break;}}
    for(size_t i=cutoff;i<order.size();++i)p[order[i]]=0;
    for(size_t i=0;i<cutoff;++i)p[order[i]]*=1.0/kept;
    return p;
}
std::vector<double> llama_distribution(std::vector<float> logits,float t,float top_p){
    for(auto& x:logits)x/=t;
    const float peak=*std::max_element(logits.begin(),logits.end());
    std::vector<float> p(logits.size());float sum=0;
    for(size_t i=0;i<logits.size();++i){p[i]=std::exp(logits[i]-peak);sum+=p[i];}
    for(auto& x:p)x/=sum;
    std::vector<size_t> order(p.size()); std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return logits[a]>logits[b];});
    float kept=0;size_t cutoff=0;
    for(;cutoff<order.size();++cutoff){kept+=p[order[cutoff]];if(kept>=top_p){++cutoff;break;}}
    // dist sampler recomputes probabilities from retained logits.
    std::vector<double> result(p.size()); double mass=0;
    for(size_t i=0;i<cutoff;++i){size_t j=order[i];result[j]=std::exp(logits[j]-peak);mass+=result[j];}
    for(auto& x:result)x/=mass;
    return result;
}
int main(){
    const std::vector<float> logits={-0.5356693863868713f,0.3615950644016266f,1.3040000200271606f,0.9470809698104858f};
    const float t=0.8f, top_p=0.4882143437862396f;
    auto l=llama_distribution(logits,t,top_p),p=photon_distribution(logits,t,top_p);
    std::cout<<std::setprecision(12)<<"top_p="<<top_p<<"\n";
    for(size_t i=0;i<p.size();++i)std::cout<<i<<": llama="<<l[i]<<" photon="<<p[i]<<"\n";
    double tv=0;for(size_t i=0;i<p.size();++i)tv+=std::abs(l[i]-p[i]);
    std::cout<<"TV="<<tv/2<<"\n";
    assert(l[2]==1.0 && l[3]==0.0 && p[3]>0.0);
}
