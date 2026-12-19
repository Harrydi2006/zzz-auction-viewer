// One CTA per cell or seam. Input BGR then OpenCV HSV (uint8, 300x360).
// Features in precisely the order of contour_v2.describe, no frame batching.
using byte = unsigned char;
__device__ inline float sigma(int s, int q, int n) {
    return sqrtf(float((long long)n*q-(long long)s*s))/n;
}
__device__ inline float silu(float z) {
    return z/(1.f+expf(-fminf(60.f,fmaxf(-60.f,z))));
}
// Return twice the median and the population stddev of a perpendicular strip.
__device__ int strip(const byte *p,int step,float *dev) {
    int v[20], s=0, q=0;
    #pragma unroll 1
    for (int i=0; i<20; ++i) {
        int a=p[i*step]; s+=a; q+=a*a;
        int j=i;
        while (j>0 && v[j-1]>a) {v[j]=v[j-1]; --j;}
        v[j]=a;
    }
    *dev=sigma(s,q,20);
    return v[9]+v[10];
}
extern "C" __global__ void grid_v2(const byte *img,const float *cell,
                                   const float *edge,float *out) {
    const int id=blockIdx.x,t=threadIdx.x;
    const bool tile=id<120;
    const byte *hsv=img+300*360*3;
    __shared__ float f[108],a[96],b[64],logits[13];
    __shared__ int hist[3][256],bands[7],profile[7];
    __shared__ float sides[4][9];
    if (tile) {
        const int base=3*((id/12)*30*360+(id%12)*30);
        for(int i=t;i<768;i+=128) hist[i/256][i%256]=0;
        if(t<7) bands[t]=0;
        __syncthreads();
        for(int i=t;i<484;i+=128) {
            int y=4+i/22,x=4+i%22,p=base+3*(360*y+x);
            for (int ch=0;ch<3;++ch) atomicAdd(&hist[ch][img[p+ch]],1);
            int h=hsv[p],s=hsv[p+1],v=hsv[p+2];
            if (s>=50 && v>=45)
                atomicAdd(&bands[(h>12)+(h>40)+(h>90)+(h>122)+(h>154)],1);
            if (v>60 && x>=5 && x<25 && y>=5 && y<25) atomicAdd(&bands[6],1);
        }
        __syncthreads();
        if (t<3) {
            int count=0,s=0,q=0,m=0;
            for(int j=0;j<256;++j) {
                int w=hist[t][j];
                s+=w*j; q+=w*j*j;
                if(count<=241 && count+w>241) m+=j;
                if(count<=242 && count+w>242) m+=j;
                count+=w;
            }
            f[t]=s/484.f; f[t+3]=sigma(s,q,484); f[t+6]=.5f*m;
        }
        if(t<6) f[9+t]=(150.f*bands[t])/484.f;
        if(t==0) out[1778+id]=bands[6];
        if (t>=32 && t<44) {
            int k=(t-32)/3,ch=(t-32)%3,s=0,q=0,lo=255;
            for(int u=5;u<25;++u) {
                int mx=0;
                for(int i=0;i<5;++i) {
                    int d=(k&1)?29-i:i;
                    int p=(k<2)?360*d+u:360*u+d;
                    mx=max(mx,int(img[base+3*p+ch]));
                }
                s+=mx; q+=mx*mx; lo=min(lo,mx);
            }
            sides[k][ch]=s/20.f; sides[k][ch+3]=sigma(s,q,20); sides[k][ch+6]=lo;
        }
        __syncthreads();
        if (t<9) {
            float mn=255.f,mx=0.f,s=0.f;
            for(int i=0;i<4;i++) {
                float z=sides[i][t]; mn=fminf(mn,z); mx=fmaxf(mx,z); s+=z;
            }
            f[15+t]=mn; f[24+t]=mx; f[33+t]=s*.25f;
        }
    } else {
        const int e=id-120;
        const bool col=e<110;
        int y=col?30*(e/11)+5:30*((e-110)/12+1)-6;
        int x=col?30*(e%11+1)-6:30*((e-110)%12)+5;
        int base=3*(360*y+x), step=col?1080:3, shift=col?3:1080;
        if(t<36) {
            int k=t/3,ch=t%3;
            float dev;
            f[9*k+ch]=.5f*strip(img+base+k*shift+ch,step,&dev);
            f[9*k+ch+3]=dev;
        }
        if(t>=64 && t<71) {
            float dev;
            profile[t-64]=strip(hsv+base+(t-64+3)*shift+2,step,&dev);
        }
        __syncthreads();
        if(t<36) {
            float s=0.f;
            for (int j=0;j<12;++j) s+=f[9*j+t%3];
            int i=9*(t/3)+t%3; f[i+6]=f[i]-s/12.f;
        }
        if(t==0) {
            int mn=510,mx=2;
            for (int j=0;j<7;++j){mn=min(mn,profile[j]);mx=max(mx,profile[j]);}
            // Preserve exact rational for strict >.30, >.42 comparisons.
            out[1898+e]=mn*512+mx;
        }
    }
    __syncthreads();
    const int n=tile?42:108, classes=tile?13:2;
    const float *mean=tile?cell:edge, *scale=mean+n, *w=scale+n;
    if(t<n) f[t]=(f[t]/128.f-mean[t])/scale[t];
    __syncthreads();
    if(t<96) {
        float z=0.f;
        for(int j=0;j<n;++j) z+=f[j]*w[j*96+t];
        a[t]=silu(z+w[n*96+t]);
    }
    __syncthreads();
    w+=96*(n+1);
    if(t<64) {
        float z=0.f;
        for(int j=0;j<96;++j) z+=a[j]*w[j*64+t];
        b[t]=silu(z+w[96*64+t]);
    }
    __syncthreads();
    w+=64*97;
    if(t<classes) {
        float z=0.f;
        for(int j=0;j<64;++j) z+=b[j]*w[j*classes+t];
        logits[t]=z+w[64*classes+t];
    }
    __syncthreads();
    if(t==0) {
        float mx=logits[0],s=0.f;
        for(int j=1;j<classes;++j) mx=fmaxf(mx,logits[j]);
        for(int j=0;j<classes;++j) s+=(logits[j]=expf(logits[j]-mx));
        if(tile) for(int j=0;j<13;++j) out[id*13+j]=logits[j]/s;
        else out[1560+id-120]=logits[1]/s;
    }
}

// The CPU flood-fill supplies rectangular candidates in grid units.
// Read the same HSV pixels as the cell network; emit twice each median.
extern "C" __global__ void rims(const byte *img,const byte *boxes,int *out) {
    int t=threadIdx.x, i=4*blockIdx.x;
    int x=boxes[i]*30, y=boxes[i+1]*30, w=boxes[i+2]*30, h=boxes[i+3]*30;
    const byte *hsv=img+300*360*3+3*(y*360+x);
    __shared__ int hist[3][256],lines[4][20],dashed[4];
    for(int u=t;u<768;u+=128) hist[u/256][u%256]=0;
    __syncthreads();
    // Four sides, two corners omitted at each end, offsets 2,3,4.
    int k=t/32;
    int len=((k<2)?w:h)-10;
    int start=(k==1)?360*(h-1):((k==3)?w-1:0);
    int across=(k<2)?1:360;
    int depth=((k&1)?-1:1)*((k<2)?360:1);
    for(int n=t%32; n<len; n+=32) {
        int base=start+(n+5)*across,m=0;
        for(int d=0;d<5;++d) {
            const byte *v=hsv+3*(base+d*depth);
            if(d>=2) for(int j=0;j<3;++j) atomicAdd(&hist[j][v[j]],1);
            m=max(m,int(v[2]));
        }
        if(w==30 && h==30) lines[k][n]=m;
    }
    __syncthreads();
    if(t<3) {
        int mid=3*(w+h-20), count=0, m=0;
        for(int j=0;j<256;++j) {
            int n=hist[t][j];
            if(count<mid && count+n>=mid) m+=j;
            if(count<=mid && count+n>mid) m+=j;
            count+=n;
        }
        out[i+t]=m;
    }
    if(t>=32 && t<36) {
        int r=t-32, a=0,b=0;
        if(w==30 && h==30) {
            for(int n=3;n<20;n++) a+=abs(lines[r][n]-lines[r][n-3]);
            for(int n=6;n<20;n++) b+=abs(lines[r][n]-lines[r][n-6]);
        }
        dashed[r]=(a>16*17 && (a/17.)>1.3*(b/14.));
    }
    __syncthreads();
    if(t==0) out[i+3]=((dashed[0]+dashed[1]+dashed[2]+dashed[3])>=3);
}

// One 22x22 window per block, 25 offsets per 26x26 crop. The template
// bank is transposed with zero padding for coalesced access.
extern "C" __global__ void symbols(const byte *patches,const float *bank,
                                   int *scores) {
    int t=threadIdx.x, tile=blockIdx.x/25, off=blockIdx.x%25;
    const byte *src=patches+tile*676+(off/5)*26+off%5;
    __shared__ float a[484];
    __shared__ int sums[128],sqs[128];
    int s=0,q=0;
    for(int j=t;j<484;j+=128) {
        int v=src[(j/22)*26+j%22];
        a[j]=v; s+=v; q+=v*v;
    }
    sums[t]=s; sqs[t]=q;
    __syncthreads();
    for(int i=64;i>0;i>>=1) {
        if(t<i){sums[t]+=sums[t+i];sqs[t]+=sqs[t+i];}
        __syncthreads();
    }
    float mean=sums[0]/484.f;
    float scale=1.f/(sigma(sums[0],sqs[0],484)*22.f+.001f);
    for(int j=t;j<484;j+=128) a[j]=(a[j]-mean)*scale;
    __syncthreads();
    float z[3]={0.f,0.f,0.f};
    #pragma unroll 4
    for(int j=0;j<484;++j) {
        #pragma unroll
        for(int k=0;k<3;k++) z[k]+=a[j]*bank[384*j+k*128+t];
    }
    // Only positive normalized correlations can pass the caller's gate.
    // The final row stores a category index, -1 for unused columns.
    for(int k=0;k<3;k++) {
        int label=int(bank[484*384+k*128+t]);
        if(label>=0 && label<6 && z[k]>0.f)
            atomicMax(&scores[tile*6+label],__float_as_int(z[k]));
    }
}
