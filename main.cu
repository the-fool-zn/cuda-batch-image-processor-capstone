#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CHECK(x) { cudaError_t e=(x); if(e!=cudaSuccess){ printf("CUDA error %s\n", cudaGetErrorString(e)); return 1; } }
__global__ void blurKernel(const unsigned char* in, unsigned char* out, int w, int h){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x>=w||y>=h) return;
  int sum=0, cnt=0;
  for(int dy=-1; dy<=1; dy++) for(int dx=-1; dx<=1; dx++){
    int nx=x+dx, ny=y+dy;
    if(nx>=0&&nx<w&&ny>=0&&ny<h){ sum+=in[ny*w+nx]; cnt++; }
  }
  out[y*w+x]=sum/cnt;
}
__global__ void sobelKernel(const unsigned char* in, unsigned char* out, int w, int h){
  int x = blockIdx.x*blockDim.x + threadIdx.x;
  int y = blockIdx.y*blockDim.y + threadIdx.y;
  if(x<=0||x>=w-1||y<=0||y>=h-1){ if(x<w&&y<h) out[y*w+x]=0; return; }
  int gx = -in[(y-1)*w+x-1]-2*in[y*w+x-1]-in[(y+1)*w+x-1]+in[(y-1)*w+x+1]+2*in[y*w+x+1]+in[(y+1)*w+x+1];
  int gy = -in[(y-1)*w+x-1]-2*in[(y-1)*w+x]-in[(y-1)*w+x+1]+in[(y+1)*w+x-1]+2*in[(y+1)*w+x]+in[(y+1)*w+x+1];
  int v = abs(gx)+abs(gy); if(v>255) v=255;
  out[y*w+x]=v;
}
int main(int argc, char** argv){
  int N=200, W=256, H=256;
  if(argc>1) N=atoi(argv[1]);
  unsigned char *h_in=new unsigned char[W*H], *h_tmp=new unsigned char[W*H], *h_out=new unsigned char[W*H];
  unsigned char *d_in,*d_tmp,*d_out;
  CHECK(cudaMalloc(&d_in,W*H)); CHECK(cudaMalloc(&d_tmp,W*H)); CHECK(cudaMalloc(&d_out,W*H));
  dim3 block(16,16), grid((W+15)/16,(H+15)/16);
  cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e);
  cudaEventRecord(s);
  for(int i=0;i<N;i++){
    char path[256]; snprintf(path,sizeof(path),"data/img_%03d.pgm",i);
    FILE* f=fopen(path,"rb"); if(!f){printf("Missing %s\n",path); return 1;}
    char hdr[64]; fgets(hdr,sizeof(hdr),f); fgets(hdr,sizeof(hdr),f); fgets(hdr,sizeof(hdr),f);
    fread(h_in,1,W*H,f); fclose(f);
    CHECK(cudaMemcpy(d_in,h_in,W*H,cudaMemcpyHostToDevice));
    blurKernel<<<grid,block>>>(d_in,d_tmp,W,H);
    sobelKernel<<<grid,block>>>(d_tmp,d_out,W,H);
    CHECK(cudaMemcpy(h_out,d_out,W*H,cudaMemcpyDeviceToHost));
    char out[256]; snprintf(out,sizeof(out),"data/out_%03d.pgm",i);
    FILE* o=fopen(out,"wb"); fprintf(o,"P5\n256 256\n255\n"); fwrite(h_out,1,W*H,o); fclose(o);
  }
  cudaEventRecord(e); cudaEventSynchronize(e);
  float ms=0; cudaEventElapsedTime(&ms,s,e);
  long pixels=(long)N*W*H;
  printf("Processed %d images, %ld pixels\n", N, pixels);
  printf("Total time: %.3f sec, Throughput: %.1f MPix/sec\n", ms/1000.0, pixels/(ms/1000.0)/1e6);
  printf("Output: data/out_000.pgm ... data/out_199.pgm (Sobel edges after Gaussian Blur)\n");
  return 0;
}
