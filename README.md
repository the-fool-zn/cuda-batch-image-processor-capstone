# CUDA Batch Image Processor
Gaussian Blur + Sobel Edge Detection on 200 synthetic 256x256 PGM images using CUDA.

## Build
make

## Run
python3 generate_data.py
./processor 200

## Files
- main.cu - blur + sobel kernels, batch loop, CUDA Events timing
- generate_data.py - creates 200 synthetic PGM images
- Makefile - build with nvcc
- data/ - input img_*.pgm and output out_*.pgm

## GPU
Tested on Google Colab Tesla T4. Uses 16x16 thread blocks, one thread per pixel.
