all:
	nvcc -O3 main.cu -o processor
clean:
	rm -f processor
