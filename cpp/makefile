python_h_path=$(shell python3 -c 'import os, sysconfig; print(os.path.dirname(sysconfig.get_config_h_filename()))')

Z1: include/Z1.h src/Z1.cpp swig/Z1.i
	g++ -std=c++20 -Iinclude -Wall -O3 -fPIC -g -c src/Z1.cpp
	swig -I"$(python_h_path)" -Wall -python -c++ swig/Z1.i
	g++ -Wall -O3 -fPIC -I"$(python_h_path)" -c swig/Z1_wrap.cxx 
	g++ -shared -o _Z1.so Z1_wrap.o Z1.o
	rm swig/Z1_wrap.cxx Z1_wrap.o Z1.o
	mv swig/Z1.py .

